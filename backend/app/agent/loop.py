r"""The agent: an explicit state machine around an LLM tool-calling loop.

    GUARD --out of scope--> DECLINE ------------------------------\
      |                                                           |
      v                                                           v
    PLAN <-------- ACT        (LLM picks tools; code runs them)  RESPOND -> DONE
      |  \--tool calls--^                                         ^
      |                                                           |
      +--draft answer--> VERIFY --grounded------------------------+
      |                    |--ungrounded (1 retry)--> PLAN        |
      |                    |--no confident policy match--> CLARIFY (ask once; if it happens again: ESCALATE)
      |                    \--still ungrounded--> ESCALATE -----/
      \--LLM unavailable--> DEGRADED -----------------------------/
    GUARD also routes: unclear request -> CLARIFY (once, then ESCALATE); high risk -> ESCALATE

Why a hand-written state machine instead of a framework: every transition is visible in ~one screen of
code, each phase emits a UI step and a trace span, and the guard rails (forced retrieval, step budget,
grounding retry, escalation) are explicit transitions rather than prompt suggestions. LangGraph would
model the same thing as nodes + conditional edges; the README maps one to the other.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from typing import Awaitable, Callable

from app import memory
from app.agent import crm, guardrails, prompts
from app.agent.state import Phase, SessionState, TurnState
from app.agent.tools import TOOLS, find_open_ticket, run_tool, tool_schemas
from app.config import get_settings
from app.llm.client import LLMClient, LLMUnavailable
from app.tracing import Tracer

log = logging.getLogger("support_agent.agent")
STATUS_WORDS = re.compile(r"expired|past[ -]due|cancell?ed|overdue|balance", re.I)

Emit = Callable[[str, dict], Awaitable[None]]


def _summarize_tool(name: str, status: str, result: dict) -> str:
    if status == "failed":
        return f"failed after retry: {result.get('error', '')}"
    if status == "refused":
        return f"refused by policy: {result.get('reason', '')}"
    if name == "verify_identity":
        if result.get("skipped"):
            return result["skipped"]
        return f"verified {result['name']}" if result.get("verified") else f"no match ({result.get('attempts_left', 0)} attempts left)"
    if name == "get_account":
        return f"{result['tier']} · {result['billing'] or 'no billing'} · {result['contract_status']}"
    if name == "search_policies":
        if result.get("confidence") == "low":
            return f"no confident match (top similarity {result['top_similarity']})"
        return f"{len(result['results'])} passages, filter={result['tier_filter']}, top similarity {result['top_similarity']}"
    if name == "execute_action":
        return result.get("proposal") and f"proposed: {result['proposal']} (awaiting confirmation)" or f"done: {result.get('confirmation_id')}"
    if name == "escalate_to_human":
        if result.get("status") == "verification_required":
            return "ticket held until the customer verifies"
        if result.get("status") == "already_open":
            return f"already open: {result['ticket_id']} (no duplicate)"
        return f"ticket {result['ticket_id']}" if result.get("ticket_id") else "offered a human agent (awaiting yes)"
    return status


def _reason(attempt: dict) -> str:
    """Short provider reason for a failed attempt, e.g. Groq's error code 'tool_use_failed'."""
    m = re.search(r'"code"\s*:\s*"([^"]+)"', attempt.get("error", "")) or \
        re.search(r'"message"\s*:\s*"([^"]{0,80})', attempt.get("error", ""))
    return f" ({m.group(1)})" if m and attempt.get("status") != "ok" else ""


class AgentRun:
    def __init__(self, session_id: str, message: str, mode: str, llm: LLMClient, emit: Emit):
        if mode == "voice":
            message = guardrails.normalize_spoken(message)  # "alice at example dot com" -> alice@example.com
        self.session_id, self.message, self.mode = session_id, message.strip(), mode
        self.llm, self._emit = llm, emit
        self.run_id = f"run_{uuid.uuid4().hex[:12]}"
        self.tracer = Tracer(self.run_id, emit)
        self.turn = TurnState(run_id=self.run_id, user_message=self.message, mode=mode, session_id=session_id)
        self.session: SessionState = SessionState()
        self.history: list[dict] = []
        self.end_voice = False
        self.scratch: list[dict] = []          # this turn's assistant tool calls + tool results
        self.pending_calls: list[dict] = []
        self.draft: str | None = None
        self.final_text = ""
        self.outcome = "answered"
        self.confidence: dict = {}
        self.feedback: str | None = None
        self.settings = get_settings()

    # ------------------------------------------------------------------ plumbing

    async def step(self, key: str, label: str, status: str, detail: str = "", **extra):
        await self._emit("step", {"run_id": self.run_id, "key": key, "label": label, "status": status,
                                  "detail": detail, **extra})

    async def run(self) -> None:
        await self._emit("run", {"run_id": self.run_id, "mode": self.mode})
        crm.use_session(self.session_id)    # this session's own copy of the demo accounts
        self.session = await memory.load_session(self.session_id)
        self.history = await memory.history(self.session_id)
        await memory.add_message(self.session_id, "user", self.message, self.mode, {"run_id": self.run_id})
        handlers = {
            Phase.GUARD: self.guard, Phase.PLAN: self.plan, Phase.ACT: self.act, Phase.VERIFY: self.verify,
            Phase.ESCALATE: self.escalate, Phase.CLARIFY: self.clarify,
            Phase.CONFIRM: self.confirm_pending, Phase.DISMISS: self.dismiss_pending, Phase.DECLINE: self.respond, Phase.DEGRADED: self.degraded,
            Phase.RESPOND: self.respond,
        }
        phase = Phase.GUARD
        try:
            while phase != Phase.DONE:
                phase = await handlers[phase]()
        except asyncio.CancelledError:
            # Client aborted (e.g. voice barge-in before the answer was ready). Persist what happened.
            self.outcome = "interrupted"
            await memory.add_message(self.session_id, "assistant", "[interrupted by customer before answering]",
                                     self.mode, {"run_id": self.run_id, "interrupted": True})
            await self._persist()
            raise
        await self._persist()
        await self._emit("done", {"run_id": self.run_id, "outcome": self.outcome, "totals": self.tracer.totals()})

    async def _persist(self):
        await memory.save_session(self.session_id, self.session)
        await memory.save_run(self.run_id, self.session_id, self.message, self.mode, self.outcome,
                              self.tracer.spans, self.tracer.totals())

    # ------------------------------------------------------------------ phases

    async def guard(self) -> Phase:
        await self.step("guard", "Checking scope & safety", "running")
        if guardrails.heuristic_injection(self.message):
            async with self.tracer.span("guard.injection_regex", "guard", input=self.message) as sp:
                sp["output"] = "blocked"
            await self.step("guard", "Checking scope & safety", "done", "blocked: prompt-injection pattern")
            self.final_text, self.outcome = prompts.INJECTION_REPLY, "blocked"
            return Phase.DECLINE
        if guardrails.asks_to_log_out(self.message):
            # No logout tool exists, so the model would only invent one. Clearing the chat's verified identity is
            # the honest equivalent here; lockout counter and history are kept.
            s = self.session
            s.verified_customer_id = s.verified_email = s.customer_name = s.tier = s.contract_status = None
            s.offered_email = s.offered_pin = s.resumed_ticket = s.cited_ticket = None
            s.account_loaded, s.pending_action = False, None
            await self.step("guard", "Checking scope & safety", "done", "sign-out: verified identity cleared")
            self.final_text = prompts.LOGOUT_REPLY
            return Phase.RESPOND
        self.end_voice = self.mode == "voice" and guardrails.asks_to_end_voice(self.message)
        hold = ("customer asked to end voice", prompts.VOICE_OFF_REPLY) if self.end_voice else \
            ("customer asked to wait", prompts.HOLD_REPLY) if guardrails.is_hold(self.message) else \
            ("customer asked me to stop talking", prompts.STOP_REPLY) if guardrails.asks_to_stop(self.message) else None
        if hold:
            # "Wait a minute" / "shut up": acknowledge in code, keep any pending proposal open for the next
            # message, and don't spend an LLM call, a clarification or an out-of-scope reply on it.
            if self.session.pending_action:
                self.session.pending_action["proposed_in_run"] = self.run_id
            await self.step("guard", "Checking scope & safety", "done", hold[0])
            self.final_text = hold[1]
            return Phase.RESPOND
        if self.session.pending_action:
            # A pure yes/no right after a proposal is handled in code: deterministic, no LLM call, and the
            # model can neither re-ask forever nor turn a "no" into a policy question.
            answer = guardrails.confirmation_reply(self.message)
            if answer is None and guardrails.is_decline_plus_request(self.message):
                # "no, just that $20 order": the proposal is declined explicitly, then the new request is handled.
                dropped = self.session.pending_action["summary"]
                self.session.pending_action = None
                self.turn.resolved_pending = True
                await self.step("dismiss", "Cancelling proposed action", "done", f"dropped: {dropped}")
            if answer:
                await self.step("guard", "Checking scope & safety", "done",
                                f"{'confirmation' if answer == 'yes' else 'decline'} of pending action")
                return Phase.CONFIRM if answer == "yes" else Phase.DISMISS
        verified_phase = await self._verify_offered_credentials()
        if verified_phase:
            return verified_phase
        quick = await self._quick_reply()
        if quick:
            await self.step("guard", "Checking scope & safety", "done", quick[0])
            self.final_text = quick[1]
            return Phase.RESPOND
        verdict = guardrails.heuristic_classify(self.message)
        if verdict is not None:
            # Credentials / greeting / confirmation only: nothing to ground, skip the LLM classifier.
            async with self.tracer.span("guard.fast_path", "guard", input=self.message) as sp:
                sp["output"] = verdict
        else:
            try:
                async with self.tracer.span("guard.classify", "llm") as sp:
                    try:
                        verdict, result = await guardrails.classify(self.llm, self.message, self.history)
                        self.tracer.record_llm(sp, result)
                        sp["output"] = verdict
                    except guardrails.ClassifierError as e:
                        if e.result:
                            self.tracer.record_llm(sp, e.result)
                        sp["output"] = str(e)
                        raise
            except (LLMUnavailable, guardrails.ClassifierError) as e:
                log.warning("classifier failed, using fallback: %s", e)
                verdict = guardrails.fallback_classify(self.message)
        verdict = guardrails.apply_overrides(verdict, self.message, bool(self.session.verified_customer_id))
        if verdict.get("overridden"):
            async with self.tracer.span("guard.override", "guard", input=self.message) as sp:
                sp["output"] = verdict["overridden"]
        self.turn.in_scope, self.turn.requires_policy = verdict["in_scope"], verdict["requires_policy"]
        self.turn.intent = verdict["intent"]
        self.turn.clear, self.turn.high_risk = verdict.get("clear", True), verdict.get("high_risk", False)
        if verdict["injection"]:
            self.final_text, self.outcome = prompts.INJECTION_REPLY, "blocked"
            await self.step("guard", "Checking scope & safety", "done", "blocked: instruction override attempt")
            return Phase.DECLINE
        if not verdict["in_scope"] and self.mode == "voice" and \
                (verdict["intent"] or "").strip("() ").lower() in ("", "none", "unknown", "unclear", "gibberish"):
            # Voice + no recognisable intent: most likely a speech-to-text mishearing, not an off-topic request.
            await self.step("guard", "Checking scope & safety", "done", "no recognisable request (likely misheard)")
            self._keep_pending()
            self.final_text = prompts.MISHEARD_REPLY + self._still_pending()
            return Phase.RESPOND
        if not verdict["in_scope"]:
            self.final_text, self.outcome = prompts.OUT_OF_SCOPE_REPLY, "out_of_scope"
            await self.step("guard", "Checking scope & safety", "done", f"out of scope ({verdict['intent']})")
            return Phase.DECLINE
        if self.turn.high_risk:
            await self.step("guard", "Checking scope & safety", "done", f"high risk ({verdict['intent']}) → human")
            return Phase.ESCALATE
        if not self.turn.clear:
            await self.step("guard", "Checking scope & safety", "done", "request unclear")
            return Phase.CLARIFY
        await self.step("guard", "Checking scope & safety", "done",
                        f"intent: {verdict['intent']} · grounding {'required' if verdict['requires_policy'] else 'not required'}")
        if self.session.verified_customer_id and guardrails.mentions_charge(self.message):
            # The customer refers to a specific charge: look it up in code first, so the model reasons over real
            # billing data and cannot accept a charge that does not exist.
            await self.run_code_tool("get_billing_history")
        return Phase.PLAN

    async def _verify_offered_credentials(self) -> Phase | None:
        """Identity is verified by code, only from an email + PIN the customer actually typed or said, and only
        when both are present. The model never supplies credentials, so it can't guess a PIN or burn attempts."""
        s = self.session
        emails = guardrails.EMAIL_RE.findall(self.message)
        pin = guardrails.offered_pin(self.message)
        if emails:
            s.offered_email = emails[-1].lower()
        if pin:
            s.offered_pin = pin
        if not (emails or pin):
            return None
        attempted = False
        if s.offered_email and s.offered_pin and s.offered_email != s.verified_email:
            attempted = True
            await self.run_code_tool("verify_identity", {"email": s.offered_email})
            if self.outcome == "escalated" and self.final_text:
                return Phase.RESPOND      # a ticket held for verification was just opened
        elif s.offered_email == s.verified_email:
            s.offered_pin = None          # already verified as this customer: nothing to check
        if (guardrails.heuristic_classify(self.message) or {}).get("intent") != "credentials":
            return None                   # credentials plus a real request: carry on with the request
        name = (s.customer_name or "").split(" ")[0]
        if attempted and s.verified_email == s.offered_email and s.cited_ticket:
            text = f"Thanks, {name}, you're verified. " + await self._ticket_text(s.cited_ticket)
        elif attempted and s.verified_email == s.offered_email:
            text = f"Thanks, {name}, you're verified. How can I help you today?"
        elif attempted and s.verification_locked:
            self._offer_human("Identity verification locked after 3 failed attempts")
            text = ("That email and PIN still don't match, and verification is now locked after 3 attempts. "
                    "Would you like me to connect you with a human agent?")
        elif attempted:
            text = (f"That email and PIN don't match our records ({3 - s.failed_verifications} attempts left). "
                    "Please check them and try again.")
        elif s.verified_customer_id and s.offered_email == s.verified_email:
            text = f"You're already verified as {s.customer_name}. How can I help?"
        elif s.offered_email:
            text = "Thanks. Please also share your 4-digit support PIN so I can verify you."
        else:
            text = "Thanks. What's the email address on your account?"
        await self.step("guard", "Checking scope & safety", "done", "credentials handled in code")
        self.final_text = text
        return Phase.RESPOND

    def _unhandled_requested_action(self) -> dict | None:
        s, t = self.session, self.turn
        if not (s.verified_customer_id and s.account_loaded) or t.proposals or t.completed_actions or t.refusals \
                or s.pending_action:
            return None
        wanted = guardrails.requested_actions(self.message)
        return dict(wanted[0]) if wanted else None

    def _strip_unverified_names(self, text: str) -> str:
        """Privacy guard: a demo customer's name may appear only if it's the verified customer or the customer
        typed it. The model once greeted an unverified caller as "Bob" (from nowhere)."""
        said = " ".join(m["content"] for m in self.history if m["role"] == "user").lower() + " " + self.message.lower()
        allowed = set((self.session.customer_name or "").lower().split())
        for c in crm.DEMO_NAMES:
            for name in c.split():
                if name.lower() not in allowed and name.lower() not in said and re.search(rf"\b{name}\b", text):
                    text = re.sub(rf",?\s*\b{name}\b", "", text)
        text = re.sub(r"^\s*[,.]\s*", "", text).strip()
        return text[:1].upper() + text[1:] if text else text

    def _keep_pending(self):
        """Unclear, misheard or side-question turns don't expire a proposal: it stays confirmable next turn."""
        if self.session.pending_action:
            self.session.pending_action["proposed_in_run"] = self.run_id

    def _still_pending(self) -> str:
        p = self.session.pending_action
        if not p:
            return ""
        return (f" Earlier I offered to {p['summary'][0].lower() + p['summary'][1:]}. Would you like me to go ahead? "
                "Reply yes to confirm, or no to cancel.")

    async def _ticket_text(self, ticket_id: str) -> str:
        """A quoted ESC id, possibly from an earlier session (e.g. opened during an outage). Details are shown
        only to the verified owner; a carried action is offered again (eligibility is re-checked on yes)."""
        s = self.session
        try:
            row = await memory.get_ticket(ticket_id)
        except Exception:   # noqa: BLE001 - fall back to this conversation's tickets
            row = None
        if not row and any(ch.isalpha() for ch in ticket_id[4:]):
            return (f"I didn't quite catch that ticket number (I heard {ticket_id}). Could you say the digits again, "
                    "one by one?")
        if not row:
            if ticket_id in s.tickets:
                return f"Ticket {ticket_id} is open: a human specialist will follow up by email within 1 business day."
            return f"I couldn't find ticket {ticket_id}, but that's okay, we can carry on here."
        if row["customer_id"] and s.verified_customer_id and row["customer_id"] != s.verified_customer_id:
            return (f"Ticket {ticket_id} isn't on your account, so I can't share or continue it. If it belongs to "
                    "someone else, they'll need to contact us themselves.")
        if row["customer_id"] and row["customer_id"] != s.verified_customer_id:
            return (f"I found ticket {ticket_id} (status: {row['status']}). To see its details or pick it up again, "
                    "please verify first with your account email and 4-digit PIN.")
        opened = row["created_at"].strftime("%b %d")
        follow = ("It has been resolved." if row["status"] == "resolved" else
                  "A human specialist will follow up by email within 1 business day.")
        text = f"Ticket {ticket_id} is {row['status']} (opened {opened}) about: \"{row['summary'][:200]}\". {follow}"
        transcript = row.get("transcript") or []
        said = [m["content"] for m in transcript if m["role"] == "user"][-3:]
        if said:
            # Verified owner: recap from the stored snapshot and keep it in context for follow-up questions.
            text += " Last time you said: " + " / ".join(f'"{x[:120]}"' for x in said) + "."
            s.resumed_ticket = {"id": ticket_id, "transcript": transcript}
        carried = row.get("pending_action")
        if carried and row["status"] != "resolved" and not s.pending_action and s.account_loaded:
            # Resume what they asked for: propose it now with today's terms (price, dates); their yes executes it.
            args = {k: carried[k] for k in ("action", "target_tier") if carried.get(k)}
            await self.run_code_tool("execute_action", args)
            text += f" You had asked me to {guardrails.describe_action(args)}. " + self._action_confirmation()
        return text

    async def _resolve_ticket_id(self, cited: str) -> str:
        """Speech-to-text mangles ids ("ESC 876572" -> "ESC H76572"): match one wrong character against ids seen in
        this conversation, then against stored tickets. Unresolved ids are returned as heard."""
        known = set(self.session.tickets) | {self.session.cited_ticket or ""}
        for k in known:
            if len(k) == len(cited) and sum(a != b for a, b in zip(k, cited)) == 1:
                return k
        if any(ch.isalpha() for ch in cited[4:]):
            pattern = cited[:4] + "".join("_" if ch.isalpha() else ch for ch in cited[4:])
            try:
                matches = await memory.find_ticket_like(pattern)
            except Exception:   # noqa: BLE001
                matches = []
            if len(matches) == 1:
                return matches[0]
        return cited

    async def _quick_reply(self) -> tuple[str, str] | None:
        """Conversation housekeeping answered from session state in code (no LLM, nothing to ground)."""
        s, msg = self.session, self.message
        if guardrails.asks_what_i_said(msg):
            # Answered from stored history (chat and voice share it), so it can't echo the current message.
            prev = next((m["content"] for m in reversed(self.history) if m["role"] == "user"), None)
            self._keep_pending()
            return "repeated previous message", (f'You said: "{prev}"' if prev else
                                                 "This is the first thing you've said in our conversation.")
        cited = guardrails.ticket_id(msg)
        if cited:
            # The customer quotes a ticket / confirmation id: look it up, never escalate over it.
            done = next((a for a in s.completed_actions if a["confirmation"] == cited), None)
            if done:
                text = f"{cited} is the confirmation for: {done['summary']}. That's already done."
            elif cited.startswith("ESC-"):
                cited = await self._resolve_ticket_id(cited)
                s.cited_ticket = cited
                text = await self._ticket_text(cited)
            else:
                text = f"I couldn't find {cited} in this conversation, but that's okay, we can carry on here."
            self._keep_pending()
            if (s.pending_action and s.pending_action.get("proposed_in_run") == self.run_id and "go ahead" in text) \
                    or "verify first" in text or "say the digits" in text:
                return "looked up quoted id", text
            return "looked up quoted id", text + (self._still_pending() or " What can I help you with?")
        if s.cited_ticket and not s.verified_customer_id and guardrails.asks_to_resume(msg):
            # "Resume our last chat": nothing about the ticket is shared until they verify.
            return "resume needs verification", (f"Happy to pick up ticket {s.cited_ticket}. First, please verify "
                                                 "with your account email and 4-digit PIN.")
        if guardrails.asks_capabilities(msg):
            self._keep_pending()
            return "capabilities question", prompts.CAPABILITIES_REPLY + self._still_pending()
        if guardrails.is_closing(msg):
            self.end_voice = self.mode == "voice"   # "that's all" in voice: say goodbye, then the mic switches off
            if s.pending_action:
                # "That's all, bye" with a proposal still open (a "yes" was handled earlier): it's a no.
                s.pending_action = None
                self.turn.resolved_pending = True
                return "customer is done (open proposal dropped)", "No problem, I won't make that change. " + prompts.CLOSING_REPLY
            return "customer is done", prompts.CLOSING_REPLY
        if s.pending_action:
            return None
        if guardrails.asks_for_code(msg) and not (s.completed_actions or s.tickets) and s.verified_customer_id:
            try:   # tickets from earlier sessions (e.g. opened during an outage)
                earlier = await memory.tickets_for(s.verified_customer_id)
            except Exception:   # noqa: BLE001
                earlier = []
            if earlier:
                listed = "; ".join(f"{t['id']} ({t['status']}, {t['created_at']:%b %d}): {t['summary'][:80]}" for t in earlier)
                return "listed earlier tickets", f"Here are your recent tickets: {listed}. Tell me a ticket number to pick one up."
        if guardrails.asks_for_code(msg) and (s.completed_actions or s.tickets):
            parts = [f"{a['summary']}: confirmation {a['confirmation']}" for a in s.completed_actions[-3:]]
            parts += [f"escalation ticket {t}" for t in s.tickets[-2:]]
            return "repeated confirmation codes", "Here you go: " + "; ".join(parts) + "."
        last = next((m["content"] for m in reversed(self.history) if m["role"] == "assistant"), "")
        if last.startswith("Done:") and guardrails.is_acknowledgement(msg):
            # "okay, that's fine" / "yes, go" after an action already ran: nothing left to confirm or re-propose.
            return "acknowledged completed action", prompts.ACK_REPLY
        return None

    def _messages(self) -> list[dict]:
        facts = self.session.facts_for_prompt()
        if self.session.account_loaded and self.session.verified_customer_id:
            account = crm.public_account(crm.get(self.session.verified_customer_id))
            facts += " Current account record (live, no need to call get_account): " + json.dumps(account, default=str)
        system = prompts.SYSTEM_PROMPT.format(facts=facts)
        if self.mode == "voice":
            system += prompts.VOICE_ADDENDUM
        msgs = [{"role": "system", "content": system}]
        resumed = self.session.resumed_ticket
        if resumed and self.session.verified_customer_id:
            # The verified owner picked up an earlier ticket: its conversation snapshot is part of the context.
            earlier = "\n".join(f"{m['role']}: {m['content']}" for m in resumed["transcript"])
            msgs.append({"role": "system", "content": f"Earlier conversation from ticket {resumed['id']} (a previous "
                                                       f"session), for context:\n{earlier}"})
        msgs += [{"role": m["role"], "content": m["content"]} for m in self.history if m["role"] in ("user", "assistant")]
        msgs.append({"role": "user", "content": self.message})
        msgs += self.scratch
        if self.feedback:
            msgs.append({"role": "system", "content": self.feedback})
        return msgs

    async def plan(self) -> Phase:
        if self.turn.llm_steps >= self.settings.max_agent_steps:
            await self.step("plan", "Reasoning", "failed", "step budget exhausted")
            return Phase.ESCALATE
        self.turn.llm_steps += 1
        label = "Reasoning" if self.turn.llm_steps == 1 else f"Reasoning (step {self.turn.llm_steps})"
        await self.step(f"plan{self.turn.llm_steps}", label, "running")
        messages = self._messages()
        try:
            async with self.tracer.span("llm.plan", "llm", prompt=messages) as sp:
                result = await self.llm.chat(messages, tools=tool_schemas(self.session, self.message))
                self.tracer.record_llm(sp, result)
                sp["output"] = {"content": result.content, "tool_calls": result.tool_calls}
        except LLMUnavailable as e:
            last = next((a for a in reversed(e.attempts) if a.get("error")), {})
            await self.step(f"plan{self.turn.llm_steps}", label, "failed",
                            f"all LLM providers unavailable · last error: {last.get('error', 'unknown')[:160]}",
                            attempts=e.attempts)
            return Phase.DEGRADED
        if result.fell_back:
            await self._report_failover(result)
        self.feedback = None

        if result.tool_calls:
            for c in result.tool_calls:   # internal flags (e.g. _system) can only be set by code, never by the model
                c["args"] = {k: v for k, v in c["args"].items() if not k.startswith("_")}
            self.pending_calls = result.tool_calls
            self.scratch.append({"role": "assistant", "content": result.content or None, "tool_calls": [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["args"])}}
                for c in result.tool_calls]})
            names = ", ".join(c["name"] for c in result.tool_calls)
            await self.step(f"plan{self.turn.llm_steps}", label, "done", f"decided to call {names}")
            return Phase.ACT

        self.draft = guardrails.normalize_citations((result.content or "").strip())
        wanted = self._unhandled_requested_action()
        if wanted:
            # The customer asked for an action but the model only wrote about it (it once said "your refund will
            # be issued" with nothing executed). Code proposes the real action instead, so the reply is backed
            # by a tool result and the customer confirms it.
            await self.step(f"plan{self.turn.llm_steps}", label, "done", f"requested {wanted['action']} → proposed in code")
            await self.run_code_tool("execute_action", wanted)
            self.final_text = self.final_text or self._action_confirmation()
            self.confidence = {"grounded": True, "source": "action result"}
            return Phase.RESPOND
        if self.turn.requires_policy and not self.turn.searched and "search_policies" in self.turn.failed_tools:
            # Policy search is down: forcing it again would only burn the step budget, and an answer from the
            # model's memory is exactly what grounding forbids. Hand over to a human instead.
            await self.step(f"plan{self.turn.llm_steps}", label, "done", "policy search unavailable → escalating")
            return Phase.ESCALATE
        if self.turn.requires_policy and not self.turn.searched and not self.turn.escalated:
            # The model tried to answer a policy question from memory. Code forces retrieval first.
            await self.step(f"plan{self.turn.llm_steps}", label, "done", "drafted without sources → forcing policy search")
            call = {"id": f"forced_{self.turn.llm_steps}", "name": "search_policies",
                    "args": {"query": self._forced_query()}}
            self.pending_calls = [call]
            self.scratch.append({"role": "assistant", "content": None, "tool_calls": [
                {"id": call["id"], "type": "function", "function": {"name": call["name"], "arguments": json.dumps(call["args"])}}]})
            return Phase.ACT
        await self.step(f"plan{self.turn.llm_steps}", label, "done", "drafted answer")
        return Phase.VERIFY

    async def _report_failover(self, result):
        """Accurate label: 'LLM retry' if the same model eventually answered, 'LLM fallback' if another did."""
        first = result.attempts[0]
        same = (first["provider"], first.get("model")) == (result.provider, result.model)
        chain = " → ".join(f"{a['provider']}/{a.get('model', '?')}: {a['status']}{_reason(a)}" for a in result.attempts)
        await self.step(f"fallback{self.turn.llm_steps}", "LLM retry" if same else "LLM fallback", "done",
                        chain, attempts=result.attempts)

    async def run_code_tool(self, name: str, args: dict | None = None):
        """Run a tool decided by code (not the model), visible in the transcript as a normal tool call."""
        call = {"id": f"auto_{name}_{len(self.scratch)}", "name": name, "args": args or {}}
        self.scratch.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": call["id"], "type": "function", "function": {"name": name, "arguments": json.dumps(call["args"])}}]})
        self.pending_calls = [call]
        await self.act()

    async def act(self) -> Phase:
        await self._run_calls()
        if self.session.verified_customer_id and not self.session.account_loaded:
            # Verification succeeded: load the account in code instead of spending an LLM step deciding to.
            await self.run_code_tool("get_account")
            if self.outcome == "escalated" and self.final_text:
                return Phase.RESPOND     # the held ticket was opened right after verification (see below)
        held = self.session.pending_action
        if held and held.get("awaiting_verification") and self.session.verified_customer_id:
            # The escalation was waiting for verification: open the ticket now, on the verified account.
            self.turn.resolved_pending = True
            await self.run_code_tool("escalate_to_human", {"reason": held["reason"], "summary": held.get("details", ""),
                                                           "_system": True})
            result = json.loads(self.scratch[-1]["content"])
            if result.get("status") == "already_open":
                self.final_text = "Thanks, you're verified. " + prompts.ALREADY_OPEN_REPLY.format(ticket=result["ticket_id"])
                self.outcome = "escalated"
                return Phase.RESPOND
            if result.get("ticket_id"):
                self.final_text = (f"Thanks, you're verified. I've opened ticket {result['ticket_id']} for a human "
                                   f"specialist about: {held['details'][:150]}. They'll follow up by email within "
                                   "1 business day.")
                self.outcome = "escalated"
                return Phase.RESPOND
        p = self.session.pending_action
        wanted = guardrails.requested_actions(self.message)
        if self.turn.proposals and p and p.get("action") == "escalate" and wanted and self.session.account_loaded \
                and not guardrails.asks_for_human(self.message):
            # The model offered a ticket for something the customer asked us to do ("I want a refund"). Code runs
            # the real action instead: a proposal, or the rule that says why not (e.g. no charges to refund).
            self.session.pending_action = None
            self.turn.proposals.clear()
            await self.step("respond_action", "Replying from the action result", "running", "ticket offer replaced")
            await self.run_code_tool("execute_action", dict(wanted[0]))
            self.final_text = self.final_text or self._action_confirmation()
            self.confidence = {"grounded": True, "source": "action result"}
            return Phase.RESPOND
        p = self.session.pending_action
        if self.turn.proposals and p and p.get("action") != "escalate" and not p.get("next"):
            # "Cancel it and request a refund": the other requested action is queued and proposed right after
            # this one is confirmed (one yes per action, so each still gets explicit consent).
            p["next"] = next((a for a in guardrails.requested_actions(self.message) if a["action"] != p["action"]), None)
        if self.turn.proposals or self.turn.completed_actions or self._already_done():
            # An action was proposed, executed or is already in place: the reply is built from the tool result in code. Grounded by
            # construction, and it saves the drafting + verifier LLM calls (free-tier rate limits).
            self.final_text = self._action_confirmation()
            self.confidence = {"grounded": True, "source": "action result"}
            await self.step("respond_action", "Replying from the action result", "done", "no extra LLM call")
            return Phase.RESPOND
        return Phase.PLAN

    async def _run_calls(self):
        for call in self.pending_calls:
            name, args = call["name"], call["args"]
            key = f"tool:{call['id']}"
            label = TOOLS[name].label if name in TOOLS else name
            safe_args = {k: ("****" if k == "pin" else v) for k, v in args.items()}
            s = self.session
            if name == "verify_identity" and not call["id"].startswith("auto_") and not (
                    s.offered_email and s.offered_pin and s.offered_email != s.verified_email):
                # Code already verifies whenever the customer gives an email + PIN. A model call without new
                # credentials is a no-op: nothing is checked, no attempt is counted.
                result = {"verified": bool(s.verified_customer_id), "name": s.customer_name,
                          "skipped": "already verified" if s.verified_customer_id else "skipped: no email + PIN given yet",
                          "note": "Verification happens automatically when the customer gives email and PIN. "
                                  "Do not call this again; ask the customer if they still need to verify."}
                await self.step(key, label, "skipped", result["skipped"], tool=name)
                self.scratch.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})
                continue
            await self.step(key, label, "running", json.dumps(safe_args)[:120], tool=name)
            t0 = time.perf_counter()
            async with self.tracer.span(f"tool.{name}", "tool", input=safe_args) as sp:
                status, result, attempts = await run_tool(name, args, self.session, self.turn)
                sp.update(output=result, tool_status=status, tries=attempts)
                if status == "failed":
                    sp["status"] = "error"
            if status == "ok" and name != "search_policies":
                self.turn.tool_outputs.append({"tool": name, "result": result})
            detail = _summarize_tool(name, status, result)
            if attempts > 1 and status == "ok":
                detail += " (succeeded on retry)"
            await self.step(key, label, {"ok": "done", "refused": "refused", "failed": "failed"}[status], detail,
                            tool=name, latency_ms=int((time.perf_counter() - t0) * 1000))
            self.scratch.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result, default=str)})
        self.pending_calls = []

    def _evidence(self) -> list[dict]:
        """Everything a claim may legitimately rest on: retrieved passages, this turn's tool results, and the
        verified account as it is *now* (facts from earlier turns, e.g. the renewal date, are still true)."""
        evidence: list[dict] = list(self.turn.evidence.values()) + self.turn.tool_outputs
        if self.session.verified_customer_id:
            account = crm.public_account(crm.get(self.session.verified_customer_id))
            evidence.append({"source": "current account record (system of record)", "result": account})
            if self.session.completed_actions:
                evidence.append({"source": "actions completed in this session", "result": self.session.completed_actions})
        return evidence

    def _forced_query(self) -> str:
        """Query for code-forced retrieval: combine the classified intent, the verified tier and the customer's
        words. Raw text alone fails on typos and terse phrasing ("plantofree"); the intent label and tier
        give the hybrid search clean terms to match."""
        intent = self.turn.intent.replace("_", " ") if self.turn.intent not in ("unknown", "classifier unavailable") else ""
        tier = f"{self.session.tier} plan" if self.session.tier else ""
        return " ".join(p for p in (intent, tier, self.message) if p)

    def _offer_human(self, reason: str):
        """Any 'shall I connect you with a human?' we write ourselves is backed by a pending proposal, so a
        bare 'yes' next turn opens the ticket deterministically."""
        self.session.pending_action = {"action": "escalate", "target_tier": None, "reason": reason,
                                       "summary": f"Open a ticket for a human specialist about: {reason[:120]}",
                                       "proposed_in_run": self.run_id}

    def _already_done(self) -> bool:
        """The rules say there's nothing to do (already in effect, or e.g. no charges to refund): a plain fact,
        so the reply states it without a proposal or a human-agent offer."""
        return bool(self.turn.refusals) and self.turn.refusals[-1].startswith(("Already done:", "Nothing to do:"))

    def _action_confirmation(self) -> str:
        """Deterministic reply built only from tool results: used when an action was proposed, executed or
        refused but the model's wording could not be verified. Never escalate or contradict the tools."""
        if self._already_done() and not (self.turn.completed_actions or self.turn.proposals):
            # Repeat request for something already in effect: say so plainly, no proposal and no ticket offer.
            note = self.turn.refusals[-1].removeprefix("Already done: ").removeprefix("Nothing to do: ")
            tail = " No further action is needed." if self.turn.refusals[-1].startswith("Already") else ""
            return f"{note[0].upper()}{note[1:]}{tail} Is there anything else I can help with?"
        if self.turn.refusals and not (self.turn.completed_actions or self.turn.proposals):
            self._offer_human(self.turn.refusals[-1])
            return (f"I'm not able to do that: {self.turn.refusals[-1]} "
                    "Would you like me to connect you with a human agent?")
        done = ""
        if self.turn.completed_actions:
            parts = [f"{a['summary']} (confirmation {a['confirmation_id']})" for a in self.turn.completed_actions]
            done = "Done: " + "; ".join(parts) + "."
            if not self.turn.proposals:
                if self.turn.refusals:   # a queued follow-up action was refused by the rules
                    return f"{done} About the other request: {self.turn.refusals[-1]}"
                return done + " Is there anything else I can help with?"
        proposal = self.turn.proposals[-1]
        summary = proposal["summary"]
        cite = f" [{proposal['cite']}]" if proposal.get("cite") else ""
        nxt = (self.session.pending_action or {}).get("next")
        then = {"refund_last_charge": " After that, I'll set up the refund you asked for.",
                "cancel_subscription": " After that, I'll set up the cancellation you asked for."}.get((nxt or {}).get("action"), "")
        lead = f"{done} Next, I can" if done else "I can do this for you:"
        return (f"{lead} {summary[0].lower() + summary[1:]}{cite}. "
                f"Would you like me to go ahead? Reply yes to confirm, or no to cancel.{then}")

    async def verify(self) -> Phase:
        t = self.turn
        answer = self.draft or ""
        if t.escalated:
            self.final_text, self.outcome = answer, "escalated"
            return Phase.RESPOND
        await self.step(f"verify{self.turn.regenerations}", "Verifying grounding", "running")
        if t.requires_policy and t.searched and not t.any_confident_retrieval and not t.action_backed:
            await self.step(f"verify{self.turn.regenerations}", "Verifying grounding", "failed",
                            f"no confident policy match (best similarity {t.best_similarity:.2f})")
            return Phase.CLARIFY

        valid, invalid = guardrails.check_citations(answer, set(t.evidence))
        evidence = self._evidence()
        problems: list[str] = []
        if invalid:
            problems.append(f"cited ids that were not retrieved: {invalid}")
        # Missing inline citations alone is not a failure: the LLM judge below checks the claims against the
        # evidence. (Escalating a correct answer because it lacks a [marker] is a worse outcome.)
        if guardrails.asks_for_confirmation(answer) and not t.proposals and not t.regenerations:
            # Code rule: a "reply yes to confirm" must be backed by a registered proposal, otherwise "yes" has
            # nothing to execute. Ask the model to register it (or drop the question) once.
            t.regenerations += 1
            self.scratch.append({"role": "assistant", "content": answer})
            self.feedback = ("You asked the customer to confirm an action, but no action is registered. If you are "
                             "proposing an account action, call execute_action now (without confirm) so it is "
                             "registered; otherwise do not ask for confirmation.")
            await self.step(f"verify{self.turn.regenerations}", "Verifying grounding", "failed", "asked for confirmation without a registered action → retrying")
            return Phase.PLAN

        verdict = {"supported": True, "unsupported_claims": []}
        # The LLM judge runs only when policy passages were used: policy claims are where hallucination risk
        # lies. Account/action replies are built from tool results and checked deterministically. This also
        # saves one LLM call on most turns, which matters on free-tier rate limits.
        if not problems and t.searched:
            try:
                async with self.tracer.span("guard.grounding", "llm") as sp:
                    verdict, result = await guardrails.verify_grounding(self.llm, answer, evidence)
                    self.tracer.record_llm(sp, result)
                    sp["output"] = verdict
            except LLMUnavailable:
                verdict = {"supported": None, "unsupported_claims": []}
            if verdict["supported"] is False:
                problems.append("unsupported claims: " + "; ".join(verdict["unsupported_claims"] or ["(unspecified)"]))

        if problems and t.action_backed:
            # The tools proposed/executed an action: don't escalate or retry; restate the tool result itself.
            await self.step(f"verify{self.turn.regenerations}", "Verifying grounding", "done",
                            f"{problems[0][:120]} → replaced with a reply built from the action result")
            self.final_text = self._action_confirmation()
            self.confidence = {"grounded": True, "citations": [], "source": "action result"}
            return Phase.RESPOND
        if problems:
            if t.regenerations < 1:
                t.regenerations += 1
                self.scratch.append({"role": "assistant", "content": answer})
                self.feedback = ("Your previous draft failed the grounding check: " + " | ".join(problems) +
                                 ". Rewrite it using ONLY the tool results above, citing passage ids exactly as given. "
                                 "If the evidence does not answer the question, say so and offer a human agent.")
                await self.step(f"verify{self.turn.regenerations}", "Verifying grounding", "failed", problems[0][:160] + " → regenerating")
                return Phase.PLAN
            await self.step(f"verify{self.turn.regenerations}", "Verifying grounding", "failed", problems[0][:160] + " → escalating")
            return Phase.ESCALATE

        grounded = verdict["supported"]
        self.confidence = {"retrieval_similarity": round(t.best_similarity, 3) if t.searched else None,
                           "grounded": grounded, "citations": valid}
        if not t.searched:
            detail = "no policy claims; account facts come from tools"
        else:
            detail = "grounded" if grounded else "verifier unavailable, unverified"
        if valid:
            detail += f" · {len(valid)} citation(s)"
        await self.step(f"verify{self.turn.regenerations}", "Verifying grounding", "done", detail)
        self.final_text = answer
        return Phase.RESPOND

    async def confirm_pending(self) -> Phase:
        pending = self.session.pending_action
        self.turn.resolved_pending = True
        self.turn.confirmed_by_code = True
        if pending["action"] == "escalate":
            await self.run_code_tool("escalate_to_human", {"reason": pending.get("reason", ""), "summary": self.message})
            result = json.loads(self.scratch[-1]["content"])
            if result.get("status") == "already_open":
                self.final_text, self.outcome = prompts.ALREADY_OPEN_REPLY.format(ticket=result["ticket_id"]), "escalated"
            elif result.get("status") == "created":
                self.final_text = (f"Done: I've opened ticket {result['ticket_id']} for a human specialist. "
                                   "They'll follow up by email within 1 business day.")
                self.outcome = "escalated"
            elif result.get("status") == "verification_required":
                self.final_text = ("Happy to. Tickets are tied to your account, so please share your account email and "
                                   "4-digit PIN and I'll open it right away.")
            else:
                self.final_text = "I couldn't open a ticket right now. Please try again in a moment."
            return Phase.RESPOND
        args = {"action": pending["action"], "confirm": True}
        if pending.get("target_tier"):
            args["target_tier"] = pending["target_tier"]
        await self.run_code_tool("execute_action", args)
        result = json.loads(self.scratch[-1]["content"])
        if result.get("status") == "completed":
            if pending.get("next"):
                await self.run_code_tool("execute_action", dict(pending["next"]))   # propose the queued action
            self.final_text = self._action_confirmation()
        elif result.get("status") == "refused":
            reason = result["reason"].split(" Relevant policy ids")[0]
            self._offer_human(reason)
            self.final_text = f"I couldn't complete that: {reason} Would you like me to connect you with a human agent?"
        else:
            self.final_text = ("I wasn't able to complete that right now because a system is unavailable. Nothing "
                               "has been changed. You can say yes again in a moment, or I can connect you with a human agent.")
        self.confidence = {"grounded": True, "source": "action result"}
        return Phase.RESPOND

    async def dismiss_pending(self) -> Phase:
        summary = self.session.pending_action["summary"]
        self.session.pending_action = None
        self.turn.resolved_pending = True
        await self.step("dismiss", "Cancelling proposed action", "done", f"dropped: {summary}")
        self.final_text = "No problem, I won't make that change. Is there anything else I can help with?"
        return Phase.RESPOND

    async def clarify(self) -> Phase:
        """Ask one short clarifying question instead of escalating, unless we already asked last turn."""
        low_retrieval = self.turn.searched and not self.turn.any_confident_retrieval
        if guardrails.asks_agent_to_do(self.message) and not self.session.pending_action:
            # "Can you turn on 2FA for me?": there is no tool for it. Say so plainly instead of asking the
            # customer to rephrase or opening a ticket.
            self.final_text, self.outcome = prompts.CANT_DO_REPLY, "answered"
            await self.step("clarify", "Explaining what I can do", "done", "no action available for this request")
            return Phase.RESPOND
        existing = None if self.session.pending_action else await find_open_ticket(self.session, self.message)
        if existing:
            # Same question as an open ticket: point to it instead of clarifying and escalating all over again.
            self.final_text, self.outcome = prompts.ALREADY_OPEN_REPLY.format(ticket=existing), "escalated"
            await self.step("clarify", "Checking open tickets", "done", f"already open: {existing}")
            return Phase.RESPOND
        if not low_retrieval and (self.mode == "voice" or self.session.pending_action):
            # An unclear voice fragment (or an unclear turn while a proposal is open) is not a reason for a
            # ticket: say we didn't catch it, keep the proposal open, and never escalate on unclear speech.
            self._keep_pending()
            self.final_text, self.outcome = prompts.MISHEARD_REPLY + self._still_pending(), "clarify"
            await self.step("clarify", "Asking to clarify", "done", "unclear turn: asked again, nothing escalated")
            return Phase.RESPOND
        if self.session.clarification_pending:
            await self.step("clarify", "Asking to clarify", "skipped", "already asked once → escalating")
            return Phase.ESCALATE
        self.final_text = prompts.clarify_reply(self.turn.intent, low_retrieval)
        self.outcome = "clarify"
        self.session.clarification_pending = True
        await self.step("clarify", "Asking to clarify", "done",
                        "no confident policy match" if low_retrieval else "request unclear")
        return Phase.RESPOND

    async def escalate(self) -> Phase:
        if self.turn.action_backed:
            # e.g. step budget ran out after an action proposal/execution: restate it instead of escalating.
            self.final_text, self.outcome = self._action_confirmation(), "answered"
            await self.step("escalate", "Confirming completed action", "done", "action already executed; no escalation")
            return Phase.RESPOND
        reason = f"Low confidence or unresolved: {self.message[:200]}"
        await self.step("escalate", "Escalating to a human agent", "running")
        status, result, _ = await run_tool("escalate_to_human", {"reason": reason, "summary": self.message[:500],
                                                                 "_system": True}, self.session, self.turn)
        if self.turn.high_risk:
            why = "This needs a specialist's attention"
        elif self.session.clarification_pending:
            why = "Even with the extra detail I couldn't find a confident answer in our policies"
        else:
            why = "I want to be sure you get an accurate answer, and I couldn't confirm this from our policies"
        if status == "ok" and result.get("status") == "verification_required":
            self.final_text = prompts.VERIFY_FOR_TICKET_REPLY.format(why=why)
            await self.step("escalate", "Escalating to a human agent", "done", "waiting for verification to open ticket")
        elif status == "ok" and result.get("status") == "already_open":
            self.final_text = prompts.ALREADY_OPEN_REPLY.format(ticket=result["ticket_id"])
            await self.step("escalate", "Escalating to a human agent", "done", f"already open: {result['ticket_id']}")
        elif status == "ok":
            self.final_text = (f"{why}, so I've passed it to a human specialist (ticket {result['ticket_id']}). "
                               "They'll follow up by email within 1 business day.")
            await self.step("escalate", "Escalating to a human agent", "done", f"ticket {result['ticket_id']}")
        else:
            lookup = ("I can't reach our policy system right now" if "search_policies" in self.turn.failed_tools
                      else "I couldn't confirm this from our policies")
            self.final_text = (f"{lookup}, and the ticketing system is unavailable too. Please try again in a few "
                               "minutes, or ask for a human agent at support@example.com and we'll pick it up.")
            await self.step("escalate", "Escalating to a human agent", "failed", "ticketing unavailable")
        self.outcome = "escalated"
        self.confidence = {"retrieval_similarity": round(self.turn.best_similarity, 3), "grounded": False}
        return Phase.RESPOND

    async def degraded(self) -> Phase:
        ticket = ""
        # Verification is deterministic code (done in guard), so it still works when every LLM is down and the
        # outage ticket is tied to the account. One ticket per conversation: later failing turns reuse it.
        if self.session.verified_customer_id and self.session.tickets:
            ticket = f" and your ticket {self.session.tickets[-1]} is already open so a human can follow up"
        elif self.session.verified_customer_id:
            wanted = guardrails.requested_actions(self.message)   # e.g. "I want to upgrade to Pro"
            carry = {**wanted[0], "summary": guardrails.describe_action(wanted[0])} if wanted else None
            status, result, _ = await run_tool("escalate_to_human", {"reason": "LLM outage", "summary": self.message,
                                                                     "_system": True, "_carry": carry},
                                               self.session, self.turn)
            if status == "ok" and result.get("status") == "already_open":
                ticket = f" and your ticket {result['ticket_id']} is already open so a human can follow up"
            elif status == "ok":
                ticket = f" and I've opened ticket {result['ticket_id']} so a human can follow up"
        else:
            ticket = "; if you'd like a human to follow up, send your account email and 4-digit PIN and I'll open a ticket"
        self.final_text, self.outcome = prompts.DEGRADED_REPLY.format(ticket=ticket), "degraded"
        return Phase.RESPOND

    async def respond(self) -> Phase:
        note = self.turn.status_note
        if note and self.outcome == "answered" and not STATUS_WORDS.search(self.final_text or ""):
            # Code guarantees a non-active account status is never left out of the reply.
            self.final_text = f"{(self.final_text or '').rstrip()}\n\nPlease note: {note}"
        if self.outcome != "clarify":
            self.session.clarification_pending = False
        pending = self.session.pending_action
        if pending and pending.get("proposed_in_run") != self.run_id and not self.turn.resolved_pending:
            # A proposal is only confirmable by the very next message. Anything else expires it, so a later,
            # unrelated "yes" can never execute a stale action.
            self.session.pending_action = None
        text = self.final_text or "Sorry, I couldn't produce an answer. Would you like me to connect you with a human agent?"
        text = self._strip_unverified_names(text)
        citations = [
            {"id": c, "source": self.turn.evidence[c]["source"]}
            for c in guardrails.extract_citations(text) if c in self.turn.evidence
        ]
        meta = {"run_id": self.run_id, "outcome": self.outcome, "citations": citations, "confidence": self.confidence}
        await memory.add_message(self.session_id, "assistant", text, self.mode, meta)
        await self._emit("answer", {"run_id": self.run_id, "text": text, **meta, "end_voice": self.end_voice,
                                    "session": self.session.public_json()})
        return Phase.DONE
