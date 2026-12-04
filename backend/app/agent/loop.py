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
from app.agent.tools import TOOLS, run_tool, tool_schemas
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
        return f"ticket {result['ticket_id']}" if result.get("ticket_id") else "offered a human agent (awaiting yes)"
    return status


class AgentRun:
    def __init__(self, session_id: str, message: str, mode: str, llm: LLMClient, emit: Emit):
        self.session_id, self.message, self.mode = session_id, message.strip(), mode
        self.llm, self._emit = llm, emit
        self.run_id = f"run_{uuid.uuid4().hex[:12]}"
        self.tracer = Tracer(self.run_id, emit)
        self.turn = TurnState(run_id=self.run_id, user_message=self.message, mode=mode)
        self.session: SessionState = SessionState()
        self.history: list[dict] = []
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

    def _messages(self) -> list[dict]:
        facts = self.session.facts_for_prompt()
        if self.session.account_loaded and self.session.verified_customer_id:
            account = crm.public_account(crm.get(self.session.verified_customer_id))
            facts += " Current account record (live, no need to call get_account): " + json.dumps(account, default=str)
        system = prompts.SYSTEM_PROMPT.format(facts=facts)
        if self.mode == "voice":
            system += prompts.VOICE_ADDENDUM
        msgs = [{"role": "system", "content": system}]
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
        chain = " → ".join(f"{a['provider']}/{a.get('model', '?')}: {a['status']}" for a in result.attempts)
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
        if self.turn.proposals or self.turn.completed_actions:
            # An action was proposed or executed: the reply is built from the tool result in code. Grounded by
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

    def _action_confirmation(self) -> str:
        """Deterministic reply built only from tool results: used when an action was proposed, executed or
        refused but the model's wording could not be verified. Never escalate or contradict the tools."""
        if self.turn.refusals and not (self.turn.completed_actions or self.turn.proposals):
            self._offer_human(self.turn.refusals[-1])
            return (f"I'm not able to do that: {self.turn.refusals[-1]} "
                    "Would you like me to connect you with a human agent?")
        if self.turn.completed_actions:
            parts = [f"{a['summary']} (confirmation {a['confirmation_id']})" for a in self.turn.completed_actions]
            return "Done: " + "; ".join(parts) + ". Is there anything else I can help with?"
        proposal = self.turn.proposals[-1]
        summary = proposal["summary"]
        cite = f" [{proposal['cite']}]" if proposal.get("cite") else ""
        return (f"I can do this for you: {summary[0].lower() + summary[1:]}{cite}. "
                "Would you like me to go ahead? Reply yes to confirm, or no to cancel.")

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
            if result.get("status") == "created":
                self.final_text = (f"Done: I've opened ticket {result['ticket_id']} for a human specialist. "
                                   "They'll follow up by email within 1 business day.")
                self.outcome = "escalated"
            else:
                self.final_text = "I couldn't open a ticket right now. Please try again in a moment."
            return Phase.RESPOND
        args = {"action": pending["action"], "confirm": True}
        if pending.get("target_tier"):
            args["target_tier"] = pending["target_tier"]
        await self.run_code_tool("execute_action", args)
        result = json.loads(self.scratch[-1]["content"])
        if result.get("status") == "completed":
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
        if self.session.clarification_pending:
            await self.step("clarify", "Asking to clarify", "skipped", "already asked once → escalating")
            return Phase.ESCALATE
        low_retrieval = self.turn.searched and not self.turn.any_confident_retrieval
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
        if status == "ok":
            if self.turn.high_risk:
                why = "This needs a specialist's attention"
            elif self.session.clarification_pending:
                why = "Even with the extra detail I couldn't find a confident answer in our policies"
            else:
                why = "I want to be sure you get an accurate answer, and I couldn't confirm this from our policies"
            self.final_text = (f"{why}, so I've passed it to a human specialist (ticket {result['ticket_id']}). "
                               "They'll follow up by email within 1 business day.")
            await self.step("escalate", "Escalating to a human agent", "done", f"ticket {result['ticket_id']}")
        else:
            self.final_text = ("I couldn't confirm this from our policies and the ticketing system is unavailable right "
                               "now. Please ask for a human agent at support@example.com and we'll pick it up.")
            await self.step("escalate", "Escalating to a human agent", "failed", "ticketing unavailable")
        self.outcome = "escalated"
        self.confidence = {"retrieval_similarity": round(self.turn.best_similarity, 3), "grounded": False}
        return Phase.RESPOND

    async def degraded(self) -> Phase:
        ticket = ""
        if self.session.verified_customer_id:
            status, result, _ = await run_tool("escalate_to_human", {"reason": "LLM outage", "summary": self.message,
                                                                     "_system": True}, self.session, self.turn)
            if status == "ok":
                ticket = f" and I've opened ticket {result['ticket_id']} so a human can follow up"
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
        citations = [
            {"id": c, "source": self.turn.evidence[c]["source"]}
            for c in guardrails.extract_citations(text) if c in self.turn.evidence
        ]
        meta = {"run_id": self.run_id, "outcome": self.outcome, "citations": citations, "confidence": self.confidence}
        await memory.add_message(self.session_id, "assistant", text, self.mode, meta)
        await self._emit("answer", {"run_id": self.run_id, "text": text, **meta,
                                    "session": self.session.to_json()})
        return Phase.DONE
