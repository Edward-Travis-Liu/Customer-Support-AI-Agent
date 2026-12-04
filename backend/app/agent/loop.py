r"""The agent: an explicit state machine around an LLM tool-calling loop.

    GUARD --out of scope--> DECLINE ------------------------------\
      |                                                           |
      v                                                           v
    PLAN <-------- ACT        (LLM picks tools; code runs them)  RESPOND -> DONE
      |  \--tool calls--^                                         ^
      |                                                           |
      +--draft answer--> VERIFY --grounded------------------------+
      |                    |--ungrounded (1 retry)--> PLAN        |
      |                    \--still ungrounded / low confidence--> ESCALATE
      \--LLM unavailable--> DEGRADED -----------------------------/

Why a hand-written state machine instead of a framework: every transition is visible in ~one screen of
code, each phase emits a UI step and a trace span, and the guard rails (forced retrieval, step budget,
grounding retry, escalation) are explicit transitions rather than prompt suggestions. LangGraph would
model the same thing as nodes + conditional edges; the README maps one to the other.
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Awaitable, Callable

from app import memory
from app.agent import guardrails, prompts
from app.agent.state import Phase, SessionState, TurnState
from app.agent.tools import TOOLS, run_tool, tool_schemas
from app.config import get_settings
from app.llm.client import LLMClient, LLMUnavailable
from app.tracing import Tracer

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
        return f"ticket {result['ticket_id']}"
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
            Phase.ESCALATE: self.escalate, Phase.DECLINE: self.respond, Phase.DEGRADED: self.degraded,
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
        try:
            async with self.tracer.span("guard.classify", "llm") as sp:
                verdict, result = await guardrails.classify(self.llm, self.message, self.history)
                self.tracer.record_llm(sp, result)
                sp["output"] = verdict
        except LLMUnavailable:
            # Fail closed on grounding: assume the question needs policy evidence.
            verdict = {"in_scope": True, "requires_policy": True, "intent": "classifier unavailable", "injection": False}
        self.turn.in_scope, self.turn.requires_policy = verdict["in_scope"], verdict["requires_policy"]
        self.turn.intent = verdict["intent"]
        if verdict["injection"]:
            self.final_text, self.outcome = prompts.INJECTION_REPLY, "blocked"
            await self.step("guard", "Checking scope & safety", "done", "blocked: instruction override attempt")
            return Phase.DECLINE
        if not verdict["in_scope"]:
            self.final_text, self.outcome = prompts.OUT_OF_SCOPE_REPLY, "out_of_scope"
            await self.step("guard", "Checking scope & safety", "done", f"out of scope ({verdict['intent']})")
            return Phase.DECLINE
        await self.step("guard", "Checking scope & safety", "done",
                        f"intent: {verdict['intent']} · grounding {'required' if verdict['requires_policy'] else 'not required'}")
        return Phase.PLAN

    def _messages(self) -> list[dict]:
        system = prompts.SYSTEM_PROMPT.format(facts=self.session.facts_for_prompt())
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
                result = await self.llm.chat(messages, tools=tool_schemas())
                self.tracer.record_llm(sp, result)
                sp["output"] = {"content": result.content, "tool_calls": result.tool_calls}
        except LLMUnavailable as e:
            await self.step(f"plan{self.turn.llm_steps}", label, "failed", "all LLM providers unavailable", attempts=e.attempts)
            return Phase.DEGRADED
        if result.fell_back:
            failed = [f"{a['provider']}: {a['status']}" for a in result.attempts if a["status"] != "ok"]
            await self.step(f"fallback{self.turn.llm_steps}", "LLM fallback", "done",
                            f"{', '.join(failed)} → answered by {result.provider}", attempts=result.attempts)
        self.feedback = None

        if result.tool_calls:
            self.pending_calls = result.tool_calls
            self.scratch.append({"role": "assistant", "content": result.content or None, "tool_calls": [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["args"])}}
                for c in result.tool_calls]})
            names = ", ".join(c["name"] for c in result.tool_calls)
            await self.step(f"plan{self.turn.llm_steps}", label, "done", f"decided to call {names}")
            return Phase.ACT

        self.draft = (result.content or "").strip()
        if self.turn.requires_policy and not self.turn.searched and not self.turn.escalated:
            # The model tried to answer a policy question from memory. Code forces retrieval first.
            await self.step(f"plan{self.turn.llm_steps}", label, "done", "drafted without sources → forcing policy search")
            call = {"id": f"forced_{self.turn.llm_steps}", "name": "search_policies", "args": {"query": self.message}}
            self.pending_calls = [call]
            self.scratch.append({"role": "assistant", "content": None, "tool_calls": [
                {"id": call["id"], "type": "function", "function": {"name": call["name"], "arguments": json.dumps(call["args"])}}]})
            return Phase.ACT
        await self.step(f"plan{self.turn.llm_steps}", label, "done", "drafted answer")
        return Phase.VERIFY

    async def act(self) -> Phase:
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
        return Phase.PLAN

    async def verify(self) -> Phase:
        t = self.turn
        answer = self.draft or ""
        if t.escalated:
            self.final_text, self.outcome = answer, "escalated"
            return Phase.RESPOND
        await self.step("verify", "Verifying grounding", "running")
        if t.requires_policy and t.searched and not t.any_confident_retrieval:
            await self.step("verify", "Verifying grounding", "failed",
                            f"retrieval confidence too low (best similarity {t.best_similarity:.2f})")
            return Phase.ESCALATE

        valid, invalid = guardrails.check_citations(answer, set(t.evidence))
        evidence = list(t.evidence.values()) + t.tool_outputs
        problems: list[str] = []
        if invalid:
            problems.append(f"cited ids that were not retrieved: {invalid}")
        if t.requires_policy and t.evidence and not valid:
            problems.append("policy statements have no citations")

        verdict = {"supported": True, "unsupported_claims": []}
        if not problems and evidence:
            try:
                async with self.tracer.span("guard.grounding", "llm") as sp:
                    verdict, result = await guardrails.verify_grounding(self.llm, answer, evidence)
                    self.tracer.record_llm(sp, result)
                    sp["output"] = verdict
            except LLMUnavailable:
                verdict = {"supported": None, "unsupported_claims": []}
            if verdict["supported"] is False:
                problems.append("unsupported claims: " + "; ".join(verdict["unsupported_claims"] or ["(unspecified)"]))

        if problems:
            if t.regenerations < 1:
                t.regenerations += 1
                self.scratch.append({"role": "assistant", "content": answer})
                self.feedback = ("Your previous draft failed the grounding check: " + " | ".join(problems) +
                                 ". Rewrite it using ONLY the tool results above, citing passage ids exactly as given. "
                                 "If the evidence does not answer the question, say so and call escalate_to_human.")
                await self.step("verify", "Verifying grounding", "failed", problems[0][:160] + " → regenerating")
                return Phase.PLAN
            await self.step("verify", "Verifying grounding", "failed", problems[0][:160] + " → escalating")
            return Phase.ESCALATE

        grounded = verdict["supported"]
        self.confidence = {"retrieval_similarity": round(t.best_similarity, 3) if t.searched else None,
                           "grounded": grounded, "citations": valid}
        detail = ("grounded" if grounded else "verifier unavailable, unverified") if evidence else "no factual claims to check"
        if valid:
            detail += f" · {len(valid)} citation(s)"
        await self.step("verify", "Verifying grounding", "done", detail)
        self.final_text = answer
        return Phase.RESPOND

    async def escalate(self) -> Phase:
        reason = f"Low confidence or unresolved: {self.message[:200]}"
        await self.step("escalate", "Escalating to a human agent", "running")
        status, result, _ = await run_tool("escalate_to_human", {"reason": reason, "summary": self.message[:500]},
                                           self.session, self.turn)
        if status == "ok":
            self.final_text = ("I want to be sure you get an accurate answer, and I couldn't confirm this from our "
                               f"policies, so I've passed it to a human specialist (ticket {result['ticket_id']}). "
                               "They'll follow up by email within 1 business day.")
            await self.step("escalate", "Escalating to a human agent", "done", f"ticket {result['ticket_id']}")
        else:
            self.final_text = ("I couldn't confirm this from our policies and the ticketing system is unavailable right "
                               "now. Please ask for a human agent at support@orbitly.example and we'll pick it up.")
            await self.step("escalate", "Escalating to a human agent", "failed", "ticketing unavailable")
        self.outcome = "escalated"
        self.confidence = {"retrieval_similarity": round(self.turn.best_similarity, 3), "grounded": False}
        return Phase.RESPOND

    async def degraded(self) -> Phase:
        ticket = ""
        if self.session.verified_customer_id:
            status, result, _ = await run_tool("escalate_to_human", {"reason": "LLM outage", "summary": self.message},
                                               self.session, self.turn)
            if status == "ok":
                ticket = f" and I've opened ticket {result['ticket_id']} so a human can follow up"
        self.final_text, self.outcome = prompts.DEGRADED_REPLY.format(ticket=ticket), "degraded"
        return Phase.RESPOND

    async def respond(self) -> Phase:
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
