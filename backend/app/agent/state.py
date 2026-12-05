"""Two kinds of state, kept deliberately separate:

* SessionState is durable conversation memory. It is persisted in Postgres after every turn and shared by
  chat and voice (same session id), so a customer verified by voice is still verified when they type.
  It holds *facts established by tools*, never facts the model merely asserted.
* TurnState is scratch space for one agent run: evidence gathered, guard results, step counts.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum


class Phase(str, Enum):
    GUARD = "guard"          # scope / injection classification
    PLAN = "plan"            # LLM decides: call tools or answer
    ACT = "act"              # execute tool calls (policy-checked, retried)
    VERIFY = "verify"        # grounding + citation checks on the draft answer
    RESPOND = "respond"      # deliver the verified answer
    CONFIRM = "confirm"      # "yes" to a pending proposal -> execute it deterministically (no LLM)
    DISMISS = "dismiss"      # "no" to a pending proposal  -> clear it and acknowledge (no LLM)
    CLARIFY = "clarify"      # unclear request or no confident match -> ask one short question
    ESCALATE = "escalate"    # still unclear after clarifying / high risk / out of budget -> human handoff
    DECLINE = "decline"      # out of scope
    DEGRADED = "degraded"    # LLM unavailable -> safe canned reply
    DONE = "done"


@dataclass
class SessionState:
    verified_customer_id: str | None = None
    verified_email: str | None = None
    customer_name: str | None = None
    tier: str | None = None
    contract_status: str | None = None
    account_loaded: bool = False
    failed_verifications: int = 0
    pending_action: dict | None = None      # proposed action awaiting the customer's explicit "yes"
    completed_actions: list[dict] = field(default_factory=list)
    tickets: list[str] = field(default_factory=list)
    clarification_pending: bool = False     # the previous assistant turn asked the customer to clarify
    # Credentials exactly as the customer typed/said them (captured by code from their messages). Verification
    # uses only these, never values the model supplies, so a PIN can't be guessed or hallucinated.
    cited_ticket: str | None = None         # ticket id the customer quoted (shown again once they verify)
    resumed_ticket: dict | None = None      # {id, transcript}: earlier conversation the verified owner picked up
    offered_email: str | None = None
    offered_pin: str | None = None          # kept only until the next verification attempt; never sent to the UI

    @property
    def verification_locked(self) -> bool:
        return self.failed_verifications >= 3

    def to_json(self) -> dict:
        return asdict(self)

    def public_json(self) -> dict:
        """What the browser gets: no PIN."""
        return {k: v for k, v in asdict(self).items() if k != "offered_pin"}

    @classmethod
    def from_json(cls, data: dict | None) -> "SessionState":
        known = {k: v for k, v in (data or {}).items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def facts_for_prompt(self) -> str:
        if not self.verified_customer_id:
            locked = " Verification is LOCKED after 3 failed attempts; offer a human agent." if self.verification_locked else ""
            return f"Identity: NOT verified.{locked}"
        parts = [f"Identity: verified as {self.customer_name} ({self.verified_customer_id})."]
        if self.account_loaded:
            parts.append(f"Plan tier: {self.tier}. Contract status: {self.contract_status}.")
        if self.pending_action:
            parts.append(f"Pending action awaiting customer confirmation: {self.pending_action['summary']}")
        if self.completed_actions:
            parts.append("Completed actions: " + "; ".join(a["summary"] for a in self.completed_actions[-3:]))
        if self.tickets:
            parts.append("Open escalation tickets: " + ", ".join(self.tickets))
        return " ".join(parts)


@dataclass
class TurnState:
    run_id: str
    user_message: str
    mode: str = "chat"
    session_id: str = ""
    in_scope: bool = True
    requires_policy: bool = True
    intent: str = "unknown"
    clear: bool = True
    high_risk: bool = False
    llm_steps: int = 0
    regenerations: int = 0
    searched: bool = False
    any_confident_retrieval: bool = False
    best_similarity: float = 0.0
    evidence: dict[str, dict] = field(default_factory=dict)       # cite_id -> chunk (for grounding)
    tool_outputs: list[dict] = field(default_factory=list)        # account/tool facts (also evidence)
    escalated: bool = False
    tool_failures: int = 0
    completed_actions: list[dict] = field(default_factory=list)   # actions executed in THIS turn
    proposals: list[dict] = field(default_factory=list)           # action proposals returned in THIS turn
    refusals: list[str] = field(default_factory=list)             # actions refused by business rules THIS turn
    resolved_pending: bool = False
    confirmed_by_code: bool = False                               # deterministic "yes" path is executing
    status_note: str | None = None                                # non-active account status seen this turn                                # this turn confirmed or dismissed a proposal

    @property
    def action_backed(self) -> bool:
        """The reply is about an action the tools proposed, executed or refused this turn: the tool result is
        the evidence, so the reply never escalates (worst case it restates the tool result)."""
        return bool(self.completed_actions or self.proposals or self.refusals)
