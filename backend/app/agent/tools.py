"""Tools the agent can call, plus the policy layer that guards them.

Key principle: **the model chooses, the code decides.** The LLM picks which tool to call and with what
arguments, but every precondition and business rule is enforced here in code:

  * get_account takes no customer id. It always reads the *verified* customer, so a prompt-injected
    "look up carol@example.com" cannot leak another account.
  * search_policies applies the tier filter from verified session state, not from model arguments.
  * execute_action is refused until identity is verified and the account is loaded, applies eligibility
    rules (refund windows, past-due, Enterprise contracts) itself, and is two-phase: the first call only
    *proposes* the action; it runs only when called again with confirm=true in a *later* turn, after the
    customer said yes. The model cannot self-confirm within one turn.

A refused precondition is returned to the model as data ("status": "refused") so it can recover, e.g.
by asking for the customer's email and PIN. Infrastructure failures are retried once, then reported.
"""
from __future__ import annotations

import asyncio
import math
import random
from dataclasses import dataclass
from typing import Awaitable, Callable

from app import chaos
from app.agent import crm
from app.agent.state import SessionState, TurnState
from app.config import get_settings
from app.rag import retriever


class Refused(Exception):
    """A policy precondition failed. Not an error: the model is told why and can recover."""


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    handler: Callable[[dict, SessionState, TurnState], Awaitable[dict]]
    label: str                     # human-friendly step label for the UI

    def schema(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


async def _simulated_latency():
    await asyncio.sleep(random.uniform(0.15, 0.45))   # mock backends answer instantly; make progress visible


# ---------------------------------------------------------------- handlers

async def verify_identity(args: dict, s: SessionState, t: TurnState) -> dict:
    if s.verification_locked:
        raise Refused("Verification is locked after 3 failed attempts. Offer to escalate to a human agent.")
    await _simulated_latency()
    customer = crm.find_by_email(args.get("email", ""))
    if not customer or str(args.get("pin", "")).strip() != customer["pin"]:
        s.failed_verifications += 1
        left = max(0, 3 - s.failed_verifications)
        return {"verified": False, "attempts_left": left,
                "message": "Email and PIN do not match." if left else "Verification locked."}
    s.verified_customer_id, s.customer_name = customer["customer_id"], customer["name"]
    s.account_loaded, s.pending_action = False, None
    return {"verified": True, "customer_id": customer["customer_id"], "name": customer["name"]}


async def get_account(args: dict, s: SessionState, t: TurnState) -> dict:
    if not s.verified_customer_id:
        raise Refused("Identity is not verified. Ask the customer for their account email and 4-digit support PIN.")
    await _simulated_latency()
    account = crm.public_account(crm.get(s.verified_customer_id))
    s.tier, s.contract_status, s.account_loaded = account["tier"], account["contract_status"], True
    return account


async def search_policies(args: dict, s: SessionState, t: TurnState) -> dict:
    query = (args.get("query") or t.user_message).strip()
    tiers = [s.tier] if s.account_loaded and s.tier else None     # tier filter comes from verified state only
    result = await retriever.search(query, tiers=tiers)
    t.searched = True
    t.best_similarity = max(t.best_similarity, result.top_similarity)
    t.any_confident_retrieval |= result.confident
    if not result.confident:
        return {"results": [], "confidence": "low", "top_similarity": round(result.top_similarity, 3),
                "note": "No policy passage is relevant enough to answer from. Do not guess: escalate to a human."}
    for hit in result.hits:
        t.evidence[hit.cite_id] = hit.for_prompt()
    return {"tier_filter": tiers or "none (customer not verified)", "confidence": "ok",
            "top_similarity": round(result.top_similarity, 3),
            "results": [h.for_prompt() for h in result.hits]}


def _months_used(days: int) -> int:
    return max(1, math.ceil(days / 30))


def _check_eligibility(action: str, c: dict, target_tier: str | None) -> tuple[str, dict]:
    """Business rules from the policy docs, enforced in code. Returns (summary, effect) or raises Refused."""
    tier, status, lc = c["tier"], c["contract_status"], c.get("last_charge")
    if action == "refund_last_charge":
        if tier == "free" or not lc:
            raise Refused("Free plan accounts have no charges to refund (Refund Policy > Free plan).")
        if tier == "enterprise":
            raise Refused("Enterprise refunds and credits are handled by the account manager, not support.")
        if status == "past_due":
            raise Refused("Account is past due: refunds are not possible until the balance is settled.")
        if lc.get("refunded"):
            raise Refused("The most recent charge has already been refunded.")
        if c["billing"] == "monthly":
            if lc["days_ago"] > 14:
                raise Refused(f"Monthly charge is {lc['days_ago']} days old; the refund window is 14 days.")
            amount = lc["amount"]
            return f"Full refund of ${amount:.2f} for the last monthly charge", {"refund_amount": amount}
        if lc["days_ago"] > 30:
            raise Refused(f"Annual charge is {lc['days_ago']} days old; the refund window is 30 days.")
        used = _months_used(lc["days_ago"])
        amount = round(lc["amount"] * (12 - used) / 12, 2)
        return (f"Prorated refund of ${amount:.2f} ({12 - used} unused months) for the annual charge",
                {"refund_amount": amount})
    if action == "change_plan":
        if target_tier not in ("free", "pro", "enterprise"):
            raise Refused("change_plan needs target_tier: free, pro or enterprise.")
        if target_tier == tier:
            raise Refused(f"The account is already on {tier}.")
        if tier == "enterprise":
            raise Refused("Enterprise plan changes go through the account manager.")
        if status == "past_due" and target_tier != "free":
            raise Refused("Past-due accounts can only downgrade to Free until the balance is settled.")
        if target_tier == "enterprise":
            return "Create a sales handoff for an Enterprise upgrade (an account executive replies within 2 business days)", {"handoff": True}
        if target_tier == "pro":
            return "Upgrade to Pro immediately (first charge today)", {"new_tier": "pro"}
        return "Downgrade to Free at the end of the current billing period (no partial refund)", {"scheduled_change": "downgrade to free at period end"}
    if action == "cancel_subscription":
        if tier == "free":
            raise Refused("Free plans have no subscription to cancel.")
        if tier == "enterprise":
            raise Refused("Enterprise contracts cannot be cancelled by support; route to the account manager.")
        if status in ("expired", "cancelled"):
            raise Refused("The subscription is already expired or cancelled.")
        return "Cancel Pro at the end of the current billing period (no automatic refund)", {"scheduled_change": "cancel at period end"}
    raise Refused(f"Unknown action {action}.")


async def execute_action(args: dict, s: SessionState, t: TurnState) -> dict:
    if not s.verified_customer_id:
        raise Refused("Identity is not verified. Verify the customer before taking any action.")
    if not s.account_loaded:
        raise Refused("Call get_account first so the action is checked against the current plan and contract.")
    action, target = args.get("action"), args.get("target_tier")
    customer = crm.get(s.verified_customer_id)
    summary, effect = _check_eligibility(action, customer, target)
    proposal = {"action": action, "target_tier": target, "summary": summary}

    pending = s.pending_action
    same = pending and pending["action"] == action and pending.get("target_tier") == target
    if not args.get("confirm") or not same or pending["proposed_in_run"] == t.run_id:
        s.pending_action = {**proposal, "proposed_in_run": t.run_id}
        return {"status": "confirmation_required", "proposal": summary,
                "instruction": "Describe this to the customer and ask for an explicit yes. Call again with confirm=true only after they agree."}

    await _simulated_latency()
    if "refund_amount" in effect:
        customer["last_charge"]["refunded"] = True
    if "new_tier" in effect:
        customer["tier"] = effect["new_tier"]
        s.tier = effect["new_tier"]
    if "scheduled_change" in effect:
        customer["scheduled_change"] = effect["scheduled_change"]
    confirmation = crm.new_id("ACT")
    s.pending_action = None
    s.completed_actions.append({"action": action, "summary": summary, "confirmation": confirmation})
    return {"status": "completed", "confirmation_id": confirmation, "summary": summary}


async def escalate_to_human(args: dict, s: SessionState, t: TurnState) -> dict:
    await _simulated_latency()
    ticket = crm.new_id("ESC")
    s.tickets.append(ticket)
    t.escalated = True
    return {"ticket_id": ticket, "queue": "billing" if "bill" in (args.get("reason") or "").lower() else "support",
            "expected_response": "within 1 business day by email"}


# ---------------------------------------------------------------- registry

TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("verify_identity",
         "Verify the customer's identity with their account email and 4-digit support PIN. Required before any "
         "account-specific information or action.",
         {"type": "object", "properties": {"email": {"type": "string"}, "pin": {"type": "string"}},
          "required": ["email", "pin"]},
         verify_identity, "Verifying identity"),
    Tool("get_account",
         "Get the verified customer's subscription tier, billing cycle, contract status, last charge and renewal date.",
         {"type": "object", "properties": {}},
         get_account, "Checking subscription & contract"),
    Tool("search_policies",
         "Search Orbitly support policies and product guides. Results are filtered to the customer's tier once their "
         "account is loaded. Use for ANY question about rules, limits, refunds, billing, plans, security or features.",
         {"type": "object", "properties": {"query": {"type": "string", "description": "a focused search query"}},
          "required": ["query"]},
         search_policies, "Searching tier-specific policies"),
    Tool("execute_action",
         "Propose or execute an account action. First call (without confirm) returns a proposal to show the customer; "
         "call again with confirm=true only after the customer explicitly agrees in a later message.",
         {"type": "object", "properties": {
             "action": {"type": "string", "enum": ["refund_last_charge", "change_plan", "cancel_subscription"]},
             "target_tier": {"type": "string", "enum": ["free", "pro", "enterprise"],
                             "description": "only for change_plan"},
             "confirm": {"type": "boolean"}},
          "required": ["action"]},
         execute_action, "Executing account action"),
    Tool("escalate_to_human",
         "Hand the conversation to a human agent with a short summary. Use when the customer asks for a human, when "
         "policies do not cover the question, or when an action is not possible through support.",
         {"type": "object", "properties": {"reason": {"type": "string"}, "summary": {"type": "string"}},
          "required": ["reason", "summary"]},
         escalate_to_human, "Escalating to a human agent"),
]}


def tool_schemas() -> list[dict]:
    return [t.schema() for t in TOOLS.values()]


async def run_tool(name: str, args: dict, s: SessionState, t: TurnState) -> tuple[str, dict, int]:
    """Execute one tool with timeout + one retry. Returns (status, result, attempts).
    status is ok | refused | failed. Failures never raise: the model gets a structured error to reason about."""
    tool = TOOLS.get(name)
    if tool is None:
        return "refused", {"status": "refused", "reason": f"Unknown tool {name}"}, 0
    if "_invalid_json" in args:
        return "refused", {"status": "refused", "reason": "Arguments were not valid JSON. Try again."}, 0
    timeout = get_settings().tool_timeout_s
    last_error = ""
    for attempt in range(2):
        try:
            chaos.maybe_fail_tool(name, attempt)
            result = await asyncio.wait_for(tool.handler(args, s, t), timeout=timeout)
            return "ok", result, attempt + 1
        except Refused as e:
            return "refused", {"status": "refused", "reason": str(e)}, attempt + 1
        except (chaos.ToolFailure, asyncio.TimeoutError) as e:
            last_error = str(e) or f"{name} timed out after {timeout}s"
            if attempt == 0:
                await asyncio.sleep(0.3)
    t.tool_failures += 1
    return "failed", {"status": "error", "error": last_error,
                      "instruction": "This system is temporarily unavailable. Tell the customer plainly, do not invent "
                                     "the result, and offer to escalate or try again later."}, 2
