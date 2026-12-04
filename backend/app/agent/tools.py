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
from datetime import date, timedelta
from dataclasses import dataclass
from typing import Awaitable, Callable

from app import chaos
from app.agent import crm, guardrails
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
    if s.verified_customer_id and (args.get("email") or "").strip().lower() == s.verified_email:
        return {"verified": True, "customer_id": s.verified_customer_id, "name": s.customer_name, "cached": True}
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
    s.verified_email = customer["email"]
    s.account_loaded, s.pending_action = False, None
    return {"verified": True, "customer_id": customer["customer_id"], "name": customer["name"]}


async def get_account(args: dict, s: SessionState, t: TurnState) -> dict:
    if not s.verified_customer_id:
        raise Refused("Identity is not verified. Ask the customer for their account email and 4-digit support PIN.")
    await _simulated_latency()
    account = crm.public_account(crm.get(s.verified_customer_id))
    s.tier, s.contract_status, s.account_loaded = account["tier"], account["contract_status"], True
    if account.get("status_note"):
        t.status_note = account["status_note"]
    return account


async def get_billing_history(args: dict, s: SessionState, t: TurnState) -> dict:
    if not s.verified_customer_id:
        raise Refused("Identity is not verified. Ask for the account email and 4-digit support PIN first.")
    await _simulated_latency()
    charges = crm.billing_history(crm.get(s.verified_customer_id))
    return {"charges": charges, "count": len(charges),
            "note": "These are ALL charges on the account for the last 12 months. If the customer mentions a charge "
                    "that is not in this list, say you cannot find it and ask for the invoice number or date; never "
                    "discuss or act on a charge that is not listed."}


async def search_policies(args: dict, s: SessionState, t: TurnState) -> dict:
    query = (args.get("query") or t.user_message).strip()
    tiers = [s.tier] if s.account_loaded and s.tier else None     # tier filter comes from verified state only
    result = await retriever.search(query, tiers=tiers)
    t.searched = True
    t.best_similarity = max(t.best_similarity, result.top_similarity)
    t.any_confident_retrieval |= result.confident
    if not result.confident:
        return {"results": [], "confidence": "low", "top_similarity": round(result.top_similarity, 3),
                "note": "No policy passage is relevant enough to answer from. Do not guess or answer from memory."}
    for hit in result.hits:
        t.evidence[hit.cite_id] = hit.for_prompt()
    return {"tier_filter": tiers or "none (customer not verified)", "confidence": "ok",
            "top_similarity": round(result.top_similarity, 3),
            "results": [h.for_prompt() for h in result.hits]}


def action_policy_query(action: str | None, customer: dict, target: str | None) -> str:
    tier, billing = customer["tier"], customer.get("billing") or ""
    if action == "refund_last_charge":
        return f"refund for {tier} {billing} subscription charge"
    if action == "change_plan":
        order = ["free", "pro", "enterprise"]
        direction = "downgrading" if target in order and order.index(target) < order.index(tier) else "upgrading"
        return f"{direction} from {tier} to {target} plan change"
    if action == "cancel_subscription":
        return f"cancelling a {tier} subscription"
    if action == "reactivate_subscription":
        return f"reactivating an expired {tier} subscription"
    return f"{action} {tier}"


async def _policy_for_action(action, customer, target, s: SessionState, t: TurnState) -> list[dict]:
    result = await retriever.search(action_policy_query(action, customer, target), tiers=[customer["tier"]], k=2)
    t.searched = True
    t.best_similarity = max(t.best_similarity, result.top_similarity)
    t.any_confident_retrieval |= result.confident
    if not result.confident:
        return []
    for hit in result.hits:
        t.evidence[hit.cite_id] = hit.for_prompt()
    return [h.for_prompt() for h in result.hits]


def _months_used(days: int) -> int:
    return max(1, math.ceil(days / 30))


def _period_end(c: dict, raw: bool = False) -> str:
    days = c.get("renews_in_days")
    if days is None:
        return "" if not raw else None
    when = str(date.today() + timedelta(days=days))
    return when if raw else f" on {when}"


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
        return (f"Downgrade to Free at the end of the current billing period{_period_end(c)} (no partial refund)",
                {"scheduled_change": "downgrade to free at period end", "effective_date": _period_end(c, raw=True)})
    if action == "reactivate_subscription":
        if status == "past_due":
            raise Refused("Past-due accounts cannot be reactivated until the balance is paid: update the card under "
                          "Settings > Billing.")
        if status not in ("expired", "cancelled"):
            raise Refused(f"The subscription is {status}; there is nothing to reactivate.")
        price = (lc or {}).get("amount")
        cost = f" (${price:.2f}/{'month' if c['billing'] == 'monthly' else 'year'}, first charge today)" if price else ""
        return f"Reactivate {tier.title()} immediately{cost}", {"reactivate": True}
    if action == "cancel_subscription":
        if tier == "free":
            raise Refused("Free plans have no subscription to cancel.")
        if tier == "enterprise":
            raise Refused("Enterprise contracts cannot be cancelled by support; route to the account manager.")
        if status in ("expired", "cancelled"):
            raise Refused("The subscription is already expired or cancelled.")
        return (f"Cancel Pro at the end of the current billing period{_period_end(c)} (no automatic refund)",
                {"scheduled_change": "cancel at period end", "effective_date": _period_end(c, raw=True)})
    raise Refused(f"Unknown action {action}.")


async def execute_action(args: dict, s: SessionState, t: TurnState) -> dict:
    if not s.verified_customer_id:
        raise Refused("Identity is not verified. Verify the customer before taking any action.")
    if not s.account_loaded:
        raise Refused("Call get_account first so the action is checked against the current plan and contract.")
    action, target = args.get("action"), args.get("target_tier")
    customer = crm.get(s.verified_customer_id)
    # Policy-governed actions always consult the governing policy, enforced here rather than trusted to the
    # model. The query is built from the structured action + verified tier, not from the customer's raw
    # wording, so typos ("plantofree") can't sink retrieval. Passages become citable evidence for the reply.
    policy = await _policy_for_action(action, customer, target, s, t)
    try:
        summary, effect = _check_eligibility(action, customer, target)
    except Refused as e:
        t.refusals.append(str(e))
        raise Refused(f"{e} Relevant policy ids: {[p['id'] for p in policy] or 'none'}.")
    proposal = {"action": action, "target_tier": target, "summary": summary}

    pending = s.pending_action
    same = pending and pending["action"] == action and pending.get("target_tier") == target
    # confirm=true counts only if the proposal came from an earlier turn AND the customer actually said yes in
    # this message: the model cannot turn "no, just that other charge" into a confirmation.
    said_yes = t.confirmed_by_code or guardrails.contains_affirmation(t.user_message)
    if not args.get("confirm") or not same or pending["proposed_in_run"] == t.run_id or not said_yes:
        s.pending_action = {**proposal, "proposed_in_run": t.run_id}
        t.proposals.append({"summary": summary, "cite": policy[0]["id"] if policy else None})
        return {"status": "confirmation_required", "proposal": summary, "governing_policy": policy,
                "instruction": "Describe this to the customer and ask for an explicit yes. Call again with confirm=true only after they agree."}

    await _simulated_latency()
    if "refund_amount" in effect:
        customer["last_charge"]["refunded"] = True
    if "new_tier" in effect:
        customer["tier"] = effect["new_tier"]
        s.tier = effect["new_tier"]
    if effect.get("reactivate"):
        customer["contract_status"] = "active"
        customer["renews_in_days"] = 30 if customer.get("billing") == "monthly" else 365
        customer["last_charge"] = {**(customer.get("last_charge") or {"currency": "USD", "amount": 0.0}), "days_ago": 0,
                                   "refunded": False}
        s.contract_status = "active"
    if "scheduled_change" in effect:
        customer["scheduled_change"] = effect["scheduled_change"]
    confirmation = crm.new_id("ACT")
    s.pending_action = None
    s.completed_actions.append({"action": action, "summary": summary, "confirmation": confirmation})
    t.completed_actions.append({"summary": summary, "confirmation_id": confirmation})
    result = {"status": "completed", "confirmation_id": confirmation, "summary": summary, "governing_policy": policy}
    for key in ("refund_amount", "effective_date", "new_tier"):
        if effect.get(key) is not None:
            result[key] = effect[key]
    return result


async def escalate_to_human(args: dict, s: SessionState, t: TurnState) -> dict:
    """Opening a ticket on the customer's behalf needs their consent, like any other action. It is created
    immediately only when (a) the system escalates (low confidence after clarifying, high risk, outage),
    (b) the customer asked for a human in this message, or (c) they said yes to an earlier offer."""
    reason = (args.get("reason") or "").strip() or "Customer needs a specialist"
    pending = s.pending_action or {}
    accepted_offer = pending.get("action") == "escalate" and pending.get("proposed_in_run") != t.run_id and (
        t.confirmed_by_code or guardrails.contains_affirmation(t.user_message))
    if not (args.get("_system") or guardrails.asks_for_human(t.user_message) or accepted_offer):
        summary = f"Open a ticket for a human specialist about: {reason[:120]}"
        s.pending_action = {"action": "escalate", "target_tier": None, "summary": summary, "reason": reason,
                            "proposed_in_run": t.run_id}
        t.proposals.append({"summary": summary})
        return {"status": "confirmation_required", "proposal": summary,
                "instruction": "Offer this to the customer and ask if they want it. Do not say a ticket exists."}
    await _simulated_latency()
    ticket = crm.new_id("ESC")
    s.tickets.append(ticket)
    if pending.get("action") == "escalate":
        s.pending_action = None
    t.escalated = True
    return {"status": "created", "ticket_id": ticket,
            "queue": "billing" if any(w in reason.lower() for w in ("bill", "charge", "refund")) else "support",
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
    Tool("get_billing_history",
         "List the verified customer's charges (date, amount, id) for the last 12 months. Call it before discussing "
         "any specific charge, order or invoice the customer mentions.",
         {"type": "object", "properties": {}},
         get_billing_history, "Checking billing history"),
    Tool("search_policies",
         "Search support policies and product guides. Results are filtered to the customer's tier once their "
         "account is loaded. Use for ANY question about rules, limits, refunds, billing, plans, security or features.",
         {"type": "object", "properties": {"query": {"type": "string", "description": "a focused search query"}},
          "required": ["query"]},
         search_policies, "Searching tier-specific policies"),
    Tool("execute_action",
         "Propose or execute an account action. First call (without confirm) returns a proposal to show the customer; "
         "call again with confirm=true only after the customer explicitly agrees in a later message.",
         {"type": "object", "properties": {
             "action": {"type": "string", "enum": ["refund_last_charge", "change_plan", "cancel_subscription",
                                                   "reactivate_subscription"]},
             "target_tier": {"type": "string", "enum": ["free", "pro", "enterprise"],
                             "description": "only for change_plan"},
             "confirm": {"type": "boolean"}},
          "required": ["action"]},
         execute_action, "Executing account action"),
    Tool("escalate_to_human",
         "Offer or open a ticket for a human agent with a short summary. If the customer did not ask for a human, "
         "this returns a proposal to offer them; the ticket is created only after they agree.",
         {"type": "object", "properties": {"reason": {"type": "string"}, "summary": {"type": "string"}},
          "required": ["reason", "summary"]},
         escalate_to_human, "Escalating to a human agent"),
]}


def tool_schemas(s: SessionState | None = None, message: str = "") -> list[dict]:
    """Tools offered to the model this step. Identity and account are cached in session state, so once they
    are known the model is not offered verify_identity / get_account again (saves an LLM step per turn),
    unless the customer gives a different email (switching accounts)."""
    hide: set[str] = set()
    if s and s.verified_customer_id:
        emails = {e.lower() for e in guardrails.EMAIL_ANY_RE.findall(message or "")}
        if not emails or emails == {s.verified_email}:
            hide.add("verify_identity")
        if s.account_loaded:
            hide.add("get_account")
    return [t.schema() for t in TOOLS.values() if t.name not in hide]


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
