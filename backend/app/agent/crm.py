"""Mock CRM / billing backend that the tools talk to. In-memory, seeded from data/customers.json.
Each chat session gets its own copy of the demo accounts (selected through a ContextVar, like chaos modes), so
reviewers sharing the public demo can't see each other's refunds or cancellations. Copies live in process
memory only; the oldest are dropped past MAX_SESSIONS and all reset when the backend restarts."""
from __future__ import annotations

import contextvars
import copy
import json
import random
import string
from datetime import date, timedelta

from app.config import BASE_DIR

_SEED = json.loads((BASE_DIR / "data" / "customers.json").read_text())
MAX_SESSIONS = 500
DEMO_NAMES = [c["name"] for c in _SEED]       # used by the reply privacy guard
PRO_SEAT_MONTHLY = 12.0                      # plans-overview: Pro is billed per seat (Alice: 8 seats = $96/month)
_dbs: dict[str, dict[str, dict]] = {}        # session id -> customer id -> customer
_session: contextvars.ContextVar[str] = contextvars.ContextVar("crm_session", default="")


def use_session(session_id: str):
    """Called at the start of each agent run: tools in this request see this session's accounts."""
    _session.set(session_id)


def reset(session_id: str | None = None):
    """Reset one session's accounts, or all of them (tests)."""
    if session_id is None:
        _dbs.clear()
    else:
        _dbs.pop(session_id, None)


def _db() -> dict[str, dict]:
    key = _session.get()
    if key not in _dbs:
        if len(_dbs) >= MAX_SESSIONS:
            _dbs.pop(next(iter(_dbs)))       # drop the oldest session's copy
        _dbs[key] = {c["customer_id"]: c for c in copy.deepcopy(_SEED)}
    return _dbs[key]


def find_by_email(email: str) -> dict | None:
    email = (email or "").strip().lower()
    return next((c for c in _db().values() if c["email"] == email), None)


def get(customer_id: str) -> dict:
    return _db()[customer_id]


def new_id(prefix: str) -> str:
    return f"{prefix}-{''.join(random.choices(string.digits, k=6))}"


def public_account(c: dict) -> dict:
    """What get_account returns: never the PIN, dates made concrete."""
    today = date.today()
    out = {
        "customer_id": c["customer_id"], "name": c["name"], "tier": c["tier"], "billing": c["billing"],
        "contract_status": c["contract_status"], "seats": c["seats"],
        "renewal_date": str(today + timedelta(days=c["renews_in_days"])) if c.get("renews_in_days") is not None else None,
    }
    if c.get("last_charge"):
        lc = c["last_charge"]
        out["last_charge"] = {"amount": lc["amount"], "currency": lc["currency"],
                              "date": str(today - timedelta(days=lc["days_ago"])), "days_ago": lc["days_ago"],
                              "refunded": lc.get("refunded", False)}
    for key in ("balance_due", "account_manager", "scheduled_change"):
        if c.get(key):
            out[key] = c[key]
    note = status_note(c)
    if note:
        out["status_note"] = note
    return out


def billing_history(c: dict) -> list[dict]:
    """Mock invoices: the last charge plus earlier charges on the same cycle (up to 12 months back)."""
    lc = c.get("last_charge")
    if not lc:
        return []
    today = date.today()
    step = 30 if c.get("billing") == "monthly" else 365
    out = []
    # A customer who just upgraded from Free has exactly one Pro charge, not a year of back-filled invoices.
    until = lc["days_ago"] + 1 if lc.get("first") else 366
    for i, days in enumerate(range(lc["days_ago"], until, step)):
        out.append({"charge_id": f"ch_{c['customer_id'][4:]}_{i + 1}", "date": str(today - timedelta(days=days)),
                    "amount": lc["amount"], "currency": lc["currency"],
                    "description": f"{c['tier'].title()} {c.get('billing') or ''} subscription".replace("  ", " "),
                    "refunded": bool(lc.get("refunded")) if i == 0 else False, "most_recent": i == 0})
    return out


def status_note(c: dict) -> str | None:
    """Plain-language explanation of a non-active status. Shown to the customer by code, not left to the model."""
    status = c["contract_status"]
    if status == "expired":
        return ("Your Pro subscription has expired, so your workspace is running with Free plan limits. "
                "You can reactivate Pro at any time.")
    if status == "past_due":
        due = f" (${c['balance_due']:.2f} due)" if c.get("balance_due") else ""
        return (f"Your account is past due{due}. Please update your card under Settings > Billing to settle the "
                "balance; until then refunds and plan changes are paused.")
    if status == "cancelled":
        return "Your subscription is cancelled and will not renew."
    return None
