"""Mock CRM / billing backend that the tools talk to. In-memory, seeded from data/customers.json.
Mutations (plan changes, refunds) live for the lifetime of the process, which is enough for a demo."""
from __future__ import annotations

import copy
import json
import random
import string
from datetime import date, timedelta

from app.config import BASE_DIR

_SEED = json.loads((BASE_DIR / "data" / "customers.json").read_text())
_db: dict[str, dict] = {}


def reset():
    _db.clear()
    for c in copy.deepcopy(_SEED):
        _db[c["customer_id"]] = c


reset()


def find_by_email(email: str) -> dict | None:
    email = (email or "").strip().lower()
    return next((c for c in _db.values() if c["email"] == email), None)


def get(customer_id: str) -> dict:
    return _db[customer_id]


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
    for i, days in enumerate(range(lc["days_ago"], 366, step)):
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
