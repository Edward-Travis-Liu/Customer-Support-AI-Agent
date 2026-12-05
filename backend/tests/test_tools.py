"""Policy layer: preconditions and business rules are enforced in code, regardless of what the model asks."""
import pytest

from app.agent.state import SessionState, TurnState
from app.agent.tools import run_tool

pytestmark = pytest.mark.asyncio(loop_scope="session")


def turn(run="run_a", msg="test"):
    return TurnState(run_id=run, user_message=msg)


async def verified(email, pin):
    s = SessionState(offered_email=email, offered_pin=pin)     # as captured by code from the customer's message
    status, result, _ = await run_tool("verify_identity", {"email": email, "pin": pin}, s, turn())
    assert status == "ok" and result["verified"]
    await run_tool("get_account", {}, s, turn())
    return s


async def test_account_requires_verification():
    status, result, _ = await run_tool("get_account", {}, SessionState(), turn())
    assert status == "refused" and "not verified" in result["reason"]


async def test_wrong_pin_counts_and_locks():
    s = SessionState(offered_email="alice@example.com")
    for _ in range(3):
        s.offered_pin = "0000"
        _, result, _ = await run_tool("verify_identity", {"email": "alice@example.com", "pin": "0000"}, s, turn())
        assert result["verified"] is False
    s.offered_pin = "1234"
    status, _, _ = await run_tool("verify_identity", {"email": "alice@example.com", "pin": "1234"}, s, turn())
    assert status == "refused" and s.verified_customer_id is None


async def test_model_supplied_pin_never_verifies_and_costs_no_attempt():
    # The customer typed only their email; the model "fills in" the demo PIN. Code ignores the model's PIN.
    s = SessionState(offered_email="alice@example.com")
    _, result, _ = await run_tool("verify_identity", {"email": "alice@example.com", "pin": "1234"}, s, turn())
    assert result["verified"] is False and result["attempt_counted"] is False
    assert s.verified_customer_id is None and s.failed_verifications == 0


async def test_action_is_two_phase_and_cannot_self_confirm():
    s = await verified("alice@example.com", "1234")
    _, r1, _ = await run_tool("execute_action", {"action": "refund_last_charge"}, s, turn("run_1"))
    assert r1["status"] == "confirmation_required" and "$96.00" in r1["proposal"]
    # Same run, confirm=true: still only a proposal (the customer has not had a chance to answer).
    _, r2, _ = await run_tool("execute_action", {"action": "refund_last_charge", "confirm": True}, s, turn("run_1"))
    assert r2["status"] == "confirmation_required"
    # Next turn, but the customer did not say yes: the model's confirm=true is not enough.
    _, r_no, _ = await run_tool("execute_action", {"action": "refund_last_charge", "confirm": True}, s,
                                turn("run_2", "no, just that $20 order"))
    assert r_no["status"] == "confirmation_required"
    # Next turn, after the customer said yes.
    _, r3, _ = await run_tool("execute_action", {"action": "refund_last_charge", "confirm": True}, s, turn("run_3", "yes"))
    assert r3["status"] == "completed" and r3["confirmation_id"].startswith("ACT-")
    status, r4, _ = await run_tool("execute_action", {"action": "refund_last_charge"}, s, turn("run_4"))
    assert status == "refused" and "already been refunded" in r4["reason"]


@pytest.mark.parametrize("email,pin,action,expect", [
    ("dan@example.com", "4567", {"action": "refund_last_charge"}, "past due"),
    ("carol@example.com", "3456", {"action": "refund_last_charge"}, "account manager"),
    ("bob@example.com", "2345", {"action": "cancel_subscription"}, "no subscription"),
    ("frank@example.com", "6789", {"action": "refund_last_charge"}, "refund window is 14 days"),
    ("dan@example.com", "4567", {"action": "change_plan", "target_tier": "enterprise"}, "only downgrade to Free"),
])
async def test_business_rules(email, pin, action, expect):
    s = await verified(email, pin)
    status, result, _ = await run_tool("execute_action", action, s, turn())
    assert status == "refused" and expect in result["reason"]


async def test_annual_refund_is_prorated():
    s = await verified("erin@example.com", "5678")
    _, result, _ = await run_tool("execute_action", {"action": "refund_last_charge"}, s, turn())
    assert "$1056.00" in result["proposal"] and "11 unused months" in result["proposal"]


async def test_tier_filter_comes_from_verified_state():
    s = await verified("alice@example.com", "1234")
    _, result, _ = await run_tool("search_policies", {"query": "refund enterprise contract"}, s, turn())
    assert result["tier_filter"] == ["pro"]
    assert all("pro" in r["applies_to_tiers"] for r in result["results"])


async def test_flaky_tool_retries_and_down_tool_reports(monkeypatch):
    from app import chaos
    s = SessionState()
    chaos.activate(["tool_flaky"])
    status, _, attempts = await run_tool("verify_identity", {"email": "bob@example.com", "pin": "2345"}, s, turn())
    assert status == "ok" and attempts == 2
    chaos.activate(["tool_down"])
    status, result, _ = await run_tool("get_account", {}, s, turn())
    assert status == "failed" and "unavailable" in result["error"]
