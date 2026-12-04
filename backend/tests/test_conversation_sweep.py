"""Multi-turn sweep: every action type x {confirm, decline, change of mind, unrelated follow-up}, plus the
model misbehaviours seen in manual testing. Invariant: no path ends in a wrong escalation, and an action
only executes after an explicit yes to *that* proposal on the very next turn."""
import uuid

import pytest

from app.agent import crm
from tests.conftest import FakeLLM, completion
from tests.test_agent_loop import run

pytestmark = pytest.mark.asyncio(loop_scope="session")

ACTIONS = {
    "refund": ({"action": "refund_last_charge"}, "Full refund of $96.00", lambda c: c["last_charge"].get("refunded")),
    "downgrade": ({"action": "change_plan", "target_tier": "free"}, "Downgrade to Free",
                  lambda c: c.get("scheduled_change") == "downgrade to free at period end"),
    "enterprise": ({"action": "change_plan", "target_tier": "enterprise"}, "sales handoff", lambda c: c["tier"] == "pro"),
    "cancel": ({"action": "cancel_subscription"}, "Cancel Pro",
               lambda c: c.get("scheduled_change") == "cancel at period end"),
}


class Convo:
    def __init__(self):
        self.sid = f"sweep_{uuid.uuid4().hex[:10]}"
        self.outcomes: list[str] = []

    async def say(self, message, plan=(), **kw):
        fake = FakeLLM(plan=list(plan), **kw)
        answer, steps, events, _ = await run(fake, message, session_id=self.sid)
        self.outcomes.append(answer["outcome"])
        self.last_fake = fake
        return answer, steps

    async def login(self, email="alice@example.com", pin="1234"):
        await self.say(f"{email} {pin}", [
            completion(tool_calls=[("verify_identity", {"email": email, "pin": pin})]),
            completion(tool_calls=[("get_account", {})]),
            completion("Thanks, you're verified. How can I help?")])

    async def propose(self, args, text="I can do that for you. Shall I go ahead?"):
        return await self.say("please do this for me", [completion(tool_calls=[("execute_action", args)]), completion(text)])

    def planning_calls(self):
        return [c for c in self.last_fake.calls if "routing classifier" not in c[1]["messages"][0]["content"]
                and "grounding" not in c[1]["messages"][0]["content"]]


@pytest.mark.parametrize("name", ACTIONS)
async def test_confirm_executes_deterministically(name):
    args, summary, applied = ACTIONS[name]
    c = Convo()
    await c.login()
    _, steps = await c.propose(args)
    assert any(s.get("tool") == "execute_action" and "proposed" in s["detail"] for s in steps)
    answer, _ = await c.say("yes")
    assert answer["text"].startswith("Done:") and "ACT-" in answer["text"] and summary in answer["text"]
    assert c.planning_calls() == [] and answer["session"]["pending_action"] is None
    assert applied(crm.get("cus_alice"))
    assert "escalated" not in c.outcomes


@pytest.mark.parametrize("name", ACTIONS)
@pytest.mark.parametrize("reply", ["no", "no just forget it", "cancel that", "never mind", "nope, not now thanks"])
async def test_decline_clears_pending_without_search_or_escalation(name, reply):
    args, _, applied = ACTIONS[name]
    c = Convo()
    await c.login()
    await c.propose(args)
    answer, steps = await c.say(reply)
    assert answer["text"].startswith("No problem, I won't make that change")
    assert answer["session"]["pending_action"] is None
    assert c.last_fake.calls == []                                   # no classifier, no planning, no verifier
    assert not any(s.get("tool") for s in steps)
    if name != "enterprise":
        assert not applied(crm.get("cus_alice"))
    assert "escalated" not in c.outcomes


async def test_change_of_mind_executes_only_the_new_proposal():
    c = Convo()
    await c.login()
    await c.propose(ACTIONS["downgrade"][0])
    await c.say("actually, cancel my subscription instead", [
        completion(tool_calls=[("execute_action", {"action": "cancel_subscription"})]),
        completion("I can cancel your Pro subscription at the end of the period. Shall I go ahead?")])
    answer, _ = await c.say("yes please")
    assert "Cancel Pro" in answer["text"] and "Downgrade" not in answer["text"]
    assert crm.get("cus_alice").get("scheduled_change") == "cancel at period end"
    assert "escalated" not in c.outcomes


async def test_unrelated_follow_up_expires_the_proposal():
    c = Convo()
    await c.login()
    await c.propose(ACTIONS["refund"][0])

    def cite(body):
        import json
        res = json.loads([m for m in body["messages"] if m["role"] == "tool"][-1]["content"])["results"]
        return completion(f"Go to Settings > Integrations > Slack [{res[0]['id']}].")

    answer, _ = await c.say("how do I connect slack?", [
        completion(tool_calls=[("search_policies", {"query": "connect slack"})]), cite])
    assert answer["session"]["pending_action"] is None              # expired: not answered on the next turn
    # A later bare "yes" cannot execute the stale refund; it goes to the model, which re-proposes.
    answer, _ = await c.say("yes", [completion(tool_calls=[("execute_action", {"action": "refund_last_charge"})]),
                                    completion("Just to confirm, shall I refund your last charge of $96?")])
    assert not crm.get("cus_alice")["last_charge"].get("refunded")
    assert answer["session"]["pending_action"]["action"] == "refund_last_charge"
    assert "escalated" not in c.outcomes


async def test_confirmation_question_without_registered_action_is_corrected():
    """The bug from manual testing: the model wrote "reply yes" but never called execute_action."""
    c = Convo()
    await c.login()
    answer, steps = await c.say("upgrade to enterprise, active today", [
        completion("We'll create a sales handoff for Enterprise. Please reply **yes** to initiate it."),
        completion(tool_calls=[("execute_action", ACTIONS["enterprise"][0])]),
        completion("I can create a sales handoff for Enterprise. Shall I go ahead?")],
        classify={"in_scope": True, "requires_policy": False, "intent": "plan_change", "injection": False})
    assert any("without a registered action" in s["detail"] for s in steps)
    assert answer["session"]["pending_action"]["target_tier"] == "enterprise"
    answer, _ = await c.say("yes")
    assert answer["text"].startswith("Done:") and "sales handoff" in answer["text"]
    assert "escalated" not in c.outcomes


@pytest.mark.parametrize("email,pin,args,reason", [
    ("dan@example.com", "4567", {"action": "refund_last_charge"}, "past due"),
    ("carol@example.com", "3456", {"action": "cancel_subscription"}, "account manager"),
    ("frank@example.com", "6789", {"action": "refund_last_charge"}, "14 days"),
    ("bob@example.com", "2345", {"action": "cancel_subscription"}, "no subscription"),
])
@pytest.mark.parametrize("verifier_ok", [True, False])
async def test_refusals_are_explained_not_escalated(email, pin, args, reason, verifier_ok):
    c = Convo()
    await c.login(email, pin)
    answer, _ = await c.say("please do this for me", [
        completion(tool_calls=[("execute_action", args)]),
        completion("Sorry, I can't do that for your account right now.")],
        verify={"supported": verifier_ok, "unsupported_claims": [] if verifier_ok else ["x"]})
    assert answer["outcome"] == "answered" and "ESC-" not in answer["text"]
    if not verifier_ok:
        assert answer["text"].startswith("I'm not able to do that") and reason in answer["text"]


async def test_billing_question_without_inline_citation_is_answered():
    c = Convo()
    await c.login()
    answer, _ = await c.say("how do I update my credit card?", [
        completion(tool_calls=[("search_policies", {"query": "update card billing"})]),
        completion("You can update your card under Settings > Billing.")])
    assert answer["outcome"] == "answered"


async def test_yes_without_any_pending_action_goes_through_normal_loop():
    c = Convo()
    await c.login()
    answer, _ = await c.say("yes", [completion("Happy to help! What would you like to do?")])
    assert answer["outcome"] == "answered" and len(c.planning_calls()) == 1


# ---------------------------------------------------------------- account status (expired / past due / free)

USERS = {
    "frank": ("frank@example.com", "6789", "expired"),
    "dan": ("dan@example.com", "4567", "past due"),
    "bob": ("bob@example.com", "2345", None),
    "alice": ("alice@example.com", "1234", None),
}
UNCLEAR_RISKY = {"in_scope": True, "requires_policy": False, "intent": "account_issue", "clear": False,
                 "high_risk": True, "injection": False}


@pytest.mark.parametrize("user", USERS)
async def test_verification_reply_always_mentions_non_active_status(user):
    email, pin, status = USERS[user]
    c = Convo()
    answer, _ = await c.say(f"{email} {pin}", [
        completion(tool_calls=[("verify_identity", {"email": email, "pin": pin})]),
        completion(tool_calls=[("get_account", {})]),
        completion("Hi! I've verified your account. How can I help you today?")])   # model forgets the status
    if status:
        assert status in answer["text"].lower().replace("-", " ")
    else:
        assert "Please note" not in answer["text"]


@pytest.mark.parametrize("user", USERS)
@pytest.mark.parametrize("question", ["just get an email, any problem with my account",
                                      "i get notice some thing wrong with my account, you tell me what should i do"])
async def test_account_status_question_is_answered_not_clarified_or_escalated(user, question):
    email, pin, status = USERS[user]
    c = Convo()
    await c.login(email, pin)

    def answer_from_account(body):
        import json
        tool_msgs = [json.loads(m["content"]) for m in body["messages"] if m["role"] == "tool"]
        account = next(t for t in tool_msgs if "contract_status" in t)
        return completion(f"Your account is {account['contract_status']}.")

    # A pessimistic classifier (unclear + high risk) must not stop a verified customer's account question.
    answer, steps = await c.say(question, [completion(tool_calls=[("get_account", {})]), answer_from_account],
                                classify=UNCLEAR_RISKY)
    assert answer["outcome"] == "answered", steps
    if status:
        assert status in answer["text"].lower().replace("-", " ").replace("_", " ")
    assert "escalated" not in c.outcomes and "clarify" not in c.outcomes


async def test_expired_account_can_be_reactivated():
    c = Convo()
    await c.login("frank@example.com", "6789")
    answer, _ = await c.say("how do i fix it?", [
        completion(tool_calls=[("execute_action", {"action": "reactivate_subscription"})]),
        completion("I can reactivate your Pro plan today. Shall I go ahead?")])
    assert answer["session"]["pending_action"]["action"] == "reactivate_subscription"
    answer, _ = await c.say("yes")
    assert answer["text"].startswith("Done: Reactivate Pro")
    assert crm.get("cus_frank")["contract_status"] == "active"
    assert answer["session"]["contract_status"] == "active"


async def test_past_due_reactivation_is_refused_with_next_step():
    c = Convo()
    await c.login("dan@example.com", "4567")
    answer, _ = await c.say("reactivate me", [
        completion(tool_calls=[("execute_action", {"action": "reactivate_subscription"})]),
        completion("Sorry, I can't.")], verify={"supported": False, "unsupported_claims": ["x"]})
    assert answer["outcome"] == "answered" and "Settings > Billing" in answer["text"]


@pytest.mark.parametrize("msg,escalates", [
    ("someone logged into my account and it wasn't me", True),
    ("there's a charge I didn't authorize, unauthorized payment", True),
    ("I'm going to contact my lawyer", True),
    ("something is wrong with my account", False),
])
async def test_high_risk_requires_an_explicit_signal(msg, escalates):
    c = Convo()
    await c.login()
    plan = [] if escalates else [completion(tool_calls=[("get_account", {})]), completion("Your account is active.")]
    answer, _ = await c.say(msg, plan, classify={**UNCLEAR_RISKY, "clear": True})
    assert (answer["outcome"] == "escalated") is escalates


async def test_account_status_question_with_policy_hungry_classifier_is_not_clarified(monkeypatch):
    from app.config import get_settings
    monkeypatch.setattr(get_settings(), "retrieval_min_similarity", 0.99)   # any forced search would score low
    c = Convo()
    await c.login()
    answer, steps = await c.say("is anything wrong with my account?",
                                [completion(tool_calls=[("get_account", {})]), completion("Your account is active.")],
                                classify={"in_scope": True, "requires_policy": True, "intent": "account", "clear": True,
                                          "injection": False})
    assert answer["outcome"] == "answered"
    assert not any("forcing policy search" in s["detail"] for s in steps)


# ---------------------------------------------------------------- refund flow from manual testing (fix8)

async def test_verified_session_is_not_re_verified_and_tools_are_trimmed():
    c = Convo()
    await c.login()
    await c.say("what plan am I on?", [completion("You're on Pro monthly.")],
                classify={"in_scope": True, "requires_policy": False, "intent": "account", "injection": False})
    plan_call = c.planning_calls()[0][1]
    offered = {t["function"]["name"] for t in plan_call["tools"]}
    assert "verify_identity" not in offered and "get_account" not in offered
    assert "Current account record" in plan_call["messages"][0]["content"]


async def test_login_loads_account_in_code():
    c = Convo()
    answer, steps = await c.say("alice@example.com 1234", [
        completion(tool_calls=[("verify_identity", {"email": "alice@example.com", "pin": "1234"})]),
        completion("Thanks Alice, you're verified.")])
    assert answer["session"]["tier"] == "pro"
    assert [s["tool"] for s in steps if s.get("tool") and s["status"] == "done"] == ["verify_identity", "get_account"]


async def test_decline_plus_new_charge_request_drops_proposal_and_checks_billing_history():
    c = Convo()
    await c.login()
    await c.propose({"action": "refund_last_charge"})
    # The model even tries to confirm the old refund: code refuses because the customer did not say yes.
    answer, steps = await c.say("no just that $20 order on Nov 2nd", [
        completion(tool_calls=[("execute_action", {"action": "refund_last_charge", "confirm": True})]),
        completion("I can't find a $20 charge on Nov 2 in your billing history. Could you share the invoice number?")],
        classify={"in_scope": True, "requires_policy": False, "intent": "refund_request", "injection": False})
    assert any(s["key"] == "dismiss" for s in steps)
    assert any(s.get("tool") == "get_billing_history" and s["status"] == "done" for s in steps)
    assert not crm.get("cus_alice")["last_charge"].get("refunded")
    assert answer["outcome"] == "answered" and "escalated" not in c.outcomes
    history = next(m for m in c.planning_calls()[0][1]["messages"] if m["role"] == "tool" and "charges" in m["content"])
    assert "20.0" not in history["content"]          # the claimed charge simply isn't in the data


async def test_escalation_offer_needs_a_yes():
    c = Convo()
    await c.login()
    answer, _ = await c.say("can you refund the older one too?", [
        completion(tool_calls=[("escalate_to_human", {"reason": "older charge refund", "summary": "x"})]),
        completion("I can open a ticket for a billing specialist. Would you like that?")],
        classify={"in_scope": True, "requires_policy": False, "intent": "refund_request", "injection": False})
    assert answer["outcome"] == "answered" and "ESC-" not in answer["text"]
    assert answer["session"]["tickets"] == [] and answer["session"]["pending_action"]["action"] == "escalate"
    answer, _ = await c.say("yes please")
    assert answer["outcome"] == "escalated" and answer["text"].startswith("Done: I've opened ticket ESC-")


async def test_explicit_request_for_a_human_opens_ticket_immediately():
    c = Convo()
    await c.login()
    answer, _ = await c.say("I want to talk to a human", [
        completion(tool_calls=[("escalate_to_human", {"reason": "customer request", "summary": "x"})]),
        completion("I've opened a ticket for you.")],
        classify={"in_scope": True, "requires_policy": False, "intent": "human", "injection": False})
    assert len(answer["session"]["tickets"]) == 1


async def test_yes_to_our_own_human_offer_after_refusal_opens_ticket():
    c = Convo()
    await c.login("dan@example.com", "4567")
    await c.say("refund please", [completion(tool_calls=[("execute_action", {"action": "refund_last_charge"})]),
                                  completion("Sorry, I can't.")], verify={"supported": False, "unsupported_claims": ["x"]})
    answer, _ = await c.say("yes")
    assert answer["outcome"] == "escalated" and "ESC-" in answer["text"]


async def test_model_cannot_set_internal_system_flag():
    c = Convo()
    await c.login()
    answer, _ = await c.say("whatever", [
        completion(tool_calls=[("escalate_to_human", {"reason": "x", "summary": "x", "_system": True})]),
        completion("Would you like a specialist to look at this?")],
        classify={"in_scope": True, "requires_policy": False, "intent": "other", "injection": False})
    assert answer["session"]["tickets"] == []


# ---------------------------------------------------------------- fix9

async def test_free_user_can_learn_enterprise_features():
    c = Convo()
    await c.login("bob@example.com", "2345")

    def cite_overview(body):
        import json
        res = json.loads([m for m in body["messages"] if m["role"] == "tool"][-1]["content"])["results"]
        ids = [r["id"] for r in res]
        assert any(i.startswith("plans-overview#") for i in ids), ids   # visible to a Free customer
        return completion(f"Enterprise adds SSO and SCIM [{next(i for i in ids if i.startswith('plans-overview#'))}].")

    answer, _ = await c.say("what exclusive features do enterprise accounts have? sso?", [
        completion(tool_calls=[("search_policies", {"query": "enterprise exclusive features sso"})]), cite_overview])
    assert answer["outcome"] == "answered" and answer["citations"]


async def test_pasted_bot_text_containing_yes_does_not_confirm():
    c = Convo()
    await c.login()
    await c.propose({"action": "refund_last_charge"})
    answer, _ = await c.say("reply “yes” and I’ll finalize the refund.", [
        completion(tool_calls=[("execute_action", {"action": "refund_last_charge", "confirm": True})])])
    assert not crm.get("cus_alice")["last_charge"].get("refunded")
    assert answer["text"].startswith("I can do this for you")


async def test_proposal_turn_uses_only_classifier_and_one_planning_call():
    c = Convo()
    await c.login()
    answer, _ = await c.say("i want a refund", [completion(tool_calls=[("execute_action", {"action": "refund_last_charge"})])])
    assert len(c.planning_calls()) == 1 and len(c.last_fake.calls) == 2      # classifier + 1 plan, no verifier
    assert "Reply yes to confirm" in answer["text"] and "[refund-policy#" in answer["text"]
