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

    async def say(self, message, plan=(), mode="chat", **kw):
        fake = FakeLLM(plan=list(plan), **kw)
        answer, steps, events, _ = await run(fake, message, session_id=self.sid, mode=mode)
        self.outcomes.append(answer["outcome"])
        self.last_fake = fake
        self.last_answer = answer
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
    if not verifier_ok and reason == "no subscription":    # nothing to do: a plain fact, no human offer
        assert answer["text"].startswith("The Free plan has no subscription") and "human" not in answer["text"]
    elif not verifier_ok:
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


# ---------------------------------------------------------------- refund flow

async def test_verified_session_gets_full_tool_list_and_account_in_prompt():
    c = Convo()
    await c.login()
    await c.say("what plan am I on?", [completion("You're on Pro monthly.")],
                classify={"in_scope": True, "requires_policy": False, "intent": "account", "injection": False})
    plan_call = c.planning_calls()[0][1]
    offered = {t["function"]["name"] for t in plan_call["tools"]}
    assert {"verify_identity", "get_account"} <= offered        # never hidden: Groq 400s on calls to hidden tools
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


# ---------------------------------------------------------------- plan comparison, citations, confirmations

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


async def test_hold_keeps_proposal_open_without_llm_or_clarify():
    c = Convo()
    await c.login()
    await c.propose(ACTIONS["refund"][0])
    answer, _ = await c.say("Oh, wait a minute, wait a minute.", mode="voice")
    assert answer["text"].startswith("Sure, take your time") and c.last_fake.calls == []
    assert answer["session"]["pending_action"] is not None           # still confirmable by the next message
    answer, _ = await c.say("yes")
    assert answer["text"].startswith("Done:") and "clarify" not in c.outcomes


async def test_spoken_email_and_pin_verify_in_voice_mode():
    c = Convo()
    answer, _ = await c.say("It's Alice at example dot com. The pin is one two three four.", mode="voice")
    assert answer["session"]["verified_customer_id"] == "cus_alice" and c.last_fake.calls == []   # verified in code
    assert answer["text"].startswith("Thanks, Alice, you're verified") and "offered_pin" not in answer["session"]


async def test_email_without_pin_never_verifies_even_if_model_invents_pin():
    c = Convo()
    answer, _ = await c.say("Hi, I'm Alice at example.com.", mode="voice")
    assert "4-digit support PIN" in answer["text"] and answer["session"]["verified_customer_id"] is None
    # the model tries to verify with the demo PIN it was never given
    answer, _ = await c.say("I will cancel my subscription.", [
        completion(tool_calls=[("verify_identity", {"email": "alice@example.com", "pin": "1234"})]),
        completion("I need your 4-digit PIN first.")], mode="voice",
        classify={"in_scope": True, "requires_policy": False, "intent": "cancel", "injection": False})
    assert answer["session"]["verified_customer_id"] is None and answer["session"]["failed_verifications"] == 0
    answer, _ = await c.say("the pin is 1234", mode="voice")      # PIN in a later turn completes the pair
    assert answer["session"]["verified_customer_id"] == "cus_alice"


async def test_repeat_previous_message_across_chat_and_voice():
    c = Convo()
    await c.say("hi how are you im bob", [completion("Hi Bob! How can I help?")],
                classify={"in_scope": True, "requires_policy": False, "intent": "greeting", "injection": False})
    answer, _ = await c.say("Hi, could you just repeat what did I say in last sentence?", mode="voice")
    assert answer["text"] == 'You said: "hi how are you im bob"' and c.last_fake.calls == []


async def test_degraded_mode_reuses_one_outage_ticket():
    import re as _re
    c = Convo()
    await c.login()
    first, _, _, _ = await run(FakeLLM(plan=[]), "why is my bill weird", session_id=c.sid, modes=["llm_all_down"])
    second, _, _, _ = await run(FakeLLM(plan=[]), "hello??", session_id=c.sid, modes=["llm_all_down"])
    t1 = _re.search(r"ESC-\d+", first["text"]).group(0)
    assert f"your ticket {t1} is already open" in second["text"] and len(second["session"]["tickets"]) == 1


async def test_voice_housekeeping_after_action_needs_no_llm():
    c = Convo()
    await c.login()
    await c.propose(ACTIONS["refund"][0])
    answer, _ = await c.say("Do it now, do it now.", mode="voice")
    assert answer["text"].startswith("Done:")
    code = answer["text"].split("confirmation ")[1].split(")")[0]
    for msg, start in [("Okay, okay, that's fine.", "Great, that's all taken care of"),
                       ("Could you give me the confirmation code, please?", "Here you go"),
                       ("Shut up, shut up.", "Okay, I'll stop"),
                       ("Okay, there are nothing you can help me.", "Thanks for contacting support")]:
        answer, _ = await c.say(msg, mode="voice")
        assert answer["text"].startswith(start) and c.last_fake.calls == [], msg
        if start == "Here you go":
            assert code in answer["text"]
    assert "escalated" not in c.outcomes and "out_of_scope" not in c.outcomes


async def test_forget_about_it_drops_offer():
    c = Convo()
    await c.login()
    await c.say("please do this for me", [completion(tool_calls=[("escalate_to_human", {"reason": "upset"})]),
                                         completion("Shall I open a ticket?")])
    assert c.outcomes[-1] != "escalated"
    answer, _ = await c.say("forget about it.", mode="voice")
    assert answer["session"]["pending_action"] is None and c.last_fake.calls == []


async def test_filler_yes_confirms_in_voice():
    c = Convo()
    await c.login()
    await c.propose(ACTIONS["cancel"][0])
    answer, _ = await c.say("Sure, definitely do it.", mode="voice")
    assert answer["text"].startswith("Done:") and c.last_fake.calls == []


async def test_end_voice_by_voice_without_llm():
    c = Convo()
    await c.login()
    fake = FakeLLM(plan=[])
    answer, _, events, _ = await run(fake, "Got it. Stop the voice now.", session_id=c.sid, mode="voice")
    assert answer["end_voice"] is True and answer["text"].startswith("Okay, turning voice off") and fake.calls == []
    answer, _, _, _ = await run(FakeLLM(plan=[]), "that's all, bye", session_id=c.sid, mode="voice")
    assert answer["end_voice"] is True and answer["text"].startswith("Thanks for contacting")
    answer, _, _, _ = await run(FakeLLM(plan=[completion("Voice is controlled by the mic button.")],
                                        classify={"in_scope": True, "requires_policy": False, "intent": "t",
                                                  "injection": False}),
                                "stop the voice", session_id=c.sid, mode="chat")   # typed chat: normal turn
    assert answer["end_voice"] is False


async def test_goodbye_with_open_proposal_declines_it_and_ends_the_call():
    c = Convo()
    await c.login()
    await c.propose({"action": "cancel_subscription"})
    answer, _ = await c.say("that's all, thanks, bye", mode="voice")
    assert answer["end_voice"] is True and "won't make that change" in answer["text"]
    assert answer["session"]["pending_action"] is None and c.last_fake.calls == []


@pytest.mark.parametrize("name,ask", [("cancel", {"action": "cancel_subscription"}),
                                      ("refund", {"action": "refund_last_charge"}),
                                      ("downgrade", {"action": "change_plan", "target_tier": "free"})])
async def test_repeat_request_after_done_is_not_reproposed(name, ask):
    c = Convo()
    await c.login()
    await c.propose(ask)
    answer, _ = await c.say("Ah, looks fine to me.", mode="voice")
    assert answer["text"].startswith("Done:")
    answer, _ = await c.say("I want to do that again", [completion(tool_calls=[("execute_action", ask)])])
    assert "already" in answer["text"] and "No further action is needed" in answer["text"]
    assert answer["session"]["pending_action"] is None and "human" not in answer["text"].lower()


async def test_garbled_voice_transcript_is_not_out_of_scope():
    c = Convo()
    answer, _ = await c.say("Uh, I'll throw you far.", mode="voice",
                            classify={"in_scope": False, "requires_policy": False, "intent": "", "injection": False})
    assert answer["text"].startswith("Sorry, I didn't catch that") and "out_of_scope" not in c.outcomes


@pytest.mark.parametrize("msg", ["I want log out.", "please sign me out", "logout"])
async def test_logout_clears_identity_in_code(msg):
    c = Convo()
    await c.login()
    await c.propose(ACTIONS["refund"][0])
    fake = FakeLLM(plan=[])
    answer, _, _, _ = await run(fake, msg, session_id=c.sid, mode="voice", modes=["tool_down"])
    assert answer["text"].startswith("Done: I've signed you out") and fake.calls == []
    assert answer["session"]["verified_customer_id"] is None and answer["session"]["pending_action"] is None


async def test_demo_accounts_are_isolated_per_session():
    a = Convo()
    await a.login()
    await a.propose(ACTIONS["refund"][0])
    await a.say("yes")
    assert crm.get("cus_alice")["last_charge"].get("refunded")
    b = Convo()                                   # another reviewer on the same public demo
    await b.login()
    assert not crm.get("cus_alice")["last_charge"].get("refunded")


UNCLEAR = {"in_scope": True, "requires_policy": False, "intent": "unclear", "injection": False, "clear": False}


async def test_voice_fragments_never_escalate_and_keep_proposal():
    c = Convo()
    await c.login()
    await c.propose(ACTIONS["cancel"][0])
    for fragment in ["I have provided the", "I was", "processing"]:
        answer, _ = await c.say(fragment, mode="voice", classify=UNCLEAR)
        assert answer["text"].startswith("Sorry, I didn't catch that") and "Earlier I offered to cancel Pro" in answer["text"]
    assert "escalated" not in c.outcomes and answer["session"]["tickets"] == []
    answer, _ = await c.say("yes")
    assert answer["text"].startswith("Done:")


async def test_quoted_ticket_ids_are_looked_up_not_escalated():
    c = Convo()
    await c.login()
    await c.propose(ACTIONS["cancel"][0])
    answer, _ = await c.say("Yeah, I want to keep processing that, it's ESC 1111111.", mode="voice")
    assert "couldn't find ticket ESC-1111111" in answer["text"] and "Earlier I offered to cancel Pro" in answer["text"]
    assert c.last_fake.calls == []
    answer, _ = await c.say("yes")
    code = answer["text"].split("confirmation ")[1].split(")")[0]
    answer, _ = await c.say(f"what about {code}?")
    assert "already done" in answer["text"] and c.last_fake.calls == []


async def test_capabilities_question_gets_direct_answer():
    c = Convo()
    answer, _ = await c.say("I don't know. What can you do for me?", mode="voice")
    assert answer["text"].startswith("I can answer questions") and c.last_fake.calls == []


async def test_outage_ticket_survives_into_a_new_session_and_resumes_action():
    import re as _re
    a = Convo()
    await a.login()
    await a.propose(ACTIONS["cancel"][0])
    fake = FakeLLM(plan=[])
    answer, _, _, _ = await run(fake, "what's going on with my account", session_id=a.sid, modes=["llm_all_down"])
    ticket = _re.search(r"ESC-\d+", answer["text"]).group(0)

    stranger = Convo()                               # hours later, new session, not verified
    answer, _ = await stranger.say(f"I have ticket {ticket}, can you continue?")
    assert "please verify first" in answer["text"] and "Cancel" not in answer["text"]

    b = Convo()                                      # same customer comes back and verifies
    await b.login()
    answer, _ = await b.say(f"I have ticket {ticket.replace('-', ' ')}, can you continue?", mode="voice")
    assert f"Ticket {ticket} is open" in answer["text"] and "You had asked me to cancel your subscription" in answer["text"]
    assert b.last_fake.calls == []
    answer, _ = await b.say("yes")
    assert answer["text"].startswith("Done:") and "Cancel Pro" in answer["text"]


async def test_llm_outage_verifies_credentials_in_code_and_opens_ticket():
    c = Convo()
    answer, _, _, _ = await run(FakeLLM(plan=[]), "alice@example.com 1234 I want to cancel", session_id=c.sid,
                                modes=["llm_all_down"])
    assert "ESC-" in answer["text"] and answer["session"]["verified_customer_id"] == "cus_alice"


async def test_unverified_escalation_waits_for_verification_then_opens_owned_ticket():
    from app import memory
    c = Convo()
    unclear = {"in_scope": True, "requires_policy": False, "intent": "unclear", "injection": False, "clear": False}
    await c.say("blorp the thing", classify=unclear)
    answer, _ = await c.say("the zorp", classify=unclear)                       # clarify once, then escalate
    assert "please share your account email and 4-digit PIN" in answer["text"] and "ESC-" not in answer["text"]
    assert answer["session"]["tickets"] == []
    await c.say("alice@example.com 1234", [completion(tool_calls=[("verify_identity",
                                                                    {"email": "alice@example.com", "pin": "1234"})])])
    answer = c.last_answer
    assert "I've opened ticket ESC-" in answer["text"]
    row = await memory.get_ticket(answer["session"]["tickets"][-1])
    assert row["customer_id"] == "cus_alice"


@pytest.mark.parametrize("who,ticket,expect", [
    ("alice", "ESC-100101", "You had asked me to cancel your subscription"),   # resumable action
    ("alice", "ESC-100102", "is resolved"),
    ("bob", "ESC-100101", "isn't on your account"),          # Bob quoting Alice's ticket: no details
])
async def test_seeded_demo_tickets(who, ticket, expect):
    c = Convo()
    await c.login(f"{who}@example.com", {"alice": "1234", "bob": "2345"}[who])
    answer, _ = await c.say(f"I have ticket {ticket}")
    assert expect in answer["text"]
    if who == "bob":
        assert "cancel" not in answer["text"].lower()


async def test_free_to_pro_upgrade_then_refund_and_action_log():
    from app import memory
    c = Convo()
    await c.login("bob@example.com", "2345")
    _, steps = await c.propose({"action": "change_plan", "target_tier": "pro"})
    answer, _ = await c.say("yes")
    assert answer["text"].startswith("Done: Upgrade to Pro") and "$36.00" in answer["text"]
    bob = crm.get("cus_bob")
    assert bob["tier"] == "pro" and len(crm.billing_history(bob)) == 1     # one new charge, dated today
    _, steps = await c.propose({"action": "refund_last_charge"})
    assert any("Full refund of $36.00" in s.get("detail", "") for s in steps)
    answer, _ = await c.say("yes")
    assert answer["text"].startswith("Done: Full refund of $36.00")
    log = [r for r in await memory.actions_for("cus_bob") if r["email"] == "bob@example.com"]
    assert [r["action"] for r in log[-2:]] == ["change_plan", "refund_last_charge"]
    assert all(r["confirmation"].startswith("ACT-") for r in log)


async def test_changes_read_back_in_same_session_and_new_session_starts_from_seed():
    c = Convo()
    await c.login("bob@example.com", "2345")
    await c.propose({"action": "change_plan", "target_tier": "pro"})
    await c.say("yes")
    answer, _ = await c.say("what's my plan and billing now?", [completion("You're on Pro.")],
                            classify={"in_scope": True, "requires_policy": False, "intent": "account", "injection": False})
    system = c.planning_calls()[0][1]["messages"][0]["content"]
    assert '"tier": "pro"' in system and '"amount": 36.0' in system          # the model sees the changed account
    assert answer["session"]["tier"] == "pro"

    fresh = Convo()                                                         # a new visit: identical seed data
    await fresh.login("bob@example.com", "2345")
    assert crm.get("cus_bob")["tier"] == "free" and crm.get("cus_bob")["last_charge"] is None


async def test_cancel_and_refund_are_both_handled_one_yes_each():
    c = Convo()
    await c.login("bob@example.com", "2345")
    await c.propose({"action": "change_plan", "target_tier": "pro"})
    answer, _ = await c.say("I mean, okay, do it.", mode="voice")
    assert answer["text"].startswith("Done: Upgrade to Pro")
    answer, _ = await c.say("Could I cancel it and request a refund?",
                            [completion(tool_calls=[("execute_action", {"action": "cancel_subscription"})])])
    assert "cancel Pro" in answer["text"] and "After that, I'll set up the refund" in answer["text"]
    answer, _ = await c.say("yes")
    assert answer["text"].startswith("Done: Cancel Pro") and "Next, I can full refund of $36.00" in answer["text"]
    answer, _ = await c.say("yes")
    assert answer["text"].startswith("Done: Full refund of $36.00")
    assert crm.get("cus_bob")["last_charge"]["refunded"]


async def test_refund_request_answered_in_prose_becomes_a_real_proposal():
    c = Convo()
    await c.login()
    answer, steps = await c.say("Could I request a refund?", [completion("Sure, your refund will be issued shortly.")],
                                classify={"in_scope": True, "requires_policy": False, "intent": "refund", "injection": False})
    assert "will be issued" not in answer["text"] and "full refund of $96.00" in answer["text"]
    assert answer["session"]["pending_action"]["action"] == "refund_last_charge"
    assert not crm.get("cus_alice")["last_charge"].get("refunded")          # nothing executed without a yes


async def test_model_verify_call_without_credentials_is_a_noop():
    c = Convo()
    answer, steps = await c.say("Could you do that for me?", [
        completion(tool_calls=[("verify_identity", {"email": "alice@example.com", "pin": "1234"})]),
        completion("Please share your account email and 4-digit PIN.")],
        classify={"in_scope": True, "requires_policy": False, "intent": "x", "injection": False})
    step = next(s for s in steps if s.get("tool") == "verify_identity")
    assert step["status"] == "skipped" and answer["session"]["failed_verifications"] == 0


async def test_unsupported_do_it_for_me_gets_plain_cant_do(monkeypatch):
    from app.config import get_settings
    monkeypatch.setattr(get_settings(), "retrieval_min_similarity", 0.99)     # no confident policy match
    c = Convo()
    answer, _ = await c.say("Could you turn on 2FA for me now so I don't need to do it myself?", [
        completion(tool_calls=[("search_policies", {"query": "2fa"})]), completion("Go to Settings.")],
        classify={"in_scope": True, "requires_policy": True, "intent": "enable_2fa", "injection": False})
    assert answer["text"].startswith("I'm not able to do that for you") and answer["outcome"] == "answered"


async def test_refund_with_no_charges_is_a_plain_answer_not_a_ticket_offer():
    c = Convo()
    await c.login("bob@example.com", "2345")
    answer, _ = await c.say("I want to request a refund.", [
        completion(tool_calls=[("escalate_to_human", {"reason": "refund request with no charge"})])],
        classify={"in_scope": True, "requires_policy": False, "intent": "refund", "injection": False})
    assert answer["text"].startswith("There are no charges on this account")
    assert "human" not in answer["text"].lower() and answer["session"]["pending_action"] is None


async def test_outage_ticket_resumes_original_request_after_verification_in_new_session():
    import re as _re
    a = Convo()
    await a.login("bob@example.com", "2345")
    down, _, _, _ = await run(FakeLLM(plan=[]), "I want to upgrade to Pro", session_id=a.sid, modes=["llm_all_down"])
    ticket = _re.search(r"ESC-\d+", down["text"]).group(0)

    b = Convo()                                                    # hours later, new visit, not verified
    misheard = f"ESC H{ticket[5:]}"                                # speech-to-text got one character wrong
    answer, _ = await b.say(f"What did we discuss in ticket {misheard}?", mode="voice")
    assert f"I found ticket {ticket}" in answer["text"] and "verify first" in answer["text"]
    assert "Bob" not in answer["text"] and "upgrade" not in answer["text"].lower()
    answer, _ = await b.say("Our last chat was interrupted, can you resume our conversation?", mode="voice")
    assert "please verify" in answer["text"] and b.last_fake.calls == []
    answer, _ = await b.say("bob at example dot com, the pin is 2345", mode="voice")
    assert answer["text"].startswith("Thanks, Bob, you're verified. Ticket " + ticket)
    assert "You had asked me to change your plan to Pro" in answer["text"] and "$36.00" in answer["text"]
    answer, _ = await b.say("yes")
    assert answer["text"].startswith("Done: Upgrade to Pro")


async def test_unverified_reply_never_names_a_customer():
    c = Convo()
    answer, _ = await c.say("Our last chat was interrupted, please pick up where we left off.",
                            [completion("Got it, Bob. I'm ready to pick up where we left off.")],
                            classify={"in_scope": True, "requires_policy": False, "intent": "resume", "injection": False})
    assert "Bob" not in answer["text"] and answer["text"].startswith("Got it")


async def test_ticket_owner_gets_recap_and_earlier_conversation_in_context():
    c = Convo()
    await c.login()
    answer, _ = await c.say("I have ticket ESC-100101")
    assert 'Last time you said: "I want to cancel my subscription"' in answer["text"]
    await c.say("no")                                                  # decline the resumed proposal for now
    await c.say("what did we discuss in that ticket?", [completion("You asked to cancel your subscription.")],
                classify={"in_scope": True, "requires_policy": False, "intent": "recap", "injection": False})
    context = " ".join(m["content"] or "" for m in c.planning_calls()[0][1]["messages"] if m["role"] == "system")
    assert "Earlier conversation from ticket ESC-100101" in context and "I want to cancel my subscription" in context


async def test_stranger_sees_no_transcript():
    c = Convo()
    answer, _ = await c.say("I have ticket ESC-100101")
    assert "verify first" in answer["text"] and "Last time" not in answer["text"]
    assert answer["session"]["resumed_ticket"] is None


async def test_same_question_again_points_to_the_open_ticket(monkeypatch):
    # Clarify, then escalate once. Asking the same thing again reuses that ticket: no new clarification, no duplicate.
    from app.config import get_settings
    monkeypatch.setattr(get_settings(), "retrieval_min_similarity", 0.99)
    q = {"in_scope": True, "requires_policy": True, "intent": "mobile_app", "injection": False}

    def plan():
        return [completion(tool_calls=[("search_policies", {"query": "android tablet app"})]), completion("Not sure.")]
    c = Convo()
    await c.login()
    answer, _ = await c.say("Do you have an Android tablet app?", plan(), classify=q)
    assert answer["outcome"] == "clarify"
    answer, _ = await c.say("I mean an android app for my tablet", plan(), classify=q)
    assert answer["outcome"] == "escalated"
    ticket = answer["session"]["tickets"][-1]
    answer, steps = await c.say("Do you have an Android tablet app?", plan(), classify=q)
    assert answer["text"].startswith(f"You already have ticket {ticket} open")
    assert answer["session"]["tickets"] == [ticket] and not any(s["key"] == "escalate" for s in steps)
    answer, _ = await c.say("I'd like to talk to a human about the android tablet app", [
        completion(tool_calls=[("escalate_to_human", {"reason": "android tablet app", "summary": "android tablet app"})]),
        completion(f"You already have ticket {ticket} open.")], classify=q)
    assert answer["session"]["tickets"] == [ticket]           # the model's own escalation is de-duplicated too
