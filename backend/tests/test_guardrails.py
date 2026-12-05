"""Deterministic guardrail helpers (no database or LLM needed)."""
import pytest

from app.agent.guardrails import _parse_json, heuristic_classify


@pytest.mark.parametrize("msg,fast", [
    ("alice@example.com 1234", True), ("my email is bob@example.com and pin is 2345", True),
    ("yes please", True), ("hi", True), ("can I get a refund? alice@example.com 1234", False),
])
def test_heuristic_fast_path(msg, fast):
    assert (heuristic_classify(msg) is not None) == fast


def test_parse_json_tolerates_fences_and_prose():
    assert _parse_json('Sure:\n```json\n{"in_scope": true, "x": {"y": 1}}\n``` done') == {"in_scope": True, "x": {"y": 1}}
    assert _parse_json("no json here") == {}


def test_action_policy_query_uses_structure_not_raw_text():
    from app.agent.tools import action_policy_query
    q = action_policy_query("change_plan", {"tier": "pro", "billing": "monthly"}, "free")
    assert q == "downgrading from pro to free plan change"


@pytest.mark.parametrize("msg,expected", [
    ("yes", "yes"), ("Yes please!", "yes"), ("sure, go ahead", "yes"), ("ok do it", "yes"), ("confirm", "yes"),
    ("no", "no"), ("no just forget it", "no"), ("never mind", "no"), ("cancel that", "no"), ("nope, not now thanks", "no"),
    ("actually, cancel my subscription instead", None), ("no, downgrade me to free instead", None),
    ("yes and what's the refund policy?", None), ("how do I connect slack?", None),
])
def test_confirmation_reply(msg, expected):
    from app.agent.guardrails import confirmation_reply
    assert confirmation_reply(msg) == expected


@pytest.mark.parametrize("draft,asks", [
    ("Please reply **yes** if you'd like us to initiate this handoff.", True),
    ("Shall I go ahead?", True), ("Would you like me to proceed with the downgrade?", True),
    ("Would you like me to connect you with a human agent?", False), ("Your plan is Pro.", False),
])
def test_asks_for_confirmation(draft, asks):
    from app.agent.guardrails import asks_for_confirmation
    assert asks_for_confirmation(draft) == asks


@pytest.mark.parametrize("msg,human", [
    ("I want to talk to a human", True), ("can I speak to someone", True), ("please escalate this", True),
    ("connect me with an agent", True), ("can you refund the older one too?", False), ("my account is broken", False),
])
def test_asks_for_human(msg, human):
    from app.agent.guardrails import asks_for_human
    assert asks_for_human(msg) == human


def test_normalize_native_citations():
    from app.agent.guardrails import normalize_citations
    assert normalize_citations("within 14 days【refund-policy#pro-monthly-subscriptions】.") == \
        "within 14 days[refund-policy#pro-monthly-subscriptions]."
    assert normalize_citations("x 【refund-policy#pro-monthly-subscriptions†L1-L4】") == "x [refund-policy#pro-monthly-subscriptions]"


@pytest.mark.parametrize("msg,yes", [
    ("yes", True), ("yes do it, and which policy covers this?", True), ("ok go ahead", True), ("go ahead", True),
    ("reply “yes” and I’ll finalize the refund.", False), ("I said yes earlier", False), ("yes no", False),
])
def test_contains_affirmation_requires_leading_yes(msg, yes):
    from app.agent.guardrails import contains_affirmation
    assert contains_affirmation(msg) == yes


@pytest.mark.parametrize("spoken,written", [
    ("It's Alice at example.com. The pin is 1234 I guess.", "It's alice@example.com. The pin is 1234 I guess."),
    ("alice at example dot com, pin one two three four", "alice@example.com, pin 1234"),
    ("my pin is 12 34", "my pin is 1234"),
    ("I was charged 20 on Nov 2", "I was charged 20 on Nov 2"),          # not a PIN: left alone
    ("cancel at the end of the month", "cancel at the end of the month"),
])
def test_normalize_spoken(spoken, written):
    from app.agent.guardrails import normalize_spoken
    assert normalize_spoken(spoken) == written


@pytest.mark.parametrize("msg,hold", [
    ("Oh, wait a minute, wait a minute.", True), ("hold on", True), ("one sec please", True), ("um let me check", True),
    ("wait, can I get a refund?", False), ("ok", False), ("yes", False),
])
def test_is_hold(msg, hold):
    from app.agent.guardrails import is_hold
    assert is_hold(msg) == hold


@pytest.mark.parametrize("msg,expected", [
    ("Do it now, do it now, do it now.", "yes"), ("Yes, yes, go, okay, okay.", "yes"), ("forget about it.", "no"),
])
def test_spoken_confirmations(msg, expected):
    from app.agent.guardrails import confirmation_reply
    assert confirmation_reply(msg) == expected


@pytest.mark.parametrize("msg,kind", [
    ("Shut up, shut up.", "stop"), ("It's okay. Stop speaking.", "stop"),
    ("Okay, there are nothing you can help me.", "closing"), ("That's all, bye", "closing"),
    ("Could you give me the confirmation code, please?", "code"), ("Okay, okay, that's fine.", "ack"),
    ("Is 50 GB enough storage?", None), ("How do I stop it from renewing?", None),
])
def test_housekeeping_detectors(msg, kind):
    from app.agent import guardrails as g
    found = {"stop": g.asks_to_stop(msg), "closing": g.is_closing(msg), "code": g.asks_for_code(msg),
             "ack": g.is_acknowledgement(msg)}
    assert [k for k, v in found.items() if v] == ([kind] if kind else [])


@pytest.mark.parametrize("msg", ["Sure, definitely do it.", "Hmm, okay, I guess.", "Yes, yes, yes.", "Ah, looks fine to me."])
def test_spoken_yes_with_fillers(msg):
    from app.agent.guardrails import confirmation_reply
    assert confirmation_reply(msg) == "yes"


@pytest.mark.parametrize("msg,off", [("Got it. Stop the voice now.", True), ("turn off voice", True),
                                     ("switch to text please", True), ("does the voice plan cost more?", False)])
def test_asks_to_end_voice(msg, off):
    from app.agent.guardrails import asks_to_end_voice
    assert asks_to_end_voice(msg) == off
