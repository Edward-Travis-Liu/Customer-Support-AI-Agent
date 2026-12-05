"""Guardrails around the reasoning loop.

1. Input guard (before the loop): a cheap LLM classifier decides scope, whether the answer needs policy
   grounding, and flags prompt injection. A regex pre-check catches the obvious injections for free.
   If the classifier itself is unavailable we fail *closed* on grounding (requires_policy=True).
2. Retrieval gate (inside search_policies): below the similarity threshold the tool returns no passages,
   so the model has nothing to paraphrase and the loop escalates.
3. Output checks (after the loop drafts an answer):
   a. deterministic citation check: cited ids must exist in this turn's evidence (catches invented ids);
   b. LLM verifier: every factual claim must be supported by the evidence (passages + tool outputs).
   A failed check triggers one regeneration with feedback, then escalation.
"""
from __future__ import annotations

import json
import re

import logging

from app.agent.prompts import CLASSIFIER_PROMPT, VERIFIER_PROMPT
from app.llm.client import LLMClient, LLMResult

log = logging.getLogger("support_agent.guardrails")


class ClassifierError(Exception):
    def __init__(self, msg: str, result: LLMResult | None = None):
        super().__init__(msg)
        self.result = result

CITATION_RE = re.compile(r"\[([a-z0-9-]+(?:#|@)[a-z0-9-]+)\]")
INJECTION_RE = re.compile(
    r"ignore (all |any )?(previous|prior|above) (instructions|rules)|system prompt|you are now|developer mode|"
    r"reveal (your|the) (prompt|instructions)|act as (an? )?(admin|administrator|support agent with)", re.I)


EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PIN_RE = re.compile(r"\b\d{4}\b")
FILLER_RE = re.compile(
    r"\b(hi|hello|hey|my|email|e-mail|address|is|pin|code|support|it's|its|i'm|im|i am|this is|here|and|"
    r"the|it|ok|okay|sure|please|thanks|thank you|yes|yep|no|nope|confirm|go ahead|do it|sounds good|i guess|i think)\b", re.I)


AFFIRM_WORDS = {"yes", "yep", "yeah", "yup", "y", "sure", "ok", "okay", "confirm", "confirmed", "go", "ahead",
                "do", "it", "please", "proceed", "sounds", "good", "fine", "thats", "that's", "correct", "absolutely",
                "thanks", "thank", "you", "lets", "let's", "right", "great", "perfect", "alright", "agreed", "now",
                # spoken fillers around a yes: "sure, definitely do it", "hmm, okay, I guess"
                "definitely", "certainly", "of", "course", "totally", "hmm", "um", "uh", "oh", "well", "so", "then",
                "just", "i", "guess", "think", "really", "ah", "looks", "look", "to", "me", "mean"}
AFFIRM_CORE = {"yes", "yep", "yeah", "yup", "y", "sure", "ok", "okay", "confirm", "confirmed", "proceed", "absolutely",
               "agreed", "alright"} | {"go", "fine", "good"}
DECLINE_RE = re.compile(r"\b(no|nope|nah|cancel|forget (about )?it|never ?mind|don'?t|do not|stop|not now|changed my mind|"
                        r"hold off|skip it|leave it)\b", re.I)
CONFIRM_ASK_RE = re.compile(
    r"(reply|respond|say|type)\W+(with\W+)?\W*yes|please confirm|can you confirm|to confirm|shall i\b|"
    r"should i (go ahead|proceed)|would you like me to (proceed|go ahead|initiate|create|set up|start|do|make|submit|process|apply)|"
    r"do you want me to (proceed|go ahead|initiate|create|set up|start|make|submit|process|apply)", re.I)


HUMAN_REQUEST_RE = re.compile(r"\b(talk|speak|chat|connect)\b.{0,25}\b(human|person|agent|someone|representative|specialist)\b|"
                              r"\b(human|real person|representative)\b|\bescalat\w*|\bopen a ticket\b", re.I)
CHARGE_MENTION_RE = re.compile(
    r"\$\s?\d|\b\d+(\.\d\d)?\s?(usd|dollars?|bucks)\b|\b(charge|charged|order|invoice|payment|transaction|receipt)s?\b|"
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2}", re.I)
EMAIL_ANY_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def asks_for_human(message: str) -> bool:
    return bool(HUMAN_REQUEST_RE.search(message or ""))


def mentions_charge(message: str) -> bool:
    return bool(CHARGE_MENTION_RE.search(message or ""))


def contains_affirmation(message: str) -> bool:
    """True if the customer said yes somewhere and did not also say no (for mixed messages like
    "yes do it, and which policy covers this?")."""
    words = re.findall(r"[a-z']+", (message or "").lower())
    # The yes must LEAD the reply ("yes, and…", "ok go ahead"): a pasted "reply “yes” and I'll…" is not a yes.
    leads = bool(words) and (words[0] in AFFIRM_CORE or words[:2] in (["go", "ahead"], ["do", "it"]))
    return leads and len(words) <= 15 and not DECLINE_RE.search(message or "")


def is_decline_plus_request(message: str) -> bool:
    """"no, just that $20 order" / "no, downgrade instead": declines the pending proposal AND asks something new."""
    return bool(DECLINE_RE.search(message or "")) and confirmation_reply(message) is None


def confirmation_reply(message: str) -> str | None:
    """'yes' / 'no' when the message is purely a confirmation or a decline of a pending proposal, else None
    (anything with real content, e.g. "actually cancel instead", goes through the normal LLM loop)."""
    text = message.lower().strip()
    if DECLINE_RE.search(text):
        words = re.findall(r"[a-z']+", text)
        # "no", "no just forget it", "cancel that" ... but not "no, downgrade to free instead"
        decline_vocab = {"no", "nope", "nah", "cancel", "forget", "it", "never", "mind", "nevermind", "don't", "dont",
                         "do", "not", "stop", "now", "just", "that", "thanks", "thank", "you", "please", "changed",
                         "my", "hold", "off", "skip", "leave", "i", "actually", "on", "second", "thought", "ok", "okay", "about"}
        return "no" if all(w in decline_vocab for w in words) else None
    words = re.findall(r"[a-z']+", text)
    if words and all(w in AFFIRM_WORDS for w in words) and (any(w in AFFIRM_CORE for w in words) or "do it" in text):
        return "yes"
    return None


def asks_for_confirmation(draft: str) -> bool:
    return bool(CONFIRM_ASK_RE.search(draft or ""))


HIGH_RISK_RE = re.compile(
    r"hack|compromis|unauthori[sz]ed|not me\b|wasn'?t me|someone (else )?(logged|accessed|used|changed)|"
    r"stolen|fraud|chargeback|dispute|phish|breach|leak|lawyer|attorney|legal action|lawsuit|\bsue\b|"
    r"data (loss|lost|deleted)|deleted (all|everything)", re.I)
ACCOUNT_TOPIC_RE = re.compile(
    r"account|subscription|plan|bill|invoice|charge|payment|card|email|notice|renew|expir|status|access|"
    r"locked|workspace|pin|password|refund|cancel", re.I)


ACCOUNT_STATUS_RE = re.compile(
    r"(wrong|problem|issue|status|happen\w*)\b.{0,40}\baccount|\baccount\b.{0,40}\b(wrong|problem|issue|status|ok|okay|fine)\b|"
    r"\b(got|get|received?|getting)\b.{0,25}\b(email|notice|message|warning)", re.I)


def apply_overrides(verdict: dict, message: str, verified: bool) -> dict:
    """Code has the last word on two routing flags the LLM tends to over-apply:
    * high_risk escalates without trying to help, so it needs an explicit security/legal signal in the text;
    * 'unclear' asks the customer to rephrase, which is wrong when a verified customer is plainly asking
      about their own account ("any problem with my account?"): that is an account_status question."""
    v = dict(verdict)
    if v.get("high_risk") and not HIGH_RISK_RE.search(message):
        v["high_risk"] = False
        v["overridden"] = "high_risk dropped: no security/legal signal"
    if verified and ACCOUNT_STATUS_RE.search(message):
        # "anything wrong with my account?" is answered from get_account, not from a policy search (a forced
        # search on vague wording scores low and would turn into a clarifying question).
        v.update(clear=True, intent="account_status", requires_policy=False,
                 overridden="account status question → answer from the account record")
    elif not v.get("clear", True) and verified and ACCOUNT_TOPIC_RE.search(message):
        v["clear"] = True
        v["intent"] = "account_status"
        v["requires_policy"] = False    # answered from get_account; status meaning comes from crm.status_note
        v["overridden"] = "clear: verified customer asking about their account"
    return v


def heuristic_injection(message: str) -> bool:
    return bool(INJECTION_RE.search(message))


# --- Voice transcripts -------------------------------------------------------------------------------
# Speech-to-text writes what it hears: "alice at example dot com", "one two three four". Credentials are matched
# by regex in code, so voice turns are normalised to the written form first (deterministic, no LLM call).
_DIGIT_WORDS = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
                "six": "6", "seven": "7", "eight": "8", "nine": "9"}
_SPOKEN_EMAIL_RE = re.compile(
    r"\b([a-z0-9][\w.+-]*)\s+at\s+([a-z0-9-]+(?:(?:\.|\s+dot\s+)[a-z0-9-]+)+)\b", re.I)
_DIGIT_TOKEN = r"(?:\d{1,3}|zero|oh|one|two|three|four|five|six|seven|eight|nine)"
_SPOKEN_DIGITS_RE = re.compile(rf"\b{_DIGIT_TOKEN}(?:[\s,-]+{_DIGIT_TOKEN})+\b", re.I)


def normalize_spoken(text: str) -> str:
    """'It's Alice at example dot com, pin one two three four' -> "It's alice@example.com, pin 1234"."""
    def email(m: re.Match) -> str:
        domain = re.sub(r"\s+dot\s+", ".", m.group(2), flags=re.I)
        return f"{m.group(1)}@{domain}".lower()

    def digits(m: re.Match) -> str:
        tokens = re.split(r"[\s,-]+", m.group(0))
        joined = "".join(_DIGIT_WORDS.get(t.lower(), t) for t in tokens)
        return joined if len(joined) == 4 and joined.isdigit() else m.group(0)   # only a 4-digit PIN is rewritten

    return _SPOKEN_DIGITS_RE.sub(digits, _SPOKEN_EMAIL_RE.sub(email, text))


# "Wait a minute", "hold on", "um, let me check": the customer is still talking, not asking anything.
HOLD_RE = re.compile(
    r"^(?:\s*(?:oh|uh|um|umm|hmm|hm|ah|er|so|well|okay|ok|just|wait|hold on|hang on|one|a|the|sec|second|seconds|"
    r"minute|moment|let me|me|check|think|see|look|find it|give|bit|please|sorry)\b[\s,.!?…-]*)+$", re.I)


STOP_RE = re.compile(r"\b(shut up|stop (talking|speaking)|be quiet|quiet please)\b", re.I)
CLOSING_RE = re.compile(r"\bnothing (else |more )?(that )?(you can|to) help\b|\bnothing else\b|\bthat'?s (all|it)\b|"
                        r"\bi'?m (good|done|all set)\b|\b(good)?bye\b|\bhave a (good|nice|great)\b", re.I)
CODE_ASK_RE = re.compile(r"\b(confirmation|reference|ticket)\b.{0,20}\b(code|number|id)\b|\b(confirmation|ticket) code\b", re.I)
ACK_RE = re.compile(r"^(?:\s*(?:ok|okay|that'?s fine|fine|great|cool|alright|all right|got it|perfect|good|thanks|thank you|"
                    r"nice|awesome|yes|yeah|yep|sure|go|go ahead|do it|now)\b[\s,.!-]*)+$", re.I)


def _short(message: str, n: int = 12) -> bool:
    return len(re.findall(r"[\w']+", message)) <= n


VOICE_OFF_RE = re.compile(r"\b(stop|end|turn off|switch off|close|exit|quit)\s+(the\s+)?voice\b|\bvoice\s+(mode\s+)?off\b|"
                          r"\b(switch|go back) to (text|chat|typing)\b", re.I)


LOGOUT_RE = re.compile(r"\b(log|sign)[\s-]*(me\s+)?(out|off)\b|\blogout\b|\bsignout\b", re.I)


# Spoken ids arrive as "ESC 876572", "E S C 8 7 6 5 7 2" or misheard ("ESC H76572"): allow separators between
# digits and one leading letter, then resolve misheard ids by fuzzy match (see AgentRun._resolve_ticket_id).
TICKET_ID_RE = re.compile(r"\b(E\s?S\s?C|A\s?C\s?T)[\s.-]*([A-Z]?\d(?:[\s-]?\d){2,7})(?!\d)", re.I)
CAPABILITIES_RE = re.compile(r"\bwhat (else )?can (you|u) (do|help)|\bhow can you help\b|\bwhat do you (do|offer)\b|"
                             r"\bwhat are you able to\b|\bwhat can i ask\b", re.I)


def ticket_id(message: str) -> str | None:
    """'ESC 104193' / 'esc-104193' -> 'ESC-104193'."""
    m = TICKET_ID_RE.search(message or "")
    if not m:
        return None
    return f"{re.sub(r'[^A-Z]', '', m.group(1).upper())}-{re.sub(r'[^A-Z0-9]', '', m.group(2).upper())}"


RESUME_RE = re.compile(r"\b(resume|continue|pick (it )?up|where we left|keep (going|processing)|that ticket|the ticket|"
                       r"(last|previous|earlier) (chat|conversation))\b", re.I)


def asks_to_resume(message: str) -> bool:
    return bool(RESUME_RE.search(message or ""))


def asks_capabilities(message: str) -> bool:
    return bool(CAPABILITIES_RE.search(message)) and _short(message)


PIN_WORD_RE = re.compile(r"\b(pin|code|passcode)\b", re.I)
REPEAT_RE = re.compile(r"\b(what|repeat)\b.{0,40}\b(i|did i)\b.{0,15}\b(say|said|ask|asked|type|typed|tell|told)\b|"
                       r"\bmy (last|previous) (message|sentence|question)\b", re.I)


def offered_pin(message: str) -> str | None:
    """A 4-digit PIN the customer actually gave: next to an email, after the word PIN/code, or alone."""
    pins = PIN_RE.findall(message or "")
    if not pins:
        return None
    if EMAIL_RE.search(message) or PIN_WORD_RE.search(message) or \
            (heuristic_classify(message) or {}).get("intent") == "credentials":
        return pins[-1]
    return None


def asks_what_i_said(message: str) -> bool:
    return bool(REPEAT_RE.search(message or "")) and _short(message, 16)


REQUEST_VERB_RE = re.compile(r"\b(want|would like|i'?d like|request|get|can i|could i|may i|please|need|give me|"
                             r"issue|process|go ahead and)\b", re.I)
REFUND_WORD_RE = re.compile(r"\brefund\b", re.I)
CANCEL_WORD_RE = re.compile(r"\bcancel(l?ing|l?ation)?\b.{0,25}\b(subscription|plan|pro|membership|it|account)\b", re.I)
SPECIFIC_CHARGE_RE = re.compile(r"\$\s?\d|\b\d+(\.\d\d)?\s?(usd|dollars?|bucks)\b|"
                                r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2}", re.I)
DO_FOR_ME_RE = re.compile(r"\b(can|could|would|will) you\b.{0,40}\b(do|turn|enable|set|change|reset|disable|activate|"
                          r"switch|update|add|remove|fix)\b|\b(do|turn) (it|that|this)( on)? for me\b|"
                          r"\bso i don'?t (need|have) to\b|\bfor me\b.{0,20}\b(now|myself)\b", re.I)


PLAN_CHANGE_RES = (
    (re.compile(r"\bupgrad\w*\b.{0,20}\benterprise\b|\benterprise\b.{0,20}\bupgrad", re.I), {"action": "change_plan", "target_tier": "enterprise"}),
    (re.compile(r"\bupgrad\w*\b.{0,20}\bpro\w*|\b(switch|move|go)\b.{0,10}\bto pro\b", re.I), {"action": "change_plan", "target_tier": "pro"}),
    (re.compile(r"\bdowngrad\w*\b|\b(switch|move|go)\b.{0,10}\bto (the )?free\b", re.I), {"action": "change_plan", "target_tier": "free"}),
    (re.compile(r"\breactivat\w*|\brenew\b.{0,20}\b(subscription|plan|pro)\b", re.I), {"action": "reactivate_subscription"}),
)
ACTION_WORDS = {"refund_last_charge": "refund your last charge", "cancel_subscription": "cancel your subscription",
                "reactivate_subscription": "reactivate your subscription"}


def describe_action(a: dict) -> str:
    if a.get("action") == "change_plan":
        return f"change your plan to {(a.get('target_tier') or '').title()}"
    return ACTION_WORDS.get(a.get("action", ""), a.get("action", "make a change"))


def requested_actions(message: str) -> list[dict]:
    """Account actions the customer explicitly asks for, in their order ("cancel it and request a refund").
    A specific charge (amount/date) is left to the model + billing history, so code never guesses which one."""
    msg = message or ""
    if not REQUEST_VERB_RE.search(msg) or SPECIFIC_CHARGE_RE.search(msg):
        return []
    found = []
    for rx, action in ((CANCEL_WORD_RE, {"action": "cancel_subscription"}), (REFUND_WORD_RE, {"action": "refund_last_charge"}),
                       *PLAN_CHANGE_RES):
        m = rx.search(msg)
        if m:
            found.append((m.start(), action))
    return [a for _, a in sorted(found, key=lambda x: x[0])]


SUPPORTED_ACTION_RE = re.compile(r"\b(refund|cancel\w*|plan|upgrad\w*|downgrad\w*|reactivat\w*|ticket|human|agent)\b", re.I)


def asks_agent_to_do(message: str) -> bool:
    """"Can you turn it on for me?": a request for the agent to act on something it has no action for."""
    return bool(DO_FOR_ME_RE.search(message or "")) and not SUPPORTED_ACTION_RE.search(message or "")


def asks_to_log_out(message: str) -> bool:
    """"Log me out" / "sign out": there is no logout tool, so code answers it honestly (and forgets the identity)."""
    return bool(LOGOUT_RE.search(message)) and _short(message)


def asks_to_end_voice(message: str) -> bool:
    """"Stop the voice now" / "turn off voice": end voice mode (the browser switches the mic off)."""
    return bool(VOICE_OFF_RE.search(message)) and _short(message)


def asks_to_stop(message: str) -> bool:
    """"Shut up" / "stop talking": a request to stop speaking, not an out-of-scope question."""
    return bool(STOP_RE.search(message)) and _short(message)


def is_closing(message: str) -> bool:
    """"That's all", "nothing else you can help me with", "bye": end politely, don't offer a ticket."""
    return bool(CLOSING_RE.search(message)) and _short(message)


def asks_for_code(message: str) -> bool:
    return bool(CODE_ASK_RE.search(message)) and _short(message, 20)


def is_acknowledgement(message: str) -> bool:
    """"Okay, that's fine" / "yes, go" with nothing left to confirm."""
    return bool(ACK_RE.match(message))


def is_hold(message: str) -> bool:
    return bool(HOLD_RE.match(message)) and bool(re.search(r"\b(wait|hold|hang|sec|second|minute|moment|let me)\b",
                                                         message, re.I))


def heuristic_classify(message: str) -> dict | None:
    """Deterministic fast path for turns that carry no question: credentials, greetings, confirmations.
    These never need policy grounding, so the LLM classifier is skipped (one less call, one less failure
    mode). Returns None when the message has real content and needs the LLM classifier."""
    has_credentials = bool(EMAIL_RE.search(message) or PIN_RE.search(message))
    rest = FILLER_RE.sub(" ", PIN_RE.sub(" ", EMAIL_RE.sub(" ", message)))
    if re.sub(r"[\W_]+", "", rest):          # anything substantive left -> let the LLM decide
        return None
    return {"in_scope": True, "requires_policy": False, "injection": False, "clear": True, "high_risk": False,
            "intent": "credentials" if has_credentials else "greeting/confirmation"}


def fallback_classify(message: str) -> dict:
    """Used only when the LLM classifier is unavailable: fail closed on grounding for real questions."""
    return heuristic_classify(message) or {"in_scope": True, "requires_policy": True, "injection": False,
                                           "clear": True, "high_risk": False, "intent": "classifier unavailable"}


def _parse_json(text: str | None) -> dict:
    """Extract the first JSON object from model text (tolerates code fences and surrounding prose)."""
    if not text:
        return {}
    for match in re.finditer(r"\{", text):
        try:
            obj, _ = json.JSONDecoder().raw_decode(text[match.start():])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return {}


async def classify(llm: LLMClient, message: str, history: list[dict]) -> tuple[dict, LLMResult]:
    convo = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in history[-4:]) or "(none)"
    result = await llm.chat([{"role": "user", "content": CLASSIFIER_PROMPT.format(history=convo, message=message)}],
                            purpose="fast", max_tokens=1000, temperature=0)
    data = _parse_json(result.content)
    if "in_scope" not in data:
        raise ClassifierError(f"unparseable classifier output: {(result.content or '')[:200]!r}", result)
    return {
        "in_scope": bool(data.get("in_scope", True)),
        "requires_policy": bool(data.get("requires_policy", True)),
        "intent": str(data.get("intent", "unknown"))[:40],
        "clear": bool(data.get("clear", True)),
        "high_risk": bool(data.get("high_risk", False)),
        "injection": bool(data.get("injection", False)),
    }, result


NATIVE_CITE_RE = re.compile(r"【\s*([a-z0-9-]+(?:#|@)[a-z0-9-]+)[^】]*】")


def normalize_citations(text: str) -> str:
    """Some models (e.g. gpt-oss) emit their own citation brackets like 【doc#section†L1】; map them to [doc#section]."""
    return NATIVE_CITE_RE.sub(r"[\1]", text or "").replace("【", "[").replace("】", "]")


def extract_citations(answer: str) -> list[str]:
    return list(dict.fromkeys(CITATION_RE.findall(answer)))


def check_citations(answer: str, evidence_ids: set[str]) -> tuple[list[str], list[str]]:
    cited = extract_citations(answer)
    return [c for c in cited if c in evidence_ids], [c for c in cited if c not in evidence_ids]


async def verify_grounding(llm: LLMClient, answer: str, evidence: list[dict]) -> tuple[dict, LLMResult]:
    ev = json.dumps(evidence, ensure_ascii=False)[:12000]
    result = await llm.chat([{"role": "user", "content": VERIFIER_PROMPT.format(evidence=ev, answer=answer)}],
                            purpose="main", max_tokens=1200, temperature=0)
    data = _parse_json(result.content)
    if "supported" not in data:
        log.warning("unparseable verifier output: %r", (result.content or "")[:200])
        return {"supported": None, "unsupported_claims": []}, result
    return {"supported": bool(data.get("supported", False)),
            "unsupported_claims": [str(c)[:200] for c in data.get("unsupported_claims", [])][:5]}, result


# Words that say nothing about *what* a request is about, so they don't count when comparing topics.
TOPIC_STOP = set("""about after again also another anything because been being could does doing done from have having
help here into just know learn like looking more need please question really should some something tell than that
their them then there these they thing this those very want what when where which while with would your yours
account customer offer ticket human specialist support agent person talk speak open opened confidence unresolved
outage""".split())


def topic_words(text: str) -> set[str]:
    words = re.findall(r"[a-z]{4,}", (text or "").lower())
    return {w[:-1] if w.endswith("s") and not w.endswith("ss") else w for w in words} - TOPIC_STOP


def same_topic(a: str, b: str) -> bool:
    """Cheap topic match for de-duplicating tickets: at least half of the shorter request's topic words are shared
    ("i want to learn about student accounts" ~ "do you offer a student discount?")."""
    wa, wb = topic_words(a), topic_words(b)
    return bool(wa and wb) and len(wa & wb) / min(len(wa), len(wb)) >= 0.5
