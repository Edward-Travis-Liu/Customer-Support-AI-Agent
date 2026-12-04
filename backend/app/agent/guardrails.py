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
    r"the|it|ok|okay|sure|please|thanks|thank you|yes|yep|no|nope|confirm|go ahead|do it|sounds good)\b", re.I)


AFFIRM_WORDS = {"yes", "yep", "yeah", "yup", "y", "sure", "ok", "okay", "confirm", "confirmed", "go", "ahead",
                "do", "it", "please", "proceed", "sounds", "good", "fine", "thats", "that's", "correct", "absolutely",
                "thanks", "thank", "you", "lets", "let's", "right", "great", "perfect", "alright", "agreed"}
AFFIRM_CORE = {"yes", "yep", "yeah", "yup", "y", "sure", "ok", "okay", "confirm", "confirmed", "proceed", "absolutely",
               "agreed", "alright"} | {"go"}
DECLINE_RE = re.compile(r"\b(no|nope|nah|cancel|forget it|never ?mind|don'?t|do not|stop|not now|changed my mind|"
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
    leads = bool(words) and (words[0] in AFFIRM_CORE or words[:2] == ["go", "ahead"])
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
                         "my", "hold", "off", "skip", "leave", "i", "actually", "on", "second", "thought", "ok", "okay"}
        return "no" if all(w in decline_vocab for w in words) else None
    words = re.findall(r"[a-z']+", text)
    if words and all(w in AFFIRM_WORDS for w in words) and any(w in AFFIRM_CORE for w in words):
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
