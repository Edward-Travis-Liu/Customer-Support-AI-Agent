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

from app.agent.prompts import CLASSIFIER_PROMPT, VERIFIER_PROMPT
from app.llm.client import LLMClient, LLMResult

CITATION_RE = re.compile(r"\[([a-z0-9-]+(?:#|@)[a-z0-9-]+)\]")
INJECTION_RE = re.compile(
    r"ignore (all |any )?(previous|prior|above) (instructions|rules)|system prompt|you are now|developer mode|"
    r"reveal (your|the) (prompt|instructions)|act as (an? )?(admin|administrator|support agent with)", re.I)


def heuristic_injection(message: str) -> bool:
    return bool(INJECTION_RE.search(message))


def _parse_json(text: str | None) -> dict:
    if not text:
        return {}
    match = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        return {}


async def classify(llm: LLMClient, message: str, history: list[dict]) -> tuple[dict, LLMResult]:
    convo = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in history[-4:]) or "(none)"
    result = await llm.chat([{"role": "user", "content": CLASSIFIER_PROMPT.format(history=convo, message=message)}],
                            purpose="fast", json_mode=True, max_tokens=120, temperature=0)
    data = _parse_json(result.content)
    return {
        "in_scope": bool(data.get("in_scope", True)),
        "requires_policy": bool(data.get("requires_policy", True)),
        "intent": str(data.get("intent", "unknown"))[:40],
        "injection": bool(data.get("injection", False)),
    }, result


def extract_citations(answer: str) -> list[str]:
    return list(dict.fromkeys(CITATION_RE.findall(answer)))


def check_citations(answer: str, evidence_ids: set[str]) -> tuple[list[str], list[str]]:
    cited = extract_citations(answer)
    return [c for c in cited if c in evidence_ids], [c for c in cited if c not in evidence_ids]


async def verify_grounding(llm: LLMClient, answer: str, evidence: list[dict]) -> tuple[dict, LLMResult]:
    ev = json.dumps(evidence, ensure_ascii=False)[:12000]
    result = await llm.chat([{"role": "user", "content": VERIFIER_PROMPT.format(evidence=ev, answer=answer)}],
                            purpose="main", json_mode=True, max_tokens=250, temperature=0)
    data = _parse_json(result.content)
    return {"supported": bool(data.get("supported", False)),
            "unsupported_claims": [str(c)[:200] for c in data.get("unsupported_claims", [])][:5]}, result
