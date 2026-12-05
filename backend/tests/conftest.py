"""Tests run against a real Postgres+pgvector (TEST_DATABASE_URL) with the offline hash embedder and a
scripted fake LLM, so the whole agent loop is exercised without API keys or network access."""
import json
import os

import httpx
import pytest

TEST_DB = os.environ.get("TEST_DATABASE_URL")
if not TEST_DB:
    pytest.skip("set TEST_DATABASE_URL to a disposable Postgres database with pgvector", allow_module_level=True)

os.environ.update(DATABASE_URL=TEST_DB, EMBED_MODEL="hash", RETRIEVAL_MIN_SIMILARITY="0.05",
                  GROQ_API_KEY="test", OPENROUTER_API_KEY="test", LLM_MAX_RETRIES="1")

from app import chaos  # noqa: E402
from app.agent import crm  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.llm.client import LLMClient  # noqa: E402
from app.rag.ingest import ingest  # noqa: E402

get_settings.cache_clear()


@pytest.fixture(scope="session", autouse=True)
async def corpus():
    await ingest("heading")
    from app import db, memory
    async with db.connection() as conn:   # tickets from earlier runs would be reused as "already open"
        await conn.execute("DELETE FROM tickets")
    await memory.seed_tickets()
    yield


@pytest.fixture(autouse=True)
def fresh_state():
    crm.reset()
    chaos.activate([])
    yield


def completion(content=None, tool_calls=None):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = [{"id": f"call_{i}_{name}", "type": "function",
                              "function": {"name": name, "arguments": json.dumps(args)}}
                             for i, (name, args) in enumerate(tool_calls)]
    return {"choices": [{"message": msg}], "usage": {"prompt_tokens": 100, "completion_tokens": 20}}


class FakeLLM:
    """Scripted OpenAI-compatible backend. `plan` is a list of responses for successive planning calls;
    classifier and verifier calls are answered from `classify` / `verify`."""

    def __init__(self, plan, classify=None, verify=None):
        self.plan = list(plan)
        self.classify = classify or {"in_scope": True, "requires_policy": True, "intent": "test", "injection": False}
        self.verify = verify or {"supported": True, "unsupported_claims": []}
        self.calls: list[tuple[str, dict]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        provider = request.url.host
        self.calls.append((provider, body))
        text = body["messages"][0]["content"] or ""
        if "routing classifier" in text:
            out = self.classify if isinstance(self.classify, str) else json.dumps(self.classify)
            return httpx.Response(200, json=completion(out))
        if "check a support answer for grounding" in text:
            return httpx.Response(200, json=completion(json.dumps(self.verify)))
        step = self.plan.pop(0)
        return httpx.Response(200, json=step(body) if callable(step) else step)

    def client(self) -> LLMClient:
        from app.llm.client import Provider
        s = get_settings()
        return LLMClient(providers=[
            Provider("groq", "http://groq", "k", {"main": s.groq_model, "fast": s.groq_fast_model}),
            Provider("openrouter", "http://openrouter", "k", {"main": s.openrouter_model, "fast": s.openrouter_model}),
        ], transport=httpx.MockTransport(self.handler))
