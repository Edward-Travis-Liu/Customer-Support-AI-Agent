"""Failover chain: per-model targets, Retry-After, accurate attempt records."""
import json

import httpx
import pytest

from app.llm.client import LLMClient, Provider
from tests.conftest import completion

pytestmark = pytest.mark.asyncio(loop_scope="session")


def groq_only(handler):
    return LLMClient(providers=[
        Provider("groq", "http://groq", "k", {"main": "big", "fast": "small"}),
        Provider("openrouter", "http://openrouter", "", {"main": "o", "fast": "o"}),   # not configured
    ], transport=httpx.MockTransport(handler))


async def test_rate_limited_main_model_falls_back_to_fast_model_immediately():
    seen = []

    def handler(req):
        model = json.loads(req.content)["model"]
        seen.append(model)
        if model == "big":
            return httpx.Response(429, headers={"retry-after": "7"}, json={"error": "rate limit"})
        return httpx.Response(200, json=completion("hi"))

    result = await groq_only(handler).chat([{"role": "user", "content": "x"}])
    assert seen == ["big", "small"]                       # no sleeping/retrying on the refused model first
    assert result.model == "small" and result.fell_back
    assert [(a["model"], a["status"]) for a in result.attempts] == [("big", "RateLimited"), ("small", "ok")]


async def test_all_targets_rate_limited_backs_off_and_retries(monkeypatch):
    calls, sleeps = [], []

    async def fake_sleep(s):
        sleeps.append(s)
    monkeypatch.setattr("app.llm.client.asyncio.sleep", fake_sleep)

    def handler(req):
        calls.append(json.loads(req.content)["model"])
        if len(calls) <= 2:
            return httpx.Response(429, headers={"x-ratelimit-reset-tokens": "1.5s"}, json={})
        return httpx.Response(200, json=completion("ok"))

    result = await groq_only(handler).chat([{"role": "user", "content": "x"}])
    assert calls == ["big", "small", "big"] and result.model == "big"
    assert 1.5 <= sleeps[0] <= 1.8                         # honoured the reset header


async def test_non_retryable_error_drops_target():
    calls = []

    def handler(req):
        model = json.loads(req.content)["model"]
        calls.append(model)
        return httpx.Response(404, json={"error": "model not found"}) if model == "big" else httpx.Response(200, json=completion("ok"))

    client = groq_only(handler)
    await client.chat([{"role": "user", "content": "x"}])
    assert calls == ["big", "small"]


async def test_openrouter_is_last_resort_after_both_groq_models():
    seen = []

    def handler(req):
        model = json.loads(req.content)["model"]
        seen.append(model)
        if model in ("big", "small"):
            return httpx.Response(429, json={"error": "rate limit"})
        return httpx.Response(200, json=completion("hi"))

    client = LLMClient(providers=[
        Provider("groq", "http://groq", "k", {"main": "big", "fast": "small"}),
        Provider("openrouter", "http://openrouter", "k", {"main": "openrouter/free", "fast": "openrouter/free"}),
    ], transport=httpx.MockTransport(handler))
    result = await client.chat([{"role": "user", "content": "x"}])
    assert seen == ["big", "small", "openrouter/free"] and result.provider == "openrouter"
