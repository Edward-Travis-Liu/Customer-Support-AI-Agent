"""LLM access with timeouts, retries, provider failover and circuit breakers.

Both providers expose an OpenAI-compatible /chat/completions endpoint, so one small client covers both and
switching providers is a config change, not a code change.

Failure policy (per call):
  1. Each attempt has a hard timeout (LLM_TIMEOUT_S).
  2. 429 / 5xx / timeout are retryable: exponential backoff with jitter, honouring Retry-After (capped).
  3. After LLM_MAX_RETRIES on one provider, fail over to the next provider in the chain.
  4. A provider that fails BREAKER_THRESHOLD calls in a row is skipped for BREAKER_COOLDOWN_S
     (circuit breaker), so a dead provider does not add its full retry latency to every request.
  5. 4xx other than 429 (bad request, auth) is not retried on the same provider.
If every provider fails, LLMUnavailable is raised and the agent degrades gracefully (see agent/loop.py).
"""
from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass, field

import httpx

from app import chaos
from app.config import get_settings
from app.llm.pricing import estimate_cost


class LLMError(Exception):
    retryable = False


class RateLimited(LLMError):
    retryable = True

    def __init__(self, msg: str, retry_after: float | None = None):
        super().__init__(msg)
        self.retry_after = retry_after


class LLMTimeout(LLMError):
    retryable = True


class ProviderError(LLMError):
    retryable = True


class BadRequest(LLMError):
    retryable = False


class LLMUnavailable(Exception):
    def __init__(self, attempts: list[dict]):
        super().__init__("all LLM providers failed")
        self.attempts = attempts


@dataclass
class Provider:
    name: str
    base_url: str
    api_key: str
    models: dict[str, str]          # purpose -> model id ("main", "fast")
    failures: int = 0
    open_until: float = 0.0

    @property
    def configured(self) -> bool:
        return bool(self.api_key)


@dataclass
class LLMResult:
    content: str | None
    tool_calls: list[dict]
    provider: str
    model: str
    tokens_in: int
    tokens_out: int
    latency_ms: int
    attempts: list[dict] = field(default_factory=list)

    @property
    def cost_usd(self) -> float:
        return estimate_cost(self.model, self.tokens_in, self.tokens_out)

    @property
    def fell_back(self) -> bool:
        return any(a["status"] != "ok" for a in self.attempts)


class LLMClient:
    def __init__(self, providers: list[Provider] | None = None, transport: httpx.AsyncBaseTransport | None = None):
        s = get_settings()
        self.settings = s
        self.providers = providers or [
            Provider("groq", s.groq_base_url, s.groq_api_key, {"main": s.groq_model, "fast": s.groq_fast_model}),
            Provider("gemini", s.gemini_base_url, s.gemini_api_key, {"main": s.gemini_model, "fast": s.gemini_model}),
        ]
        self.http = httpx.AsyncClient(transport=transport, timeout=None)

    async def chat(self, messages: list[dict], *, purpose: str = "main", tools: list[dict] | None = None,
                   json_mode: bool = False, temperature: float = 0.1, max_tokens: int = 700) -> LLMResult:
        attempts: list[dict] = []
        chain = [p for p in self.providers if p.configured]
        if not chain:
            raise LLMUnavailable([{"provider": "-", "status": "error", "error": "no LLM provider configured"}])
        for provider in chain:
            if provider.open_until > time.monotonic():
                attempts.append({"provider": provider.name, "status": "skipped", "error": "circuit open"})
                continue
            for attempt in range(self.settings.llm_max_retries + 1):
                started = time.perf_counter()
                try:
                    result = await self._call(provider, provider.models[purpose], messages, tools, json_mode,
                                              temperature, max_tokens)
                    provider.failures = 0
                    attempts.append({"provider": provider.name, "status": "ok",
                                     "latency_ms": int((time.perf_counter() - started) * 1000)})
                    result.attempts = attempts
                    return result
                except LLMError as e:
                    attempts.append({"provider": provider.name, "status": type(e).__name__, "error": str(e)[:200],
                                     "latency_ms": int((time.perf_counter() - started) * 1000)})
                    provider.failures += 1
                    if provider.failures >= self.settings.breaker_threshold:
                        provider.open_until = time.monotonic() + self.settings.breaker_cooldown_s
                    if not e.retryable or attempt == self.settings.llm_max_retries or provider.open_until > time.monotonic():
                        break
                    delay = min(getattr(e, "retry_after", None) or (0.5 * 2 ** attempt), 4.0)
                    await asyncio.sleep(delay + random.uniform(0, 0.25))
        raise LLMUnavailable(attempts)

    async def _call(self, provider: Provider, model: str, messages, tools, json_mode, temperature, max_tokens) -> LLMResult:
        chaos.maybe_fail_llm(provider.name)   # fault injection for demos and tests; no-op unless enabled
        body: dict = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        started = time.perf_counter()
        try:
            resp = await asyncio.wait_for(
                self.http.post(f"{provider.base_url}/chat/completions", json=body,
                               headers={"Authorization": f"Bearer {provider.api_key}"}),
                timeout=self.settings.llm_timeout_s,
            )
        except (asyncio.TimeoutError, httpx.TimeoutException) as e:
            raise LLMTimeout(f"{provider.name} timed out after {self.settings.llm_timeout_s}s") from e
        except httpx.HTTPError as e:
            raise ProviderError(f"{provider.name} network error: {e}") from e
        if resp.status_code == 429:
            ra = resp.headers.get("retry-after")
            raise RateLimited(f"{provider.name} rate limited", float(ra) if ra and ra.replace(".", "").isdigit() else None)
        if resp.status_code >= 500:
            raise ProviderError(f"{provider.name} HTTP {resp.status_code}")
        if resp.status_code >= 400:
            raise BadRequest(f"{provider.name} HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        msg = data["choices"][0]["message"]
        usage = data.get("usage") or {}
        tool_calls = []
        for tc in msg.get("tool_calls") or []:
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {"_invalid_json": tc["function"].get("arguments")}
            tool_calls.append({"id": tc.get("id") or f"call_{len(tool_calls)}", "name": tc["function"]["name"], "args": args})
        return LLMResult(
            content=msg.get("content"), tool_calls=tool_calls, provider=provider.name, model=model,
            tokens_in=usage.get("prompt_tokens", 0), tokens_out=usage.get("completion_tokens", 0),
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    async def transcribe(self, audio: bytes, filename: str, content_type: str) -> str:
        """Speech-to-text via Groq's hosted Whisper (free tier)."""
        s = self.settings
        if not s.groq_api_key:
            raise LLMUnavailable([{"provider": "groq", "status": "error", "error": "GROQ_API_KEY not set"}])
        resp = await self.http.post(
            f"{s.groq_base_url}/audio/transcriptions",
            headers={"Authorization": f"Bearer {s.groq_api_key}"},
            files={"file": (filename, audio, content_type)},
            data={"model": s.groq_stt_model, "language": "en", "response_format": "json", "temperature": "0"},
            timeout=30,
        )
        if resp.status_code >= 400:
            raise ProviderError(f"transcription failed: HTTP {resp.status_code} {resp.text[:200]}")
        return resp.json().get("text", "").strip()


_client: LLMClient | None = None


def get_llm() -> LLMClient:
    global _client
    if _client is None:
        _client = LLMClient()
    return _client
