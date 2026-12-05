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
import logging
import random
import re
import time
from dataclasses import dataclass, field

import httpx

from app import chaos
from app.config import get_settings
from app.llm.pricing import estimate_cost

log = logging.getLogger("support_agent.llm")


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


def _retry_after(headers) -> float | None:
    """Seconds to wait from Retry-After, else Groq's x-ratelimit-reset-* headers (e.g. "2.5s", "1m3.2s")."""
    for name in ("retry-after", "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"):
        raw = headers.get(name)
        if not raw:
            continue
        try:
            return float(raw)
        except ValueError:
            m = re.fullmatch(r"(?:(\d+)m)?([\d.]+)(ms|s)", raw.strip())
            if m:
                secs = float(m.group(2)) / (1000 if m.group(3) == "ms" else 1)
                return secs + 60 * int(m.group(1) or 0)
    return None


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
    extra_body: dict = field(default_factory=dict)   # provider-specific request fields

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
            Provider("groq", s.groq_base_url, s.groq_api_key, {"main": s.groq_model, "fast": s.groq_fast_model},
                     {"reasoning_effort": s.groq_reasoning_effort} if s.groq_reasoning_effort else {}),
            Provider("openrouter", s.openrouter_base_url, s.openrouter_api_key,
                     {"main": s.openrouter_model, "fast": s.openrouter_model}),
        ]
        self.http = httpx.AsyncClient(transport=transport, timeout=None)
        self.breakers: dict[str, tuple[int, float]] = {}   # "provider:model" -> (consecutive failures, open until)

    def targets(self, purpose: str) -> list[tuple[Provider, str]]:
        """Ordered (provider, model) failover chain for a purpose.

        Groq rate limits are per model, so the other Groq model is a real fallback with its own quota. OpenRouter's
        free tier is the last resort (small daily request cap, model quality varies), used only if configured:
          main: groq main -> groq fast (smaller, still tool-capable) -> openrouter free
          fast: groq fast -> groq main -> openrouter free
        """
        other = {"main": "fast", "fast": "main"}[purpose]
        chain: list[tuple[Provider, str]] = []
        for provider in self.providers:
            if not provider.configured:
                continue
            for model in (provider.models[purpose], provider.models.get(other)):
                if model and (provider, model) not in chain:
                    chain.append((provider, model))
        return chain

    def is_open(self, provider: Provider, model: str) -> bool:
        return self.breakers.get(f"{provider.name}:{model}", (0, 0.0))[1] > time.monotonic()

    def _record(self, provider: Provider, model: str, ok: bool):
        key = f"{provider.name}:{model}"
        failures, open_until = self.breakers.get(key, (0, 0.0))
        if ok:
            self.breakers[key] = (0, 0.0)
            return
        failures += 1
        if failures >= self.settings.breaker_threshold:
            open_until = time.monotonic() + self.settings.breaker_cooldown_s
            log.warning("circuit opened for %s for %.0fs", key, self.settings.breaker_cooldown_s)
        self.breakers[key] = (failures, open_until)

    async def chat(self, messages: list[dict], *, purpose: str = "main", tools: list[dict] | None = None,
                   json_mode: bool = False, temperature: float = 0.1, max_tokens: int = 1500) -> LLMResult:
        attempts: list[dict] = []
        targets = self.targets(purpose)
        live = list(targets)
        if not live:
            log.error("no LLM provider configured: set GROQ_API_KEY (and optionally OPENROUTER_API_KEY) in backend/.env")
            raise LLMUnavailable([{"provider": "-", "status": "error", "error": "no LLM provider configured"}])
        # Round-based failover: each round tries every healthy (provider, model) target once, in order, so a
        # 429 moves to the next target immediately instead of hammering the one that just refused. Targets
        # that failed with a retryable error (429, timeout, 5xx) are retried next round after a backoff that
        # honours Retry-After (capped). Non-retryable failures (400/401/404) drop the target for this call.
        for rnd in range(self.settings.llm_max_retries + 1):
            waits: list[float] = []
            # Half-open: if every remaining target's circuit is open, probe them anyway rather than declaring an
            # outage while a model might already have recovered (free-tier limits reset within a minute).
            probe = all(self.is_open(p, m) for p, m in live)
            for provider, model in list(live):
                if self.is_open(provider, model) and not probe:
                    attempts.append({"provider": provider.name, "model": model, "status": "skipped",
                                     "error": "circuit open"})
                    live.remove((provider, model))
                    continue
                started = time.perf_counter()
                try:
                    chaos.maybe_fail_llm(provider.name, primary=(provider, model) == targets[0])  # demo fault injection
                    result = await self._call(provider, model, messages, tools, json_mode, temperature, max_tokens)
                    self._record(provider, model, ok=True)
                    attempts.append({"provider": provider.name, "model": model, "status": "ok",
                                     "latency_ms": int((time.perf_counter() - started) * 1000)})
                    result.attempts = attempts
                    return result
                except LLMError as e:
                    if str(e).startswith("[chaos]"):
                        log.info("chaos: %s", e)
                    log.warning("LLM call failed: %s/%s round=%d %s: %s", provider.name, model, rnd + 1,
                                type(e).__name__, e)
                    attempts.append({"provider": provider.name, "model": model, "status": type(e).__name__,
                                     "error": str(e)[:300], "latency_ms": int((time.perf_counter() - started) * 1000)})
                    self._record(provider, model, ok=False)
                    if e.retryable:
                        waits.append(getattr(e, "retry_after", None) or 0.0)
                    else:
                        live.remove((provider, model))
            if not live or not waits or rnd == self.settings.llm_max_retries:
                break
            delay = min(max(max(waits), 0.75 * 2 ** rnd), self.settings.llm_max_backoff_s)
            log.info("all LLM targets busy, backing off %.1fs (round %d)", delay, rnd + 1)
            await asyncio.sleep(delay + random.uniform(0, 0.25))
        log.error("all LLM targets failed: %s", attempts)
        raise LLMUnavailable(attempts)

    async def _call(self, provider: Provider, model: str, messages, tools, json_mode, temperature, max_tokens) -> LLMResult:
        body: dict = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens,
                      **provider.extra_body}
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
            raise RateLimited(f"{provider.name}/{model} rate limited: {resp.text[:200]}", _retry_after(resp.headers))
        if resp.status_code >= 500:
            raise ProviderError(f"{provider.name} HTTP {resp.status_code}: {resp.text[:300]}")
        if resp.status_code >= 400 and "tool_use_failed" in resp.text:
            # The model emitted a malformed tool call: a sampling glitch, not a bad request. Retryable.
            raise ProviderError(f"{provider.name} HTTP {resp.status_code}: {resp.text[:300]}")
        if resp.status_code >= 400:
            raise BadRequest(f"{provider.name} HTTP {resp.status_code}: {resp.text[:300]}")
        try:
            data = resp.json()
            msg = data["choices"][0]["message"]
        except (ValueError, KeyError, IndexError) as e:
            raise ProviderError(f"{provider.name} returned an unexpected body: {resp.text[:300]}") from e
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
