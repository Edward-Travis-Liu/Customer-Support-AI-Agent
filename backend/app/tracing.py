"""Per-run tracing. Every guard, LLM call, tool call and retrieval becomes a span with latency, tokens and
estimated cost. Spans are streamed to the UI as they finish and persisted with the run."""
from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any, Awaitable, Callable

Emit = Callable[[str, dict], Awaitable[None]]


def _truncate(value: Any, limit: int = 4000) -> Any:
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + f"... [{len(value) - limit} chars truncated]"
    if isinstance(value, list):
        return [_truncate(v, limit) for v in value]
    if isinstance(value, dict):
        return {k: _truncate(v, limit) for k, v in value.items()}
    return value


class Tracer:
    def __init__(self, run_id: str, emit: Emit):
        self.run_id = run_id
        self.emit = emit
        self.spans: list[dict] = []
        self.started = time.perf_counter()

    @asynccontextmanager
    async def span(self, name: str, kind: str, **attrs):
        span = {"id": f"{self.run_id}:{len(self.spans)}", "name": name, "kind": kind, "status": "ok",
                "start_ms": int((time.perf_counter() - self.started) * 1000), **attrs}
        t0 = time.perf_counter()
        try:
            yield span
        except Exception as e:
            span["status"] = "error"
            span["error"] = f"{type(e).__name__}: {e}"[:300]
            raise
        finally:
            span["latency_ms"] = int((time.perf_counter() - t0) * 1000)
            for key in ("prompt", "output", "input"):
                if key in span:
                    span[key] = _truncate(span[key])
            self.spans.append(span)
            await self.emit("trace", span)

    def record_llm(self, span: dict, result) -> None:
        span.update(provider=result.provider, model=result.model, tokens_in=result.tokens_in,
                    tokens_out=result.tokens_out, cost_usd=result.cost_usd, attempts=result.attempts)

    def totals(self) -> dict:
        llm = [s for s in self.spans if s["kind"] == "llm"]
        return {
            "wall_ms": int((time.perf_counter() - self.started) * 1000),
            "llm_calls": len(llm),
            "llm_ms": sum(s.get("latency_ms", 0) for s in llm),
            "tokens_in": sum(s.get("tokens_in", 0) for s in llm),
            "tokens_out": sum(s.get("tokens_out", 0) for s in llm),
            "cost_usd": round(sum(s.get("cost_usd", 0) for s in llm), 6),
            "tool_calls": sum(1 for s in self.spans if s["kind"] == "tool"),
        }
