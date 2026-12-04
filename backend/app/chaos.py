"""Fault injection, so failure handling can be demonstrated and tested on demand.

Modes are set per session from the UI's "chaos" panel (or tests) and read through a ContextVar, so a
failure injected for one session never leaks into another concurrent request.

  llm_primary_down : the primary provider (groq) returns 429 -> retries, then failover to gemini
  llm_timeout      : the primary provider times out          -> same path, slower
  llm_all_down     : every provider fails                    -> graceful degraded reply + ticket
  tool_flaky       : first attempt of every tool call fails  -> automatic retry succeeds
  tool_down        : every tool call fails                   -> agent explains, offers escalation
"""
from __future__ import annotations

import contextvars

MODES = ["llm_primary_down", "llm_timeout", "llm_all_down", "tool_flaky", "tool_down"]

_active: contextvars.ContextVar[frozenset[str]] = contextvars.ContextVar("chaos", default=frozenset())


def activate(modes: list[str] | None):
    _active.set(frozenset(m for m in (modes or []) if m in MODES))


def enabled(mode: str) -> bool:
    return mode in _active.get()


def maybe_fail_llm(provider: str):
    from app.llm.client import LLMTimeout, RateLimited
    if enabled("llm_all_down"):
        raise RateLimited(f"[chaos] {provider} unavailable")
    if provider == "groq" and enabled("llm_primary_down"):
        raise RateLimited("[chaos] groq rate limited")
    if provider == "groq" and enabled("llm_timeout"):
        raise LLMTimeout("[chaos] groq timed out")


class ToolFailure(Exception):
    pass


def maybe_fail_tool(name: str, attempt: int):
    if enabled("tool_down"):
        raise ToolFailure(f"[chaos] {name} backend unavailable")
    if enabled("tool_flaky") and attempt == 0:
        raise ToolFailure(f"[chaos] {name} transient error")
