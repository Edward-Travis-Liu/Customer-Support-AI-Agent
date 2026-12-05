"""Fault injection, so failure handling can be demonstrated and tested on demand.

Modes are set per session from the UI's "chaos" panel (or tests) and read through a ContextVar, so a
failure injected for one session never leaks into another concurrent request.

  llm_primary_down : the primary model returns 429          -> failover to the next target (groq fast model, then openrouter if configured)
  llm_timeout      : the primary model times out            -> same path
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


def maybe_fail_llm(provider: str, primary: bool):
    """`primary` is the first target of the failover chain (e.g. groq's main model)."""
    from app.llm.client import LLMTimeout, RateLimited
    if enabled("llm_all_down"):
        raise RateLimited(f"[chaos] {provider} unavailable")
    if primary and enabled("llm_primary_down"):
        raise RateLimited(f"[chaos] {provider} primary model rate limited")
    if primary and enabled("llm_timeout"):
        raise LLMTimeout(f"[chaos] {provider} primary model timed out")


class ToolFailure(Exception):
    pass


def maybe_fail_tool(name: str, attempt: int):
    if enabled("tool_down"):
        raise ToolFailure(f"[chaos] {name} backend unavailable")
    if enabled("tool_flaky") and attempt == 0:
        raise ToolFailure(f"[chaos] {name} transient error")
