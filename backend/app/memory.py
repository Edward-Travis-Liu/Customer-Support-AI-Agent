"""Session memory in Postgres. Chat and voice write to the same session, so context carries across modes."""
from __future__ import annotations

import json

from psycopg.types.json import Jsonb

from app.agent.state import SessionState
from app.config import get_settings
from app.db import connection


async def load_session(session_id: str) -> SessionState:
    async with connection() as conn:
        await conn.execute("INSERT INTO sessions (id) VALUES (%s) ON CONFLICT (id) DO NOTHING", (session_id,))
        row = await (await conn.execute("SELECT state FROM sessions WHERE id = %s", (session_id,))).fetchone()
    return SessionState.from_json(row["state"])


async def save_session(session_id: str, state: SessionState):
    async with connection() as conn:
        await conn.execute("UPDATE sessions SET state = %s, updated_at = now() WHERE id = %s",
                           (Jsonb(state.to_json()), session_id))


async def add_message(session_id: str, role: str, content: str, mode: str, meta: dict | None = None) -> int:
    async with connection() as conn:
        row = await (await conn.execute(
            "INSERT INTO messages (session_id, role, content, mode, meta) VALUES (%s,%s,%s,%s,%s) RETURNING id",
            (session_id, role, content, mode, Jsonb(meta or {})))).fetchone()
    return row["id"]


async def history(session_id: str, limit: int | None = None) -> list[dict]:
    """Recent user/assistant turns for the prompt. Tool calls are not replayed: their durable outcomes
    already live in SessionState, which keeps the prompt short and avoids stale tool results."""
    limit = limit or get_settings().history_messages
    async with connection() as conn:
        rows = await (await conn.execute(
            "SELECT role, content, mode, meta, created_at FROM messages WHERE session_id = %s ORDER BY id DESC LIMIT %s",
            (session_id, limit))).fetchall()
    return [dict(r) for r in reversed(rows)]


async def mark_interrupted(session_id: str, run_id: str, spoken_text: str) -> bool:
    """Barge-in: keep only what the customer actually heard, so the next turn's context matches reality."""
    async with connection() as conn:
        row = await (await conn.execute(
            "SELECT id, content, meta FROM messages WHERE session_id = %s AND role = 'assistant' "
            "AND meta->>'run_id' = %s", (session_id, run_id))).fetchone()
        if not row:
            return False
        meta = {**row["meta"], "interrupted": True, "full_text": row["content"]}
        heard = spoken_text.strip()
        content = f"{heard} [interrupted by customer]" if heard else "[interrupted by customer before speaking]"
        await conn.execute("UPDATE messages SET content = %s, meta = %s WHERE id = %s", (content, Jsonb(meta), row["id"]))
    return True


async def save_run(run_id: str, session_id: str, user_message: str, mode: str, outcome: str, spans: list, totals: dict):
    async with connection() as conn:
        await conn.execute(
            "INSERT INTO runs (id, session_id, user_message, mode, outcome, spans, totals) VALUES (%s,%s,%s,%s,%s,%s,%s) "
            "ON CONFLICT (id) DO UPDATE SET outcome = EXCLUDED.outcome, spans = EXCLUDED.spans, totals = EXCLUDED.totals",
            (run_id, session_id, user_message, mode, outcome, Jsonb(json.loads(json.dumps(spans, default=str))), Jsonb(totals)))


async def runs(session_id: str, limit: int = 20) -> list[dict]:
    async with connection() as conn:
        rows = await (await conn.execute(
            "SELECT id, user_message, mode, outcome, spans, totals, created_at FROM runs WHERE session_id = %s "
            "ORDER BY created_at DESC LIMIT %s", (session_id, limit))).fetchall()
    return [dict(r) for r in rows]
