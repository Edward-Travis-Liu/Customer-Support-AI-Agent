"""Postgres access: pgvector chunks, sessions, messages and run traces live in one database."""
import logging
from contextlib import asynccontextmanager

from pgvector.psycopg import register_vector_async
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.config import get_settings

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id             TEXT PRIMARY KEY,
    strategy       TEXT NOT NULL,
    doc_id         TEXT NOT NULL,
    title          TEXT NOT NULL,
    section        TEXT NOT NULL,
    breadcrumb     TEXT NOT NULL,
    content        TEXT NOT NULL,
    tiers          TEXT[] NOT NULL,
    doc_type       TEXT NOT NULL,
    effective_date DATE,
    token_count    INT NOT NULL,
    embedding      VECTOR({dim}) NOT NULL,
    tsv            TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', breadcrumb || ' ' || content)) STORED
);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS chunks_strategy_idx ON chunks (strategy);

CREATE TABLE IF NOT EXISTS sessions (
    id         TEXT PRIMARY KEY,
    state      JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS messages (
    id         BIGSERIAL PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role       TEXT NOT NULL,
    content    TEXT NOT NULL,
    mode       TEXT NOT NULL DEFAULT 'chat',
    meta       JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS messages_session_idx ON messages (session_id, id);

CREATE TABLE IF NOT EXISTS runs (
    id           TEXT PRIMARY KEY,
    session_id   TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    user_message TEXT NOT NULL,
    mode         TEXT NOT NULL,
    outcome      TEXT,
    spans        JSONB NOT NULL DEFAULT '[]'::jsonb,
    totals       JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS runs_session_idx ON runs (session_id, created_at);

-- Escalation tickets outlive sessions: a customer who got a ticket during an outage can come back later, in a
-- new session, and ask about it. Not tied to sessions(id) on purpose.
CREATE TABLE IF NOT EXISTS tickets (
    id             TEXT PRIMARY KEY,
    customer_id    TEXT,
    email          TEXT,
    reason         TEXT NOT NULL,
    summary        TEXT NOT NULL,
    pending_action JSONB,
    status         TEXT NOT NULL DEFAULT 'open',
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS tickets_customer_idx ON tickets (customer_id, created_at);
-- Snapshot of the conversation when the ticket was opened, so a later session can recall what was discussed.
ALTER TABLE tickets ADD COLUMN IF NOT EXISTS transcript JSONB;

-- Append-only audit log of executed account actions (refunds, plan changes, cancellations, reactivations,
-- sales handoffs). The demo accounts themselves stay per-session in memory, so testers always start clean;
-- this table is the durable record of what the agent actually did.
CREATE TABLE IF NOT EXISTS action_log (
    id           BIGSERIAL PRIMARY KEY,
    confirmation TEXT NOT NULL,
    customer_id  TEXT NOT NULL,
    email        TEXT,
    action       TEXT NOT NULL,
    details      TEXT NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS action_log_customer_idx ON action_log (customer_id, created_at);
"""

log = logging.getLogger("support_agent.db")
_pool: AsyncConnectionPool | None = None


async def _configure(conn):
    await register_vector_async(conn)


async def init_pool() -> AsyncConnectionPool:
    global _pool
    if _pool is None:
        s = get_settings()
        # Create the extension before the pool registers the vector type on each connection.
        import psycopg
        async with await psycopg.AsyncConnection.connect(s.database_url, autocommit=True) as conn:
            await conn.execute(SCHEMA.format(dim=s.embed_dim))
        _pool = AsyncConnectionPool(
            s.database_url, min_size=1, max_size=5, open=False, configure=_configure,
            # Serverless Postgres (Neon) closes idle SSL connections. Check each connection before handing
            # it out, recycle idle ones early, and use TCP keepalives so dead sockets are detected.
            check=AsyncConnectionPool.check_connection,
            max_idle=s.db_max_idle_s, max_lifetime=15 * 60, reconnect_timeout=30,
            kwargs={"row_factory": dict_row, "autocommit": True, "keepalives": 1,
                    "keepalives_idle": 30, "keepalives_interval": 10, "keepalives_count": 3},
        )
        await _pool.open()
    return _pool


async def close_pool():
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


@asynccontextmanager
async def connection():
    """Yield a pooled connection. If the server dropped the connection between the health check and the
    first statement (rare), the error surfaces here; callers in this app are short and idempotent, so the
    pool's check= on the next checkout is enough and we do not retry statements blindly."""
    pool = await init_pool()
    async with pool.connection() as conn:
        yield conn


async def fetch(sql: str, params=None, *, one: bool = False, retries: int = 1):
    """Run a read query, retrying once on a dropped connection (OperationalError)."""
    import psycopg
    for attempt in range(retries + 1):
        try:
            async with connection() as conn:
                cur = await conn.execute(sql, params)
                return await (cur.fetchone() if one else cur.fetchall())
        except psycopg.OperationalError:
            if attempt == retries:
                raise
            log.warning("database connection dropped, retrying once")
