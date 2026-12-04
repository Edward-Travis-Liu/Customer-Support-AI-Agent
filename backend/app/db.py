"""Postgres access: pgvector chunks, sessions, messages and run traces live in one database."""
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
"""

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
            kwargs={"row_factory": dict_row, "autocommit": True},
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
    pool = await init_pool()
    async with pool.connection() as conn:
        yield conn
