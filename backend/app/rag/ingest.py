"""Ingest the policy corpus: chunk -> embed -> upsert into pgvector.

    python -m app.rag.ingest                 # default strategy from settings (heading)
    python -m app.rag.ingest --strategy all  # heading + fixed baseline (needed for evals)
"""
import argparse
import asyncio
from pathlib import Path

from app.config import BASE_DIR, get_settings
from app.db import close_pool, connection
from app.rag.chunker import chunk_corpus
from app.rag.embed import embed_passages

POLICY_DIR = BASE_DIR / "data" / "policies"


async def ingest(strategy: str, directory: Path = POLICY_DIR) -> int:
    s = get_settings()
    kwargs = {"max_tokens": s.chunk_max_tokens, "overlap_tokens": s.chunk_overlap_tokens} if strategy == "heading" else {}
    chunks = chunk_corpus(directory, strategy, **kwargs)
    vectors = embed_passages([c.embed_text for c in chunks])
    async with connection() as conn:
        async with conn.transaction():
            await conn.execute("DELETE FROM chunks WHERE strategy = %s", (strategy,))
            async with conn.cursor() as cur:
                await cur.executemany(
                    """INSERT INTO chunks (id, strategy, doc_id, title, section, breadcrumb, content, tiers,
                                           doc_type, effective_date, token_count, embedding)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                    [(f"{strategy}:{c.cite_id}", strategy, c.doc_id, c.title, c.section, c.breadcrumb, c.content,
                      c.tiers, c.doc_type, c.effective_date, c.token_count, v) for c, v in zip(chunks, vectors)],
                )
    return len(chunks)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", default=get_settings().chunk_strategy, choices=["heading", "fixed", "all"])
    args = parser.parse_args()
    for strategy in (["heading", "fixed"] if args.strategy == "all" else [args.strategy]):
        n = await ingest(strategy)
        print(f"ingested {n} chunks with strategy={strategy}")
    await close_pool()


if __name__ == "__main__":
    asyncio.run(main())
