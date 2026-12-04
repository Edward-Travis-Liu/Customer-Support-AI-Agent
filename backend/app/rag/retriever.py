"""Hybrid retrieval: pgvector cosine search + Postgres full-text search, fused with Reciprocal Rank Fusion.

Why hybrid: policy questions mix semantic phrasing ("can I get my money back") with exact terms that
dense embeddings blur ("SCIM", "net-30", "2FA"). RRF needs no score calibration between the two lists.

Why a separate similarity score: RRF scores are rank-based and not comparable across queries, so the
*confidence gate* uses the raw cosine similarity of the best chunk instead.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.config import get_settings
from app.db import connection
from app.rag.embed import embed_query

RRF_K = 60
CANDIDATES = 20

SQL = """
WITH q AS (
    SELECT to_tsquery('english', replace(plainto_tsquery('english', %(text)s)::text, '&', '|')) AS tsq
),
vec AS (
    SELECT id, row_number() OVER (ORDER BY embedding <=> %(vec)s) AS rnk
    FROM chunks
    WHERE strategy = %(strategy)s AND (%(tiers)s::text[] IS NULL OR tiers && %(tiers)s::text[])
    ORDER BY embedding <=> %(vec)s
    LIMIT %(cand)s
),
kw AS (
    SELECT c.id, row_number() OVER (ORDER BY ts_rank_cd(c.tsv, q.tsq) DESC) AS rnk
    FROM chunks c, q
    WHERE c.strategy = %(strategy)s AND (%(tiers)s::text[] IS NULL OR c.tiers && %(tiers)s::text[])
      AND c.tsv @@ q.tsq
    ORDER BY ts_rank_cd(c.tsv, q.tsq) DESC
    LIMIT %(cand)s
)
SELECT c.id, c.doc_id, c.title, c.section, c.breadcrumb, c.content, c.tiers, c.doc_type,
       c.effective_date::text AS effective_date,
       1 - (c.embedding <=> %(vec)s) AS similarity,
       vec.rnk AS vector_rank, kw.rnk AS keyword_rank,
       COALESCE(1.0 / (%(rrf_k)s + vec.rnk), 0) + COALESCE(1.0 / (%(rrf_k)s + kw.rnk), 0) AS rrf
FROM chunks c
LEFT JOIN vec ON vec.id = c.id
LEFT JOIN kw  ON kw.id  = c.id
WHERE vec.id IS NOT NULL OR kw.id IS NOT NULL
ORDER BY rrf DESC
LIMIT %(k)s
"""


@dataclass
class Hit:
    cite_id: str
    doc_id: str
    title: str
    breadcrumb: str
    content: str
    tiers: list[str]
    similarity: float
    rrf: float
    vector_rank: int | None
    keyword_rank: int | None

    def for_prompt(self) -> dict:
        return {"id": self.cite_id, "source": self.breadcrumb, "applies_to_tiers": self.tiers, "text": self.content}


@dataclass
class RetrievalResult:
    hits: list[Hit]
    top_similarity: float
    confident: bool


async def search(text: str, tiers: list[str] | None = None, k: int | None = None,
                 strategy: str | None = None) -> RetrievalResult:
    s = get_settings()
    vec = await embed_query(text)
    async with connection() as conn:
        rows = await (await conn.execute(SQL, {
            "text": text, "vec": vec, "tiers": tiers, "strategy": strategy or s.chunk_strategy,
            "cand": CANDIDATES, "rrf_k": RRF_K, "k": k or s.retrieval_k,
        })).fetchall()
    hits = [Hit(cite_id=r["id"].split(":", 1)[1], doc_id=r["doc_id"], title=r["title"], breadcrumb=r["breadcrumb"],
                content=r["content"], tiers=r["tiers"], similarity=float(r["similarity"]), rrf=float(r["rrf"]),
                vector_rank=r["vector_rank"], keyword_rank=r["keyword_rank"]) for r in rows]
    top = max((h.similarity for h in hits), default=0.0)
    return RetrievalResult(hits=hits, top_similarity=top, confident=top >= s.retrieval_min_similarity)
