"""Retrieval evaluation: heading-aware chunks vs fixed-size baseline, plus threshold calibration.

    python -m app.rag.ingest --strategy all
    python -m evals.retrieval_eval

A hit is relevant if its text contains the gold answer phrase, which works for both chunking strategies.
Metrics: hit@1, hit@k, MRR. The second table compares the best cosine similarity for answerable vs
unanswerable questions; RETRIEVAL_MIN_SIMILARITY should sit between the two distributions.
"""
import asyncio
import json
import statistics
from pathlib import Path

from app.config import get_settings
from app.db import close_pool
from app.rag.retriever import search

HERE = Path(__file__).parent


def load(name):
    return [json.loads(line) for line in (HERE / name).read_text().splitlines() if line.strip()]


async def evaluate(strategy: str, questions: list[dict], k: int):
    hit1 = hitk = rr = 0.0
    sims = []
    for item in questions:
        res = await search(item["q"], tiers=item.get("tiers"), k=k, strategy=strategy)
        sims.append(res.top_similarity)
        rank = next((i + 1 for i, h in enumerate(res.hits)
                     if item["contains"].lower() in " ".join(h.content.split()).lower()), None)
        if rank:
            hit1 += rank == 1
            hitk += 1
            rr += 1 / rank
    n = len(questions)
    return {"hit@1": hit1 / n, f"hit@{k}": hitk / n, "mrr": rr / n, "sims": sims}


async def main():
    k = get_settings().retrieval_k
    answerable, unanswerable = load("retrieval_questions.jsonl"), load("unanswerable_questions.jsonl")
    print(f"{len(answerable)} answerable questions, k={k}\n")
    print(f"{'strategy':<10} {'hit@1':>7} {'hit@'+str(k):>7} {'MRR':>7}")
    for strategy in ("heading", "fixed"):
        m = await evaluate(strategy, answerable, k)
        print(f"{strategy:<10} {m['hit@1']:>7.2f} {m['hit@'+str(k)]:>7.2f} {m['mrr']:>7.2f}")

    ans = (await evaluate("heading", answerable, k))["sims"]
    un = []
    for item in unanswerable:
        un.append((await search(item["q"], k=k, strategy="heading")).top_similarity)
    print("\nTop-1 cosine similarity (heading strategy)")
    print(f"  answerable:   min {min(ans):.3f}  median {statistics.median(ans):.3f}")
    print(f"  unanswerable: max {max(un):.3f}  median {statistics.median(un):.3f}")
    print(f"  current RETRIEVAL_MIN_SIMILARITY = {get_settings().retrieval_min_similarity}")
    if max(un) < min(ans):
        print(f"  clean separation: any threshold in ({max(un):.3f}, {min(ans):.3f}) works")
    else:
        print("  distributions overlap: the similarity gate alone cannot separate them, which is why the "
              "grounding verifier exists as a second check")
    await close_pool()


if __name__ == "__main__":
    asyncio.run(main())
