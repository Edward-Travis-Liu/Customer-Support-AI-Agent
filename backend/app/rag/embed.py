"""Local embeddings with fastembed (ONNX, CPU). No API key, no per-call cost, deterministic results."""
import asyncio
import hashlib
import re
from functools import lru_cache

import numpy as np
from fastembed import TextEmbedding

from app.config import get_settings

# BGE models are trained with an instruction prefix on the *query* side only.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class HashEmbedding:
    """Offline stand-in (EMBED_MODEL=hash): feature-hashed unigrams+bigrams. Used by tests and CI, where
    downloading an ONNX model is not possible. Not for production retrieval quality."""

    def embed(self, texts):
        dim = get_settings().embed_dim
        for text in texts:
            words = re.findall(r"[a-z0-9]+", text.lower())
            vec = np.zeros(dim, dtype=np.float32)
            for tok in words + [f"{a} {b}" for a, b in zip(words, words[1:])]:
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                vec[h % dim] += 1.0 if (h >> 64) & 1 else -1.0
            norm = np.linalg.norm(vec)
            yield vec / norm if norm else vec


@lru_cache
def _model():
    name = get_settings().embed_model
    return HashEmbedding() if name == "hash" else TextEmbedding(name)


def embed_passages(texts: list[str]) -> list[np.ndarray]:
    return list(_model().embed(texts))


def embed_query_sync(text: str) -> np.ndarray:
    prefix = QUERY_PREFIX if "bge" in get_settings().embed_model.lower() else ""
    return next(iter(_model().embed([prefix + text])))


async def embed_query(text: str) -> np.ndarray:
    return await asyncio.to_thread(embed_query_sync, text)


def warmup():
    embed_query_sync("warmup")
