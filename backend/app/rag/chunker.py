"""Structure-aware chunking for markdown policy documents.

Design (see README "Chunking"):
  * Split on the heading hierarchy first: a policy section is the natural unit of meaning, and a
    customer question almost always maps to one section ("Pro annual refunds").
  * Each chunk carries a breadcrumb ("Refund Policy > Pro annual subscriptions") that is embedded
    together with the text, so a chunk that says "within 30 days" still knows *what* is within 30 days.
  * Sections longer than `max_tokens` are packed paragraph-by-paragraph (then sentence-by-sentence)
    with a small sentence overlap. Policy sections here are short, so this rarely triggers.
  * Tier metadata comes from front matter and can be narrowed per section with `{tiers=pro}` in the
    heading. Retrieval filters on it, so a Pro customer never gets the Enterprise refund rule.

`fixed_chunks` is the naive baseline (sliding window over the raw text) used by evals/retrieval_eval.py.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*(\{tiers=([a-z,\s]+)\})?\s*$")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def count_tokens(text: str) -> int:
    """Cheap, model-agnostic token estimate (~0.75 words per token). Good enough for sizing chunks."""
    return max(1, round(len(text.split()) / 0.75))


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


@dataclass
class Chunk:
    cite_id: str               # stable id shown to the model and used in citations, e.g. refund-policy#pro-annual-subscriptions
    doc_id: str
    title: str
    section: str
    breadcrumb: str
    content: str
    tiers: list[str]
    doc_type: str
    effective_date: str | None
    token_count: int = field(init=False)

    def __post_init__(self):
        self.token_count = count_tokens(self.content)

    @property
    def embed_text(self) -> str:
        return f"{self.breadcrumb}\n{self.content}"


@dataclass
class Document:
    meta: dict
    body: str

    @property
    def doc_id(self) -> str:
        return self.meta["doc_id"]


def load_document(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, re.S)
    if not match:
        raise ValueError(f"{path} is missing YAML front matter")
    meta = yaml.safe_load(match.group(1))
    meta.setdefault("doc_id", path.stem)
    meta["effective_date"] = str(meta.get("effective_date")) if meta.get("effective_date") else None
    return Document(meta=meta, body=match.group(2).strip())


def _split_sections(doc: Document):
    """Yield (heading_path, section_tiers, text) for every heading-delimited section."""
    path: list[tuple[int, str]] = []
    tiers = list(doc.meta["tiers"])
    buf: list[str] = []

    def flush():
        text = "\n".join(buf).strip()
        if text:
            yield [h for _, h in path], tiers, text

    for line in doc.body.splitlines():
        m = HEADING_RE.match(line)
        if m:
            yield from flush()
            buf = []
            level, heading = len(m.group(1)), m.group(2)
            path = [(lvl, h) for lvl, h in path if lvl < level] + [(level, heading)]
            tiers = [t.strip() for t in m.group(4).split(",")] if m.group(4) else list(doc.meta["tiers"])
        else:
            buf.append(line)
    yield from flush()


def _pack(units: list[str], max_tokens: int, overlap_tokens: int) -> list[str]:
    """Greedily pack text units into windows of <= max_tokens, carrying a tail overlap between windows."""
    windows, current = [], []
    for unit in units:
        if current and count_tokens(" ".join(current + [unit])) > max_tokens:
            windows.append(" ".join(current))
            tail: list[str] = []
            for prev in reversed(current):
                if count_tokens(" ".join([prev] + tail)) > overlap_tokens:
                    break
                tail.insert(0, prev)
            current = tail
        current.append(unit)
    if current:
        windows.append(" ".join(current))
    return windows


def heading_chunks(doc: Document, max_tokens: int = 400, overlap_tokens: int = 60) -> list[Chunk]:
    chunks: list[Chunk] = []
    title = doc.meta["title"]
    for heading_path, tiers, text in _split_sections(doc):
        section = heading_path[-1] if heading_path else title
        breadcrumb = " > ".join([title] + [h for h in heading_path if h != title])
        base_id = f"{doc.doc_id}#{slugify(section) if section != title else 'overview'}"
        if count_tokens(text) <= max_tokens:
            pieces = [text]
        else:
            units = [p.strip() for p in text.split("\n\n") if p.strip()]
            units = [s for u in units for s in (SENTENCE_RE.split(u) if count_tokens(u) > max_tokens else [u])]
            pieces = _pack(units, max_tokens, overlap_tokens)
        for i, piece in enumerate(pieces):
            chunks.append(Chunk(
                cite_id=base_id if len(pieces) == 1 else f"{base_id}-{i + 1}",
                doc_id=doc.doc_id, title=title, section=section, breadcrumb=breadcrumb,
                content=piece, tiers=tiers, doc_type=doc.meta["doc_type"],
                effective_date=doc.meta["effective_date"],
            ))
    return chunks


def fixed_chunks(doc: Document, max_tokens: int = 120, overlap_tokens: int = 20) -> list[Chunk]:
    """Baseline: fixed-size word windows over the raw body, structure and section tiers ignored."""
    words = doc.body.split()
    size = int(max_tokens * 0.75)
    step = max(1, size - int(overlap_tokens * 0.75))
    chunks = []
    for i, start in enumerate(range(0, max(len(words) - size + step, 1), step)):
        piece = " ".join(words[start:start + size])
        chunks.append(Chunk(
            cite_id=f"{doc.doc_id}@{i}", doc_id=doc.doc_id, title=doc.meta["title"],
            section=f"window {i}", breadcrumb=doc.meta["title"], content=piece,
            tiers=list(doc.meta["tiers"]), doc_type=doc.meta["doc_type"],
            effective_date=doc.meta["effective_date"],
        ))
    return chunks


def chunk_corpus(directory: Path, strategy: str = "heading", **kwargs) -> list[Chunk]:
    fn = heading_chunks if strategy == "heading" else fixed_chunks
    out: list[Chunk] = []
    for path in sorted(directory.glob("*.md")):
        out.extend(fn(load_document(path), **kwargs))
    return out
