"""Document Q&A helper used by agents (lightweight retrieval over extracted text).

Includes optional ChromaDB-backed retrieval when available; falls back to lexical scoring.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from utils.helpers import truncate_text

logger = logging.getLogger(__name__)


def split_text(text: str, chunk_size: int = 1200, overlap: int = 150) -> list[str]:
    """Simple character-based splitter with overlap."""
    text = text.strip()
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + chunk_size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == n:
            break
        start = max(0, end - overlap)
    return chunks


def score_chunk(query: str, chunk: str) -> int:
    """Very small lexical scorer for retrieval without extra dependencies."""
    q_tokens = {t for t in re.findall(r"[a-zA-Z0-9_]+", query.lower()) if len(t) > 2}
    if not q_tokens:
        return 0
    text_lower = chunk.lower()
    score = 0
    for token in q_tokens:
        score += text_lower.count(token)
    return score


def _retrieve_with_chroma(chunks: list[str], query: str, top_k: int = 4) -> list[str] | None:
    """Try ChromaDB ephemeral retrieval. Returns None if unavailable."""
    try:
        import chromadb  # type: ignore
        from chromadb.utils import embedding_functions  # type: ignore
    except Exception:
        return None
    try:
        # Use default embedding function if available; otherwise bail to lexical fallback.
        client = chromadb.EphemeralClient()
        ef = embedding_functions.DefaultEmbeddingFunction()
        collection = client.create_collection(name="omniagent_docs", embedding_function=ef)
        ids = [f"chunk-{i}" for i in range(len(chunks))]
        collection.add(documents=chunks, ids=ids)
        res = collection.query(query_texts=[query], n_results=min(top_k, len(chunks)))
        docs = (res.get("documents") or [[]])[0]
        return [d for d in docs if isinstance(d, str) and d.strip()] or None
    except Exception as exc:
        logger.debug("Chroma retrieval unavailable, falling back to lexical: %s", exc)
        return None


def retrieve_relevant_chunks(document_text: str, query: str, top_k: int = 4) -> list[str]:
    """Return top matching chunks from extracted document text."""
    chunks = split_text(document_text)
    if not chunks:
        return []

    chroma_top = _retrieve_with_chroma(chunks, query, top_k=top_k)
    if chroma_top:
        return chroma_top

    scored = [(score_chunk(query, c), i, c) for i, c in enumerate(chunks)]
    scored.sort(key=lambda x: (x[0], -x[1]), reverse=True)
    top = [c for s, _, c in scored[:top_k] if s > 0]
    # Fallback to first chunks when lexical match is weak (e.g., summarization requests).
    if not top:
        top = chunks[: min(top_k, len(chunks))]
    return top


def build_document_evidence(document_text: str, query: str, top_k: int = 4) -> str:
    """Build a compact evidence block for prompts."""
    chunks = retrieve_relevant_chunks(document_text, query, top_k=top_k)
    if not chunks:
        return "No document content available."
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        parts.append(f"[Doc Chunk {i}]\n{chunk}")
    return truncate_text("\n\n".join(parts), 6000)
