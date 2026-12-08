"""Embedding index over lesson chunks and semantic search with timestamps."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


def embed(texts: list[str]) -> np.ndarray:
    return np.asarray(_model().encode(texts, normalize_embeddings=True), dtype=np.float32)


def chunk_text(chunk: dict) -> str:
    return f"{chunk['slide_text']}. {chunk['speech']}".strip(". ")


def rank(query_vec: np.ndarray, chunk_vecs: np.ndarray, chunks: list[dict], k: int = 3) -> list[dict]:
    scores = chunk_vecs @ query_vec
    order = np.argsort(-scores)[:k]
    return [{**chunks[i], "score": round(float(scores[i]), 3)} for i in order]


def load_index(index_dir: str | Path) -> tuple[list[dict], np.ndarray]:
    d = Path(index_dir)
    chunks = json.loads((d / "index.json").read_text(encoding="utf-8"))["chunks"]
    return chunks, np.load(d / "embeddings.npy")


def search(index_dir: str | Path, query: str, k: int = 3) -> list[dict]:
    chunks, vecs = load_index(index_dir)
    return rank(embed([query])[0], vecs, chunks, k)
