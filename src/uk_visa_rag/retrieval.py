"""Retrievers over a list of chunks: BM25, dense embeddings, their RRF hybrid and a reranker.

Every retriever has ``search(query, k) -> list[Hit]`` with hits best first, so the
evaluation code can treat them alike.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from uk_visa_rag.chunking import Chunk

DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Keeps paragraph references and amounts whole: "SW 4.1." -> ["sw", "4.1"],
# "FM-SE" -> ["fm-se"], "£38,700" -> ["38,700"].
_TOKEN = re.compile(r"[a-z0-9]+(?:[.,'\-][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower().replace("’", "'"))


@dataclass(frozen=True)
class Hit:
    index: int  # position in the chunk list
    score: float


class Retriever(Protocol):
    chunks: list[Chunk]

    def search(self, query: str, k: int = 10) -> list[Hit]: ...


def _top(scores: np.ndarray, k: int) -> list[Hit]:
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    # stable tie-break on index keeps results deterministic
    idx = sorted(idx, key=lambda i: (-scores[i], i))
    return [Hit(int(i), float(scores[i])) for i in idx]


class BM25Retriever:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks], k1=k1, b=b)

    def search(self, query: str, k: int = 10) -> list[Hit]:
        return _top(np.asarray(self.bm25.get_scores(tokenize(query))), k)


class DenseRetriever:
    """Cosine similarity over normalised sentence embeddings.

    *encode* maps a list of strings to a 2-D array; by default it loads a
    sentence-transformers model. Tests pass a small stand-in so no model is downloaded.
    Chunk embeddings are cached in *cache_dir* keyed by model and chunk contents.
    """

    def __init__(
        self,
        chunks: list[Chunk],
        model_name: str = DENSE_MODEL,
        encode=None,
        cache_dir: str | Path | None = None,
    ):
        self.chunks = chunks
        self.model_name = model_name
        if encode is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name, device="cpu")
            self.max_seq_length = model.max_seq_length

            def encode(texts):
                return model.encode(
                    texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True
                )

        self.encode = encode
        self.emb = self._chunk_embeddings(cache_dir)

    def _chunk_embeddings(self, cache_dir) -> np.ndarray:
        texts = [c.text for c in self.chunks]
        path = None
        if cache_dir is not None:
            h = hashlib.sha256(self.model_name.encode())
            for t in texts:
                h.update(t.encode())
                h.update(b"\0")
            path = Path(cache_dir) / f"emb_{h.hexdigest()[:16]}.npy"
            if path.exists():
                return np.load(path)
        emb = np.asarray(self.encode(texts), dtype=np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True).clip(min=1e-12)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, emb)
        return emb

    def search(self, query: str, k: int = 10) -> list[Hit]:
        q = np.asarray(self.encode([query]), dtype=np.float32)[0]
        q /= max(float(np.linalg.norm(q)), 1e-12)
        return _top(self.emb @ q, k)


def rrf(rankings: list[list[Hit]], k: int = 10, c: int = 60) -> list[Hit]:
    """Reciprocal rank fusion: score(d) = sum over rankings of 1 / (c + rank)."""
    scores: dict[int, float] = {}
    for hits in rankings:
        for rank, h in enumerate(hits, start=1):
            scores[h.index] = scores.get(h.index, 0.0) + 1.0 / (c + rank)
    order = sorted(scores, key=lambda i: (-scores[i], i))[:k]
    return [Hit(i, scores[i]) for i in order]


class HybridRetriever:
    """RRF fusion of BM25 and dense rankings, each cut at *depth* candidates."""

    def __init__(self, bm25: BM25Retriever, dense: DenseRetriever, depth: int = 50, c: int = 60):
        assert bm25.chunks is dense.chunks, "both retrievers must index the same chunks"
        self.chunks = bm25.chunks
        self.bm25, self.dense, self.depth, self.c = bm25, dense, depth, c

    def search(self, query: str, k: int = 10) -> list[Hit]:
        return rrf(
            [self.bm25.search(query, self.depth), self.dense.search(query, self.depth)], k, self.c
        )


class RerankRetriever:
    """Rescore the first *depth* hits of a base retriever with a cross-encoder."""

    def __init__(
        self, base: Retriever, model_name: str = RERANK_MODEL, depth: int = 20, score_pairs=None
    ):
        self.base, self.chunks, self.depth = base, base.chunks, depth
        if score_pairs is None:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(model_name, device="cpu")

            def score_pairs(pairs):
                return model.predict(pairs, batch_size=32, show_progress_bar=False)

        self.score_pairs = score_pairs

    def search(self, query: str, k: int = 10) -> list[Hit]:
        cands = self.base.search(query, max(k, self.depth))
        scores = np.asarray(self.score_pairs([(query, self.chunks[h.index].text) for h in cands]))
        order = sorted(range(len(cands)), key=lambda j: (-scores[j], j))[:k]
        return [Hit(cands[j].index, float(scores[j])) for j in order]
