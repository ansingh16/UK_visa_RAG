"""The main path: snapshot -> chunks -> retriever -> prompt -> local model.

Each question is answered on its own, with no chat memory, so an answer never depends
on what was asked before it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from uk_visa_rag.chunking import Chunk, chunk_sections
from uk_visa_rag.generation import PROMPTS, Generator, build_prompt
from uk_visa_rag.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RerankRetriever,
    Retriever,
)
from uk_visa_rag.snapshot import load_snapshot

DEFAULT_SNAPSHOT = Path("data/snapshot/rules_2026-12-08.jsonl.gz")


@dataclass
class Answer:
    text: str
    chunks: list[Chunk]


def build_retriever(
    chunks: list[Chunk],
    method: str = "hybrid",
    cache_dir: str | Path | None = "data/cache/emb",
    rerank: bool = False,
) -> Retriever:
    """Build ``bm25``, ``dense`` or ``hybrid`` retrieval, optionally with a reranker on top."""
    if method == "bm25":
        r: Retriever = BM25Retriever(chunks)
    elif method == "dense":
        r = DenseRetriever(chunks, cache_dir=cache_dir)
    elif method == "hybrid":
        r = HybridRetriever(BM25Retriever(chunks), DenseRetriever(chunks, cache_dir=cache_dir))
    else:
        raise ValueError(f"unknown retrieval method {method!r}")
    return RerankRetriever(r) if rerank else r


@dataclass
class RAGPipeline:
    retriever: Retriever
    generator: Generator
    prompt: str = "decline"
    top_k: int = 5

    @classmethod
    def from_snapshot(
        cls,
        generator: Generator,
        snapshot: str | Path = DEFAULT_SNAPSHOT,
        size: int = 200,
        overlap: int = 40,
        method: str = "hybrid",
        rerank: bool = True,
        **kwargs,
    ) -> RAGPipeline:
        """Defaults are the configuration chosen on the dev set (notebook 01):
        200-word chunks with 40 words of overlap, hybrid retrieval, cross-encoder rerank."""
        chunks = chunk_sections(load_snapshot(snapshot), size=size, overlap=overlap)
        return cls(build_retriever(chunks, method, rerank=rerank), generator, **kwargs)

    def retrieve(self, question: str) -> list[Chunk]:
        return [self.retriever.chunks[h.index] for h in self.retriever.search(question, self.top_k)]

    def answer(self, question: str) -> Answer:
        chunks = self.retrieve(question)
        text = self.generator.generate(build_prompt(PROMPTS[self.prompt], question, chunks))
        return Answer(text, chunks)
