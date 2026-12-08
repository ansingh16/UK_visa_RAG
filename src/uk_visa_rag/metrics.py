"""Retrieval metrics and the statistics used to compare configurations.

Ported from notebooks/01_retrieval_dev.ipynb, where they were first written and checked.

A retrieved chunk is relevant to an evidence quote when their character spans overlap in
the same section. For a question with several quotes (multi-section questions),
recall@k is the share of quotes covered by the top k chunks.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from uk_visa_rag.chunking import Chunk
from uk_visa_rag.evalset import Span, locate


def evidence_spans(item: dict, sections: dict[str, str]) -> list[tuple[int, Span]]:
    """(quote index, span) pairs. A quote that repeats gives several spans, one index."""
    out = []
    for j, ev in enumerate(item["evidence"]):
        for sp in locate({"id": item["id"], "evidence": [ev]}, sections):
            out.append((j, sp))
    return out


def covered(chunk: Chunk, ev: list[tuple[int, Span]]) -> set[int]:
    """Indices of the evidence quotes this chunk overlaps."""
    return {
        j
        for j, sp in ev
        if sp.section_id == chunk.section_id and chunk.start < sp.end and sp.start < chunk.end
    }


def score_ranking(
    chunks: Sequence[Chunk],
    ranked: Sequence[int],
    ev: list[tuple[int, Span]],
    n_quotes: int,
    ks: Sequence[int] = (1, 3, 5, 10),
    mrr_depth: int = 10,
) -> dict[str, float]:
    """recall@k and hit@k for each k, and MRR to *mrr_depth*, for one ranked list."""
    found: set[int] = set()
    first = None
    res: dict[str, float] = {}
    depth = max(max(ks), mrr_depth)
    for rank in range(1, depth + 1):
        if rank <= len(ranked):
            rel = covered(chunks[ranked[rank - 1]], ev)
            if rel and first is None:
                first = rank
            found |= rel
        if rank in ks:
            res[f"recall@{rank}"] = len(found) / n_quotes
            res[f"hit@{rank}"] = float(bool(found))
    res[f"mrr@{mrr_depth}"] = 1.0 / first if first is not None and first <= mrr_depth else 0.0
    return res


def bootstrap_ci(
    x: Sequence[float], n: int = 10_000, seed: int = 0, level: float = 0.95
) -> tuple[float, float, float]:
    """Mean and percentile bootstrap interval over items."""
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    a = (1 - level) / 2 * 100
    return float(x.mean()), float(np.percentile(means, a)), float(np.percentile(means, 100 - a))


def paired_test(
    a: Sequence[float], b: Sequence[float], n: int = 10_000, seed: int = 0
) -> dict[str, float]:
    """Compare two configurations scored on the same items.

    Returns the mean of ``b - a``, a paired bootstrap 95% interval for it, and a two-sided
    sign-flip permutation p-value (each item's difference keeps or flips its sign).
    """
    d = np.asarray(b, float) - np.asarray(a, float)
    if len(d) == 0:
        raise ValueError("no paired items")
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    flips = rng.choice([-1.0, 1.0], size=(n, len(d)))
    perm = np.abs((flips * d).mean(axis=1))
    p = (1 + np.sum(perm >= abs(d.mean()) - 1e-12)) / (n + 1)
    return {
        "diff": float(d.mean()),
        "lo": float(np.percentile(boots, 2.5)),
        "hi": float(np.percentile(boots, 97.5)),
        "p": float(p),
        "n": len(d),
        "b_better": int((d > 0).sum()),
        "a_better": int((d < 0).sum()),
    }
