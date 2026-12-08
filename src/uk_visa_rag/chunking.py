"""Split snapshot sections into overlapping word windows that remember where they came from.

Each chunk keeps the character span it covers in its section's text. Evaluation labels
are also character spans (the evidence passage), so a chunk counts as relevant when the
two overlap. That makes the labels independent of chunk size and overlap.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_WORD = re.compile(r"\S+")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    section_id: str
    title: str
    web_url: str
    start: int  # character offset into the section text, inclusive
    end: int  # exclusive
    text: str


def word_windows(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    """Character spans of windows of *size* words, each starting ``size - overlap`` words on.

    The last window always reaches the final word. A text with no words gives no windows.
    """
    if size < 1 or not 0 <= overlap < size:
        raise ValueError(f"need size >= 1 and 0 <= overlap < size, got {size=}, {overlap=}")
    spans = [m.span() for m in _WORD.finditer(text)]
    if not spans:
        return []
    step = size - overlap
    out = []
    for i in range(0, len(spans), step):
        j = min(i + size, len(spans)) - 1
        out.append((spans[i][0], spans[j][1]))
        if j == len(spans) - 1:
            break
    return out


def chunk_sections(sections: list[dict], size: int = 200, overlap: int = 40) -> list[Chunk]:
    """Chunk every snapshot section record into :class:`Chunk` objects."""
    chunks = []
    for sec in sections:
        for i, (a, b) in enumerate(word_windows(sec["text"], size, overlap)):
            chunks.append(
                Chunk(
                    chunk_id=f"{sec['section_id']}#{i}",
                    section_id=sec["section_id"],
                    title=sec["title"],
                    web_url=sec["web_url"],
                    start=a,
                    end=b,
                    text=sec["text"][a:b],
                )
            )
    return chunks
