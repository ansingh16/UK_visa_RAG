"""Load and check the evaluation set.

Each item is one JSON line::

    {"id": "q001", "type": "numeric", "question": "...",
     "evidence": [{"section_id": "...", "quote": "..."}],
     "answer": "...", "answerable": true, "split": "dev",
     "provenance": {...}, "flag": null, "note": null}

``quote`` must appear verbatim in the named section of the snapshot (whitespace runs
count as one space, because table cells in the source text are split over lines).
:func:`locate` turns each quote into a character span, which is what retrieval is
scored against.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

TYPES = ("exact_term", "paraphrase", "multi_section", "numeric", "out_of_scope")


@dataclass(frozen=True)
class Span:
    section_id: str
    start: int
    end: int


def _normalise(text: str) -> tuple[str, list[int]]:
    """Collapse whitespace runs to one space; return the new text and, for each of its
    characters, the index of the original character it came from."""
    out, idx = [], []
    for m in re.finditer(r"\s+|\S+", text):
        if m.group().isspace():
            out.append(" ")
            idx.append(m.start())
        else:
            out.append(m.group())
            idx.extend(range(m.start(), m.end()))
    return "".join(out), idx


def find_all(text: str, quote: str) -> list[tuple[int, int]]:
    """Every (start, end) in *text* where *quote* occurs, ignoring whitespace differences."""
    norm, idx = _normalise(text)
    q = " ".join(quote.split())
    spans, i = [], norm.find(q)
    while q and i >= 0:
        spans.append((idx[i], idx[i + len(q) - 1] + 1))
        i = norm.find(q, i + 1)
    return spans


def locate(item: dict, sections: dict[str, str]) -> list[Span]:
    """Spans for an item's evidence; raises ValueError if a quote is not in its section."""
    spans = []
    for ev in item["evidence"]:
        text = sections.get(ev["section_id"])
        if text is None:
            raise ValueError(f"{item['id']}: unknown section {ev['section_id']}")
        hits = find_all(text, ev["quote"])
        if not hits:
            raise ValueError(
                f"{item['id']}: quote not found in {ev['section_id']}: {ev['quote']!r}"
            )
        # a quote that repeats (tables often do) is relevant wherever it appears
        spans.extend(Span(ev["section_id"], a, b) for a, b in hits)
    return spans


def validate(items: list[dict], sections: dict[str, str]) -> list[str]:
    """Return a list of problems; an empty list means the set is consistent."""
    problems = []
    ids = [it["id"] for it in items]
    if len(ids) != len(set(ids)):
        problems.append("duplicate ids")
    questions = [" ".join(it["question"].lower().split()) for it in items]
    if len(questions) != len(set(questions)):
        problems.append("duplicate questions")
    for it in items:
        if it["type"] not in TYPES:
            problems.append(f"{it['id']}: unknown type {it['type']}")
        if it["answerable"] != (it["type"] != "out_of_scope"):
            problems.append(f"{it['id']}: answerable flag does not match type")
        if it["answerable"] and not it["evidence"]:
            problems.append(f"{it['id']}: answerable item without evidence")
        if it["type"] == "multi_section" and len({e["section_id"] for e in it["evidence"]}) < 2:
            problems.append(f"{it['id']}: multi_section item cites fewer than two sections")
        if it.get("split") not in ("dev", "test"):
            problems.append(f"{it['id']}: split must be dev or test")
        try:
            locate(it, sections)
        except ValueError as exc:
            problems.append(str(exc))
    return problems


def load_items(path: str | Path, split: str | None = None) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        items = [json.loads(line) for line in fh if line.strip()]
    return [it for it in items if split is None or it["split"] == split]
