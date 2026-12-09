"""Prompt building and answer generation with a local Ollama model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from uk_visa_rag.chunking import Chunk

# Both prompts put the context and question first and the instructions last. The shared
# prefix lets Ollama reuse its cache for the second prompt on the same question, which
# roughly halves generation time on a CPU. The instruction wording is the shipped prompt's.
_HEAD = """Context:
{context}

Question: {question}

"""

# The instructions the project shipped with, word for word (the baseline).
BASELINE = (
    _HEAD
    + """You are an assistant helping with UK Immigration Rules.
Use the provided context ONLY. Ignore clauses marked "DELETED".
Give clear, concise answers in plain English.
If rules are complex, summarize them in bullet points.
At the end, cite the relevant section titles.

Answer:"""
)

# One change: say explicitly what to do when the context does not hold the answer.
DECLINE = (
    _HEAD
    + """You are an assistant helping with UK Immigration Rules.
Use the provided context ONLY. Ignore clauses marked "DELETED".
If the context does not contain the answer, or the question is not about the UK
Immigration Rules, reply "I cannot answer this from the Immigration Rules." and stop.
Do not guess and do not use outside knowledge.
Give clear, concise answers in plain English.
If rules are complex, summarize them in bullet points.
At the end, cite the relevant section titles.

Answer:"""
)

PROMPTS = {"baseline": BASELINE, "decline": DECLINE}


def format_context(chunks: list[Chunk]) -> str:
    """Number the chunks and put each section title above its text, so it can be cited."""
    return "\n\n".join(f"[{i}] {c.title}\n{c.text}" for i, c in enumerate(chunks, start=1))


def build_prompt(template: str, question: str, chunks: list[Chunk]) -> str:
    return template.format(context=format_context(chunks), question=question)


class Generator(Protocol):
    def generate(self, prompt: str) -> str: ...


@dataclass
class OllamaGenerator:
    """Deterministic settings by default: temperature 0 and a fixed seed.

    ``num_predict`` is Ollama's name for the output token cap (``max_tokens`` is ignored),
    and ``num_ctx`` is set explicitly so a long context is never cut silently.
    """

    model: str = "qwen2.5:3b-instruct"
    host: str = "http://localhost:11434"
    options: dict = field(
        default_factory=lambda: {
            "temperature": 0.0,
            "seed": 0,
            "num_predict": 400,
            "num_ctx": 8192,
            "num_thread": 4,
        }
    )
    last_stats: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        import ollama

        self.client = ollama.Client(host=self.host)

    def generate(self, prompt: str) -> str:
        resp = self.client.generate(model=self.model, prompt=prompt, options=self.options)
        self.last_stats = {
            "prompt_tokens": resp.get("prompt_eval_count"),
            "output_tokens": resp.get("eval_count"),
            "seconds": (resp.get("total_duration") or 0) / 1e9,
        }
        return resp["response"].strip()
