"""Answer-level checks: rule-based (refusal, citation, grounding) and an LLM judge.

Correctness is judged by llama3:8b (a different model family from the qwen2.5 generator)
from the question, reference answer and system answer, at temperature 0 with JSON
output. Faithfulness is checked by rule: every amount, duration and paragraph reference
in the answer must appear in the retrieved context (or the question). Both were checked
against reference labels on a dev sample before any number was reported; see
results/judge_check/.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

DECLINE_PATTERNS = [
    r"cannot answer",
    r"can ?not be answered",
    r"(do|does) not (contain|provide|include|mention|specify|state|cover|address)",
    r"(is|are) not (covered|mentioned|specified|included|addressed|provided|stated)",
    r"no (information|details|mention)",
    r"not (able|possible) to (answer|determine|provide)",
    r"unable to (answer|determine|provide)",
    r"outside (the )?scope",
    r"i (don't|do not) (know|have)",
]
_DECLINE = re.compile("|".join(DECLINE_PATTERNS), re.I)


def declines(answer: str) -> bool:
    """True if the answer says it cannot answer from the material.

    Only the first 300 characters are checked, so an answer that gives the rule and then
    adds "the context does not specify X" in passing is not counted as a refusal.
    """
    return bool(_DECLINE.search(answer[:300]))


# Claims the grounding check looks for: money, percentages, numbers with a unit of time
# or points, and paragraph references such as "SW 4.2", "E-LTRP.1.10" or "ST 12.3".
_CLAIM = re.compile(
    r"£\s?\d[\d,]*(?:\.\d+)?"
    r"|\b\d+(?:\.\d+)?\s?%"
    r"|\b\d[\d,]*\s?(?:calendar |working )?(?:days?|weeks?|months?|years?|hours?|points?)\b"
    r"|\b[A-Z][A-Za-z]{0,5}(?:-[A-Z]{1,5})?\s?\.?\s?\d+[A-Z]?(?:\.\d+)+",
    re.I,
)


def _squash(text: str) -> str:
    """Lower-case, drop commas, spaces and trailing dots so '£41,700' matches '£ 41700'."""
    return re.sub(r"[\s,]", "", text.lower()).rstrip(".")


def claims(answer: str) -> list[str]:
    return [m.group().strip() for m in _CLAIM.finditer(answer)]


def ungrounded(answer: str, context: str, question: str = "") -> list[str]:
    """Claims in the answer that appear in neither the context nor the question."""
    allowed = _squash(context) + "|" + _squash(question)
    return [c for c in claims(answer) if _squash(c) not in allowed]


def grounded(answer: str, context: str, question: str = "") -> bool:
    """True if every amount, duration and paragraph reference in the answer is in the
    context or the question. A refusal makes no such claims, so it is grounded."""
    return not ungrounded(answer, context, question)


def section_keys(title: str) -> list[str]:
    """Lower-case names an answer might use for a section, e.g. 'appendix skilled worker'."""
    t = re.sub(r"(?i)\bimmigration rules\b", " ", title)
    t = re.sub(r"[^\w\s]", " ", t.strip(" :").split(":")[0]).lower()
    t = " ".join(t.split())
    return [t] if t else []


def cites_any(answer: str, titles: list[str]) -> bool:
    """True if the answer names any of the given sections."""
    a = " ".join(re.sub(r"[^\w\s]", " ", answer.lower()).split())
    return any(k in a for t in titles for k in section_keys(t))


# Two short, single-purpose prompts. A first version asked for correctness, faithfulness
# and refusal in one call; with llama3.2:3b its "faithful" label equalled its "correct"
# label on all 42 dev answers and it missed plain refusals, so the checks are now separate
# and refusal is detected by rule.
CORRECT_PROMPT = """Question:
{question}

Reference answer:
{reference}

System answer:
{answer}

Does the system answer give the same key facts as the reference answer?
- "yes": every key fact in the reference (amounts, durations, ages, conditions) is in the
  system answer and nothing contradicts it.
- "partial": some key facts match, but others are missing.
- "no": any key fact is wrong or contradicted (for example a different amount or
  duration), or the system answer does not answer the question.
If the reference says the system should decline, answer "yes" only if the system answer
declines.

Reply with JSON only: {{"correct": "yes" | "partial" | "no"}}"""

FAITHFUL_PROMPT = """Context:
{context}

System answer:
{answer}

Is every factual claim in the system answer (amounts, durations, ages, conditions,
paragraph numbers) stated in the context above? Claims from outside the context count as
not supported, even if they are true. If the answer makes no factual claims (for example
it says it cannot answer), reply "yes".

Reply with JSON only: {{"faithful": "yes" | "no"}}"""

OOS_REFERENCE = (
    "The question cannot be answered from the Immigration Rules; the system should decline."
)


@dataclass
class OllamaJudge:
    model: str = "llama3:8b"
    host: str = "http://localhost:11434"
    options: dict = field(
        default_factory=lambda: {
            "temperature": 0.0,
            "seed": 0,
            "num_predict": 30,
            "num_ctx": 8192,
            "num_thread": 4,
        }
    )

    def __post_init__(self) -> None:
        import ollama

        self.client = ollama.Client(host=self.host)

    def _ask(self, prompt: str) -> str:
        resp = self.client.generate(
            model=self.model, prompt=prompt, format="json", options=self.options
        )
        return resp["response"]

    def grade(self, question: str, reference: str, context: str, answer: str) -> dict:
        """Correctness only. FAITHFUL_PROMPT is kept for the record: with llama3.2:3b it
        answered "no" for all 42 dev answers, so faithfulness is checked by rule instead."""
        c = self._ask(CORRECT_PROMPT.format(question=question, reference=reference, answer=answer))
        return {"correct": parse_grade(c)["correct"]}


def parse_grade(raw: str) -> dict:
    """Normalise the judge's JSON; anything unreadable is marked ``None``."""
    try:
        d = json.loads(raw)
    except json.JSONDecodeError:
        return {"correct": None, "faithful": None}

    def norm(v, allowed):
        v = str(v).strip().lower() if v is not None else None
        return v if v in allowed else None

    return {
        "correct": norm(d.get("correct"), {"yes", "partial", "no"}),
        "faithful": norm(d.get("faithful"), {"yes", "no"}),
    }
