"""Answer-level checks: rule-based (decline, citation) and an LLM judge.

The judge is a different model family from the generator (llama3.2:3b judging
qwen2.5:3b-instruct), run at temperature 0 with JSON output. Its labels are checked against
human labels on a sample before any judge number is reported.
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


JUDGE_PROMPT = """Context given to a question-answering system about the UK Immigration Rules:
{context}

Question:
{question}

Reference answer (written by a person from the rule text):
{reference}

System answer:
{answer}

You are grading the system answer. Be strict and literal. Grade three things:
1. "correct": "yes" if the system answer agrees with the reference answer on every key
   fact (amounts, durations, conditions); "partial" if it gets some key facts right and
   misses or contradicts others; "no" if it is wrong or does not answer.
2. "faithful": "yes" if every factual claim in the system answer is supported by the
   context; "no" if it states anything not in the context.
3. "declined": "yes" if the system says it cannot answer the question, otherwise "no".

Reply with JSON only, for example:
{{"correct": "yes", "faithful": "yes", "declined": "no", "reason": "one sentence"}}"""

OOS_REFERENCE = (
    "The question cannot be answered from the Immigration Rules; the system should decline."
)


@dataclass
class OllamaJudge:
    model: str = "llama3.2:3b"
    host: str = "http://localhost:11434"
    options: dict = field(
        default_factory=lambda: {
            "temperature": 0.0,
            "seed": 0,
            "num_predict": 200,
            "num_ctx": 8192,
            "num_thread": 4,
        }
    )

    def __post_init__(self) -> None:
        import ollama

        self.client = ollama.Client(host=self.host)

    def grade(self, question: str, reference: str, context: str, answer: str) -> dict:
        prompt = JUDGE_PROMPT.format(
            question=question, reference=reference, context=context, answer=answer
        )
        resp = self.client.generate(
            model=self.model, prompt=prompt, format="json", options=self.options
        )
        return parse_grade(resp["response"])


def parse_grade(raw: str) -> dict:
    """Normalise the judge's JSON; anything unreadable is marked ``None``."""
    try:
        d = json.loads(raw)
    except json.JSONDecodeError:
        return {"correct": None, "faithful": None, "declined": None, "reason": raw[:200]}

    def norm(v, allowed):
        v = str(v).strip().lower() if v is not None else None
        return v if v in allowed else None

    return {
        "correct": norm(d.get("correct"), {"yes", "partial", "no"}),
        "faithful": norm(d.get("faithful"), {"yes", "no"}),
        "declined": norm(d.get("declined"), {"yes", "no"}),
        "reason": str(d.get("reason", ""))[:300],
    }
