"""The pipeline with a mocked generator: no Ollama needed."""

from uk_visa_rag.chunking import chunk_sections
from uk_visa_rag.generation import BASELINE, DECLINE, build_prompt, format_context
from uk_visa_rag.pipeline import RAGPipeline
from uk_visa_rag.retrieval import BM25Retriever


class FakeGenerator:
    def __init__(self, reply="stub answer"):
        self.reply, self.prompts = reply, []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.reply


def test_context_carries_section_titles(sections):
    chunks = chunk_sections(sections, size=50, overlap=0)
    ctx = format_context(chunks[:2])
    assert ctx.startswith("[1] Immigration Rules Appendix Skilled Worker\n")
    assert "[2] Immigration Rules Appendix V: Visitor" in ctx


def test_prompts_differ_only_in_the_decline_instruction():
    assert "cannot answer this from the Immigration Rules" in DECLINE
    assert "cannot answer" not in BASELINE
    # context and question come first, so both prompts share a cacheable prefix
    head = BASELINE[: BASELINE.index("You are")]
    assert DECLINE.startswith(head) and head.startswith("Context:")
    base_lines = BASELINE.splitlines()
    extra = [ln for ln in DECLINE.splitlines() if ln not in base_lines]
    assert len(extra) == 3  # the decline instruction is the only difference


def test_pipeline_answers_each_question_independently(sections):
    chunks = chunk_sections(sections, size=12, overlap=0)
    gen = FakeGenerator()
    p = RAGPipeline(BM25Retriever(chunks), gen, prompt="baseline", top_k=2)
    a1 = p.answer("What does SW 5.1. require?")
    p.answer("How long can a visitor stay?")
    assert a1.text == "stub answer" and len(a1.chunks) == 2
    assert "SW 5.1." in gen.prompts[0]
    assert "What does SW 5.1. require?" not in gen.prompts[1]  # no chat memory
    assert gen.prompts[0] == build_prompt(BASELINE, "What does SW 5.1. require?", a1.chunks)
