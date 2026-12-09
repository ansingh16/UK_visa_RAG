"""Gradio chat UI for the UK immigration rules RAG chatbot.

Thin front end over ``uk_visa_rag.pipeline.RAGPipeline``: it takes a question,
retrieves passages from the frozen snapshot of the rules, asks a local Ollama model,
and shows the answer with links back to the GOV.UK sections it drew on. Each question
is answered on its own; earlier turns are shown but not sent to the model.

Run locally (needs Ollama running)::

    uv sync --extra app
    uv run python app.py

Configuration is read from the environment:

    UK_VISA_SNAPSHOT    snapshot file (default: data/snapshot/rules_2026-12-08.jsonl.gz)
    UK_VISA_LLM_MODEL   Ollama model name (default: qwen2.5:3b-instruct)
    OLLAMA_URL          Ollama server URL (default: http://localhost:11434)
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

import gradio as gr

# Allow running straight from a checkout without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from uk_visa_rag.generation import OllamaGenerator  # noqa: E402
from uk_visa_rag.pipeline import DEFAULT_SNAPSHOT, RAGPipeline  # noqa: E402

SNAPSHOT = os.environ.get("UK_VISA_SNAPSHOT", str(DEFAULT_SNAPSHOT))
LLM_MODEL = os.environ.get("UK_VISA_LLM_MODEL", "qwen2.5:3b-instruct")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")

EXAMPLE_QUESTIONS = [
    "What visa do I need to work in the UK as a skilled worker?",
    "How long can I stay in the UK on a Standard Visitor visa?",
    "What are the English language requirements for a partner visa?",
    "Can I switch from a Student visa to a Skilled Worker visa from inside the UK?",
    "What is the minimum salary threshold for a Skilled Worker visa?",
]

INTRO = (
    "# UK Immigration Rules Assistant\n"
    "Ask about UK visas and immigration. Answers are grounded in the official "
    "[GOV.UK Immigration Rules](https://www.gov.uk/guidance/immigration-rules) and "
    "each reply links the sections it drew on, so you can check the source.\n\n"
    "*This is an information tool, not legal advice.*"
)


@lru_cache(maxsize=1)
def get_pipeline() -> RAGPipeline:
    """Build the RAG pipeline once and reuse it across requests.

    Cached because loading the models and embedding the chunks is expensive; the
    first question pays that cost, the rest are fast.
    """
    return RAGPipeline.from_snapshot(OllamaGenerator(LLM_MODEL, OLLAMA_URL), SNAPSHOT)


def _format_sources(sources: list[dict]) -> str:
    """Render retrieved sources as a deduplicated markdown link list."""
    if not sources:
        return ""
    lines = ["\n\n---\n**Sources**"]
    seen: set[tuple[str, str]] = set()
    for src in sources:
        title = (src.get("title") or "GOV.UK Immigration Rules").strip()
        url = (src.get("url") or "").strip()
        key = (title, url)
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"- [{title}]({url})" if url else f"- {title}")
    return "\n".join(lines)


def _add_user_message(message: str, history: list[dict]) -> tuple[str, list[dict]]:
    """Append the user's turn and clear the input box."""
    if not message.strip():
        return message, history
    return "", history + [{"role": "user", "content": message}]


def _text(content) -> str:
    """Gradio 6 returns message content as a list of parts; earlier versions as a string."""
    if isinstance(content, str):
        return content
    return " ".join(p.get("text", "") for p in content if isinstance(p, dict))


def _answer(history: list[dict]) -> list[dict]:
    """Run the pipeline on the latest user turn and append the assistant reply."""
    if not history or history[-1]["role"] != "user":
        return history  # empty submit: nothing new to answer
    question = _text(history[-1]["content"])
    try:
        answer = get_pipeline().answer(question)
        sources = [{"title": c.title, "url": c.web_url} for c in answer.chunks]
        reply = answer.text + _format_sources(sources)
    except FileNotFoundError:
        reply = f"I can't find the rules snapshot at {SNAPSHOT}."
    except Exception as exc:  # noqa: BLE001 - surface any backend error in the chat
        reply = (
            f"Something went wrong reaching the model backend ({exc}). "
            "Check that Ollama is running and the configured model is pulled."
        )
    return history + [{"role": "assistant", "content": reply}]


def _reset() -> list[dict]:
    """Clear the visible chat (the pipeline keeps no memory)."""
    return []


def build_demo() -> gr.Blocks:
    """Assemble the Gradio interface (kept as a function so tests can import it)."""
    with gr.Blocks(title="UK Immigration Rules Assistant") as demo:
        gr.Markdown(INTRO)
        chatbot = gr.Chatbot(height=460, buttons=["copy"])
        question = gr.Textbox(
            label="Your question",
            placeholder="e.g. What visa do I need to work in the UK?",
            autofocus=True,
        )
        with gr.Row():
            ask = gr.Button("Ask", variant="primary")
            clear = gr.Button("Clear conversation")
        gr.Examples(EXAMPLE_QUESTIONS, inputs=question, label="Example questions")

        for trigger in (question.submit, ask.click):
            trigger(_add_user_message, [question, chatbot], [question, chatbot], queue=False).then(
                _answer, chatbot, chatbot
            )
        clear.click(_reset, None, chatbot, queue=False)

    return demo


if __name__ == "__main__":
    build_demo().queue().launch()
