import numpy as np
import pytest

SECTIONS = [
    {
        "section_id": "appendix-skilled-worker",
        "title": "Immigration Rules Appendix Skilled Worker",
        "web_url": "https://www.gov.uk/guidance/immigration-rules/appendix-skilled-worker",
        "text": "Points requirement\nSW 4.1. The applicant must be awarded all 50 points.\n"
        "SW 4.2. The salary must equal or exceed £41,700 per year.\n"
        "Sponsorship\nSW 5.1. The applicant must have a valid Certificate of Sponsorship.",
    },
    {
        "section_id": "appendix-visitor",
        "title": "Immigration Rules Appendix V: Visitor",
        "web_url": "https://www.gov.uk/guidance/immigration-rules/appendix-v-visitor",
        "text": "V 17.2. A Standard Visitor may stay up to 6 months.\n"
        "Visitors must not work, except for permitted activities such as volunteering.",
    },
    {
        "section_id": "appendix-fm",
        "title": "Immigration Rules Appendix FM",
        "web_url": "https://www.gov.uk/guidance/immigration-rules/appendix-fm",
        "text": "E-ECP.3.1. A specified gross annual income of at least £29,000 for the "
        "partner of a British citizen.",
    },
]


@pytest.fixture
def sections():
    return [dict(s) for s in SECTIONS]


VOCAB = ["salary", "visitor", "partner", "points", "work", "sponsorship", "income", "months"]


def bag_of_words(texts):
    """A tiny deterministic stand-in for a sentence encoder."""
    out = np.zeros((len(texts), len(VOCAB)), dtype=np.float32)
    for i, t in enumerate(texts):
        low = t.lower()
        for j, w in enumerate(VOCAB):
            out[i, j] = low.count(w)
    return out + 1e-3


@pytest.fixture
def encode():
    return bag_of_words
