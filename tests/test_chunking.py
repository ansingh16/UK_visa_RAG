import pytest

from uk_visa_rag.chunking import chunk_sections, word_windows


def test_windows_cover_text_with_overlap():
    text = " ".join(f"w{i}" for i in range(10))
    spans = word_windows(text, size=4, overlap=1)
    words = [text[a:b].split() for a, b in spans]
    assert words[0] == ["w0", "w1", "w2", "w3"]
    assert words[1][0] == "w3"  # one word of overlap
    assert words[-1][-1] == "w9"  # the last window reaches the final word
    assert {w for ws in words for w in ws} == {f"w{i}" for i in range(10)}


def test_no_trailing_window_that_is_already_covered():
    text = " ".join(f"w{i}" for i in range(8))
    spans = word_windows(text, size=4, overlap=0)
    assert len(spans) == 2


def test_short_and_empty_text():
    assert word_windows("", 5, 1) == []
    assert word_windows("one two", 5, 1) == [(0, 7)]


@pytest.mark.parametrize("size,overlap", [(0, 0), (5, 5), (5, -1)])
def test_bad_arguments(size, overlap):
    with pytest.raises(ValueError):
        word_windows("a b c", size, overlap)


def test_chunk_offsets_point_back_into_section(sections):
    chunks = chunk_sections(sections, size=6, overlap=2)
    by_id = {s["section_id"]: s["text"] for s in sections}
    for c in chunks:
        assert by_id[c.section_id][c.start : c.end] == c.text
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_chunks_keep_newlines_so_paragraph_refs_survive(sections):
    chunks = chunk_sections(sections, size=50, overlap=0)
    assert "\nSW 4.2." in chunks[0].text
