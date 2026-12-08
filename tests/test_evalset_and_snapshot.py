import gzip
import json
from pathlib import Path

from uk_visa_rag.evalset import find_all, load_items, locate, validate
from uk_visa_rag.snapshot import html_to_text, load_snapshot, slug_of, write_snapshot

ROOT = Path(__file__).resolve().parents[1]


def _item(**kw):
    base = {
        "id": "q1",
        "type": "numeric",
        "question": "How much?",
        "answerable": True,
        "split": "dev",
        "answer": "x",
        "evidence": [{"section_id": "s", "quote": "at least £29,000"}],
    }
    return base | kw


def test_find_all_ignores_whitespace_layout():
    text = "income of\nat least\n\n£29,000 and again at least £29,000"
    spans = find_all(text, "at least £29,000")
    assert len(spans) == 2
    a, b = spans[0]
    assert text[a:b] == "at least\n\n£29,000"


def test_locate_and_validate():
    sections = {"s": "a gross income of at least £29,000 per year"}
    assert locate(_item(), sections)[0].section_id == "s"
    assert validate([_item()], sections) == []
    bad = _item(evidence=[{"section_id": "s", "quote": "£30,000"}])
    assert any("quote not found" in p for p in validate([bad], sections))
    oos = _item(type="out_of_scope", answerable=True, evidence=[])
    assert any("answerable flag" in p for p in validate([oos], sections))
    multi = _item(type="multi_section")
    assert any("fewer than two" in p for p in validate([multi], sections))


def test_committed_evalset_is_valid_against_snapshot():
    sections = {
        s["section_id"]: s["text"]
        for s in load_snapshot(ROOT / "data/snapshot/rules_2026-12-08.jsonl.gz")
    }
    dev = load_items(ROOT / "evalset/dev.jsonl")
    test = load_items(ROOT / "evalset/test.jsonl")
    assert validate(dev + test, sections) == []
    assert {it["split"] for it in dev} == {"dev"} and {it["split"] for it in test} == {"test"}
    assert not {it["id"] for it in dev} & {it["id"] for it in test}


def test_html_to_text_keeps_paragraph_lines():
    html = "<p>SW 4.1.  The applicant</p>\n\n\n<table><tr><td>A</td><td>£41,700</td></tr></table>"
    text = html_to_text(html)
    assert text.splitlines()[0] == "SW 4.1. The applicant"
    assert "\n\n\n" not in text and "£41,700" in text


def test_slug_strips_stray_dashes():
    assert slug_of("/guidance/immigration-rules/-appendix-ecaa/") == "appendix-ecaa"


def test_snapshot_roundtrip_is_byte_stable(tmp_path):
    records = [{"section_id": "s", "text": "café"}]
    manifest = {"fetched_at": "2026-12-08T16:08:01+00:00"}
    p1 = write_snapshot(records, manifest, tmp_path / "a")
    p2 = write_snapshot(records, manifest, tmp_path / "b")
    assert p1.read_bytes() == p2.read_bytes()
    assert load_snapshot(p1) == records
    m = json.loads((tmp_path / "a" / "manifest_2026-12-08.json").read_text())
    with gzip.open(p1, "rb") as fh:
        import hashlib

        assert m["data_sha256"] == hashlib.sha256(fh.read()).hexdigest()


def test_committed_snapshot_matches_its_manifest():
    import hashlib

    snap = ROOT / "data/snapshot"
    m = json.loads((snap / "manifest_2026-12-08.json").read_text())
    with gzip.open(snap / m["data_file"], "rb") as fh:
        assert hashlib.sha256(fh.read()).hexdigest() == m["data_sha256"]
    assert m["n_sections"] == len(load_snapshot(snap / m["data_file"]))
