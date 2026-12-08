import numpy as np
import pytest

from uk_visa_rag.chunking import Chunk
from uk_visa_rag.evalset import Span
from uk_visa_rag.metrics import bootstrap_ci, covered, paired_test, score_ranking


def chunk(i, sec, start, end):
    return Chunk(f"{sec}#{i}", sec, "t", "u", start, end, "x")


CHUNKS = [
    chunk(0, "a", 0, 100),
    chunk(1, "a", 80, 200),
    chunk(2, "b", 0, 100),
    chunk(3, "b", 100, 200),
]
# quote 0 lies in section a at 150-160; quote 1 in section b at 120-130
EV = [(0, Span("a", 150, 160)), (1, Span("b", 120, 130))]


def test_overlap_rules():
    assert covered(CHUNKS[1], EV) == {0}
    assert covered(CHUNKS[0], EV) == set()  # ends before the quote
    assert covered(CHUNKS[2], EV) == set()  # right offsets, wrong section
    touching = chunk(9, "a", 160, 170)  # end is exclusive, so no overlap
    assert covered(touching, EV) == set()


def test_recall_hit_mrr():
    r = score_ranking(CHUNKS, [0, 2, 1, 3], EV, n_quotes=2, ks=(1, 3, 4), mrr_depth=10)
    assert r["recall@1"] == 0 and r["hit@1"] == 0
    assert r["recall@3"] == 0.5 and r["hit@3"] == 1
    assert r["recall@4"] == 1.0
    assert r["mrr@10"] == pytest.approx(1 / 3)


def test_short_ranking_and_mrr_cutoff():
    r = score_ranking(CHUNKS, [0], EV, n_quotes=2, ks=(1, 5))
    assert r["recall@5"] == 0 and r["mrr@10"] == 0
    r = score_ranking(CHUNKS, [0, 0, 1], EV, n_quotes=2, ks=(1,), mrr_depth=2)
    assert r["mrr@2"] == 0  # first relevant at rank 3 is beyond the cutoff


def test_repeated_quote_counts_once():
    ev = [(0, Span("a", 10, 20)), (0, Span("b", 10, 20))]
    r = score_ranking(CHUNKS, [0, 2], ev, n_quotes=1, ks=(2,))
    assert r["recall@2"] == 1.0


def test_bootstrap_interval_contains_mean_and_is_deterministic():
    x = np.r_[np.ones(30), np.zeros(70)]
    m, lo, hi = bootstrap_ci(x)
    assert m == pytest.approx(0.3) and lo < 0.3 < hi
    assert bootstrap_ci(x) == (m, lo, hi)
    assert 0.2 < lo and hi < 0.4


def test_paired_test_detects_a_clear_difference():
    a = np.zeros(40)
    b = np.r_[np.ones(30), np.zeros(10)]
    res = paired_test(a, b)
    assert res["diff"] == pytest.approx(0.75)
    assert res["p"] < 0.001 and res["lo"] > 0
    assert (res["b_better"], res["a_better"]) == (30, 0)


def test_paired_test_null_when_identical():
    x = np.r_[np.ones(10), np.zeros(10)]
    res = paired_test(x, x)
    assert res["diff"] == 0 and res["p"] == 1.0
