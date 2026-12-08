import numpy as np

from uk_visa_rag.chunking import chunk_sections
from uk_visa_rag.retrieval import (
    BM25Retriever,
    DenseRetriever,
    Hit,
    HybridRetriever,
    RerankRetriever,
    rrf,
    tokenize,
)


def test_tokenize_keeps_paragraph_refs_and_amounts():
    assert tokenize("SW 4.1. requires £41,700 and FM-SE evidence") == [
        "sw",
        "4.1",
        "requires",
        "41,700",
        "and",
        "fm-se",
        "evidence",
    ]
    assert tokenize("applicant’s") == ["applicant's"]


def test_bm25_finds_exact_paragraph_reference(sections):
    chunks = chunk_sections(sections, size=12, overlap=0)
    hits = BM25Retriever(chunks).search("What does SW 5.1. say?", k=3)
    assert "SW 5.1." in chunks[hits[0].index].text


def test_dense_ranks_by_cosine_and_caches(sections, encode, tmp_path):
    chunks = chunk_sections(sections, size=50, overlap=0)
    d = DenseRetriever(chunks, model_name="fake", encode=encode, cache_dir=tmp_path)
    top = d.search("visitor months", k=1)[0]
    assert chunks[top.index].section_id == "appendix-visitor"
    assert np.allclose(np.linalg.norm(d.emb, axis=1), 1.0, atol=1e-5)
    cached = list(tmp_path.glob("emb_*.npy"))
    assert len(cached) == 1

    def fail(_):
        raise AssertionError("should have used the cache")

    again = DenseRetriever(
        chunks,
        model_name="fake",
        encode=lambda t: encode(t) if len(t) == 1 else fail(t),
        cache_dir=tmp_path,
    )
    assert np.array_equal(again.emb, d.emb)


def test_results_are_sorted_and_deterministic(sections, encode):
    chunks = chunk_sections(sections, size=8, overlap=2)
    d = DenseRetriever(chunks, model_name="fake", encode=encode)
    a, b = d.search("salary points", k=5), d.search("salary points", k=5)
    assert a == b
    assert [h.score for h in a] == sorted([h.score for h in a], reverse=True)
    assert len(BM25Retriever(chunks).search("salary", k=100)) == len(chunks)


def test_rrf_rewards_agreement():
    r1 = [Hit(0, 9.0), Hit(1, 8.0), Hit(2, 7.0)]
    r2 = [Hit(3, 0.9), Hit(1, 0.8), Hit(2, 0.7)]
    fused = rrf([r1, r2], k=4, c=60)
    assert fused[0].index == 1  # 2nd in both beats 1st in one list only
    assert abs(fused[0].score - 2 / 62) < 1e-12
    assert fused[1].index == 2  # 3rd in both: 2/63 > 1/61
    assert {h.index for h in fused} == {0, 1, 2, 3}


def test_hybrid_and_rerank(sections, encode):
    chunks = chunk_sections(sections, size=10, overlap=0)
    bm = BM25Retriever(chunks)
    de = DenseRetriever(chunks, model_name="fake", encode=encode)
    hy = HybridRetriever(bm, de, depth=10)
    assert len(hy.search("income partner", k=3)) == 3

    # a scorer that prefers the FM chunk regardless of the base order
    def score_pairs(pairs):
        return [1.0 if "E-ECP" in text else 0.0 for _, text in pairs]

    rr = RerankRetriever(hy, depth=10, score_pairs=score_pairs)
    top = rr.search("salary", k=2)[0]
    assert "E-ECP" in chunks[top.index].text
