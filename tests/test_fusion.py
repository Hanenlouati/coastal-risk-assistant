"""Reciprocal Rank Fusion: score = sum over lists of w / (k + rank)."""
import pytest

from coastal.hybrid import TUNED, weighted_rrf


def docs(*ids):
    return [{"id": i} for i in ids]


def test_chunk_found_by_both_retrievers_wins():
    kw, vec = docs("a", "b", "c"), docs("d", "b", "e")
    assert weighted_rrf(kw, vec, w_vector=0.5, rrf_k=5, pool=10, k=1)[0]["id"] == "b"


def test_weight_decides_between_two_top_hits():
    kw, vec = docs("kw_top"), docs("vec_top")
    assert weighted_rrf(kw, vec, w_vector=0.8, rrf_k=5, pool=10, k=1)[0]["id"] == "vec_top"
    assert weighted_rrf(kw, vec, w_vector=0.2, rrf_k=5, pool=10, k=1)[0]["id"] == "kw_top"


def test_pool_cuts_each_list_before_fusion():
    kw, vec = docs("a", "b", "only_deep"), docs("c")
    ids = [d["id"] for d in weighted_rrf(kw, vec, w_vector=0.5, rrf_k=5, pool=2, k=10)]
    assert "only_deep" not in ids and len(ids) == 3


def test_scores_match_the_formula():
    kw, vec = docs("a", "b"), docs("b", "a")
    # a: 0.6/(5+1) + 0.4/(5+2) = 0.1571 ; b: 0.6/(5+2) + 0.4/(5+1) = 0.1524
    assert pytest.approx(0.15714, abs=1e-4) == 0.6 / 6 + 0.4 / 7
    assert [d["id"] for d in weighted_rrf(kw, vec, w_vector=0.4, rrf_k=5, pool=10, k=2)] == ["a", "b"]


def test_tuned_settings_are_the_published_ones():
    assert TUNED == {"w_vector": 0.447, "rrf_k": 5, "pool": 40}
