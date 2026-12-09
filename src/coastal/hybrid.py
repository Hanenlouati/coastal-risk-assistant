"""v3: hybrid search = keyword (minsearch) + vector (Qdrant), merged with Reciprocal Rank Fusion,
optionally followed by the LLM re-ranker.

RRF: score(chunk) = sum over the result lists of 1 / (60 + rank). A chunk ranked high by either
retriever ends up high; no need to make TF-IDF scores and cosine scores comparable.
"""
from coastal.ingest import load_chunks
from coastal.rerank import rerank
from coastal.search_qdrant import QdrantSearch
from coastal.search_v1 import KeywordSearch

RRF_K = 60     # standard RRF constant (used by the evaluation scripts, v3 baseline)
POOL = 20      # candidates taken from each retriever before fusion
RERANK_POOL = 15

# Settings tuned with Hyperopt on 300 train questions (scripts/tune_hybrid.py, results/hybrid_tuning.json).
# Held-out test (200 questions): exact Hit@5 0.645 -> 0.685, overlap MRR 0.586 -> 0.601.
TUNED = {"w_vector": 0.447, "rrf_k": 5, "pool": 40}


def rrf(*ranked_lists, k=5):
    scores, docs = {}, {}
    for results in ranked_lists:
        for rank, r in enumerate(results, start=1):
            scores[r["id"]] = scores.get(r["id"], 0) + 1 / (RRF_K + rank)
            docs[r["id"]] = r
    best = sorted(scores, key=scores.get, reverse=True)[:k]
    return [docs[i] for i in best]


def weighted_rrf(kw, vec, w_vector, rrf_k, pool, k=5):
    scores, docs = {}, {}
    for results, w in ((kw[:pool], 1 - w_vector), (vec[:pool], w_vector)):
        for rank, r in enumerate(results, start=1):
            scores[r["id"]] = scores.get(r["id"], 0) + w / (rrf_k + rank)
            docs[r["id"]] = r
    return [docs[i] for i in sorted(scores, key=scores.get, reverse=True)[:k]]


class HybridSearch:
    def __init__(self, chunks: list[dict] | None = None):
        self.keyword = KeywordSearch(chunks or load_chunks())
        self.vector = QdrantSearch()

    def search(self, query: str, k: int = 5, use_rerank: bool = False) -> list[dict]:
        kw = self.keyword.search(query, k=TUNED["pool"])
        vec = self.vector.search(query, k=TUNED["pool"])
        if not use_rerank:
            return weighted_rrf(kw, vec, **TUNED, k=k)
        return rerank(query, weighted_rrf(kw, vec, **TUNED, k=RERANK_POOL), k=k)
