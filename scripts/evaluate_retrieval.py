"""Offline retrieval evaluation (module 4): Hit Rate@k and MRR@k, same 500 questions for every version.

For each ground-truth question, search and find the rank of the chunk the question was written from.
- Hit Rate@k: share of questions whose source chunk is in the top k.
- MRR@k: mean of 1/rank of the source chunk (0 if not in the top k).
- Page Hit Rate@k: chunks overlap, so a result from the same page often holds the same answer.

Versions:
- v1 keyword (TF-IDF, minsearch), with and without a document-title boost
- v2 vector search (OpenAI text-embedding-3-small, cosine similarity), in NumPy (brute force)
  and in Qdrant (HNSW index, approximate) -> checks the index loses nothing
- v3 hybrid: keyword + vector merged with Reciprocal Rank Fusion (RRF)
- v3 + re-ranker: an LLM re-orders the top 15 hybrid candidates

Run:  PYTHONPATH=src uv run python scripts/evaluate_retrieval.py
"""
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from coastal.embeddings import embed
from coastal.ingest import load_chunks
from coastal.rerank import rerank
from coastal.search_qdrant import QdrantSearch
from coastal.search_v1 import KeywordSearch
from coastal.search_v2 import load_vector_search

ROOT = Path(__file__).resolve().parents[1]
GT = ROOT / "data" / "eval" / "ground_truth.csv"
RESULTS = ROOT / "results"
K = 5
POOL = 20      # candidates taken from each retriever before fusion
RRF_K = 60     # standard RRF constant
RERANK_POOL = 15   # hybrid candidates sent to the re-ranker
RERANK_CACHE = ROOT / "data" / "eval" / "rerank_cache.json"


def _split(chunk_id):
    base, c = chunk_id.rsplit("_c", 1)
    return base, int(c)


def metrics(questions, result_lists, k=K):
    """Exact metrics count only the source chunk. Overlap metrics also accept its direct neighbours
    on the same page (chunks overlap by 100 words, so a neighbour contains part of the same text)."""
    hits = rr = page_hits = ov_hits = ov_rr = 0.0
    for q, results in zip(questions, result_lists):
        top = results[:k]
        ids = [r["id"] for r in top]
        if q["chunk_id"] in ids:
            hits += 1
            rr += 1 / (ids.index(q["chunk_id"]) + 1)
        base, c = _split(q["chunk_id"])
        for rank, r in enumerate(top, start=1):
            b, j = _split(r["id"])
            if b == base and abs(j - c) <= 1:
                ov_hits += 1
                ov_rr += 1 / rank
                break
        if any(r["doc"] == q["doc"] and str(r["page"]) == q["page"] for r in top):
            page_hits += 1
    n = len(questions)
    return {"hit_rate": round(hits / n, 3), "mrr": round(rr / n, 3),
            "overlap_hit_rate": round(ov_hits / n, 3), "overlap_mrr": round(ov_rr / n, 3),
            "page_hit_rate": round(page_hits / n, 3), "n_questions": n, "k": k}


def rrf(*ranked_lists, k=K):
    """Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (60 + rank)."""
    scores, docs = {}, {}
    for results in ranked_lists:
        for rank, r in enumerate(results, start=1):
            scores[r["id"]] = scores.get(r["id"], 0) + 1 / (RRF_K + rank)
            docs[r["id"]] = r
    best = sorted(scores, key=scores.get, reverse=True)[:k]
    return [docs[i] for i in best]


def main():
    questions = list(csv.DictReader(GT.open()))
    texts = [q["question"] for q in questions]
    keyword = KeywordSearch(load_chunks())
    vector = load_vector_search()

    kw_title = [keyword.search(t, k=POOL, boost={"text": 1.0, "doc_title": 0.5}) for t in texts]
    kw = [keyword.search(t, k=POOL, boost={"text": 1.0, "doc_title": 0.0}) for t in texts]
    vec = vector.search_many(texts, k=POOL)

    # Same query embeddings, searched in Qdrant: HNSW (approximate) and exact, to measure recall.
    qdrant = QdrantSearch()
    qvecs = embed(texts, kind="query")
    t0 = time.perf_counter()
    vec_qdrant = qdrant.search_vectors(qvecs, k=POOL)
    hnsw_ms = (time.perf_counter() - t0) * 1000 / len(texts)
    vec_qdrant_exact = qdrant.search_vectors(qvecs, k=POOL, exact=True)
    same_top5 = sum([r["id"] for r in a[:K]] == [r["id"] for r in b[:K]]
                    for a, b in zip(vec_qdrant, vec_qdrant_exact)) / len(texts)
    print(f"Qdrant HNSW: {hnsw_ms:.1f} ms/query (batched), identical top {K} to exact search: {same_top5:.1%}")
    hybrid_qdrant = [rrf(a, b) for a, b in zip(kw, vec_qdrant)]
    hybrid = [rrf(a, b) for a, b in zip(kw, vec)]
    hybrid_pool = [rrf(a, b, k=RERANK_POOL) for a, b in zip(kw, vec)]

    # Re-ranking costs one LLM call per question: cache the order (chunk ids) so reruns are free.
    cache = json.loads(RERANK_CACHE.read_text()) if RERANK_CACHE.exists() else {}
    todo = [i for i, t in enumerate(texts) if t not in cache]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, ranked in zip(todo, pool.map(lambda i: rerank(texts[i], hybrid_pool[i], k=K), todo)):
            cache[texts[i]] = [r["id"] for r in ranked]
    RERANK_CACHE.write_text(json.dumps(cache, indent=1))
    by_id = {c["id"]: c for c in load_chunks()}
    reranked = [[by_id[i] for i in cache[t]] for t in texts]

    runs = {
        "v1_keyword_title_boost": kw_title,
        "v1_keyword": kw,
        "v2_vector": vec,
        "v2_vector_qdrant_hnsw": vec_qdrant,
        "v3_hybrid_rrf": hybrid,
        "v3_hybrid_rrf_qdrant": hybrid_qdrant,
        "v3_hybrid_rerank": reranked,
    }
    RESULTS.mkdir(exist_ok=True)
    out = {}
    for name, result_lists in runs.items():
        m = metrics(questions, result_lists)
        out[name] = m
        print(f"{name:24s} exact Hit@{K}={m['hit_rate']:.3f} MRR={m['mrr']:.3f} | "
              f"overlap Hit@{K}={m['overlap_hit_rate']:.3f} MRR={m['overlap_mrr']:.3f} | "
              f"page Hit@{K}={m['page_hit_rate']:.3f}")
    out["qdrant_hnsw_check"] = {"ms_per_query_batched": round(hnsw_ms, 2), f"identical_top{K}_vs_exact": round(same_top5, 3)}
    (RESULTS / "retrieval_eval.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
