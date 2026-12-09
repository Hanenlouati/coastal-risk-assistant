"""Judged retrieval evaluation on the cleaned questions.

The exact-chunk metrics count ONE chunk as correct, but general questions ("sea-level rise by 2100?")
are answered by many chunks. Here an LLM judge reads every chunk a search setup returned and says
whether it answers the question. Then, for each setup:
- Judged Hit@5:       share of questions with at least one answering chunk in the top 5
- Judged MRR@5:       1 / rank of the first answering chunk
- Judged Precision@5: share of the top 5 that answer the question
Exact and overlap metrics are reported next to them, on the same cleaned questions.

Fairness: Hyperopt tuned the hybrid settings on a train split, so the headline table uses only the
held-out TEST questions (same split as scripts/tune_hybrid.py). All 480 are reported too.

One judge call per question (union of all setups' chunks, ~10 passages), cached.
Run:  docker compose up -d
      PYTHONPATH=src uv run python scripts/judge_retrieval.py
"""
import csv
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).parent))
from evaluate_retrieval import metrics  # noqa: E402

from coastal.embeddings import vectors_path  # noqa: E402
from coastal.hybrid import POOL, TUNED, rrf, weighted_rrf  # noqa: E402
from coastal.ingest import load_chunks  # noqa: E402
from coastal.search_qdrant import QdrantSearch  # noqa: E402
from coastal.search_v1 import KeywordSearch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GT = ROOT / "data" / "eval" / "ground_truth.csv"
CLEAN = ROOT / "data" / "eval" / "ground_truth_clean.csv"
QEMB = vectors_path("question_embeddings", ROOT / "data" / "eval")
RERANK_CACHE = ROOT / "data" / "eval" / "rerank_cache.json"
CACHE = ROOT / "data" / "eval" / "judged_relevance_cache.json"
RESULTS = ROOT / "results" / "judged_retrieval.json"
MODEL = "gpt-4.1-mini"
K = 5

PROMPT = """You judge search results for questions about IPCC climate reports.

QUESTION: {question}

For each numbered PASSAGE, decide if it contains information that answers the question,
fully or in a useful part. A passage that is only on the same topic but does not answer does NOT count.

{passages}

Return JSON: {{"answering": [numbers of the passages that answer]}}"""

load_dotenv()
client = OpenAI()


def judge(question, passages):
    listed = "\n\n".join(f"[{i}] {p['text']}" for i, p in enumerate(passages))
    reply = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": PROMPT.format(question=question, passages=listed)}],
        response_format={"type": "json_object"},
        temperature=0,
    )
    nums = json.loads(reply.choices[0].message.content).get("answering", [])
    return [passages[int(i)]["id"] for i in nums if str(i).isdigit() and int(i) < len(passages)]


def judged_metrics(result_lists, relevant):
    hit = rr = prec = 0.0
    for results, rel in zip(result_lists, relevant):
        flags = [r["id"] in rel for r in results[:K]]
        prec += sum(flags) / K
        if any(flags):
            hit += 1
            rr += 1 / (flags.index(True) + 1)
    n = len(result_lists)
    return {"judged_hit_rate": round(hit / n, 3), "judged_mrr": round(rr / n, 3), "judged_precision": round(prec / n, 3)}


def main():
    all_q = list(csv.DictReader(GT.open()))
    questions = list(csv.DictReader(CLEAN.open()))
    texts = [q["question"] for q in questions]
    row = {q["question"]: i for i, q in enumerate(all_q)}
    qvecs = np.load(QEMB)[[row[t] for t in texts]]   # same order as the original ground truth

    chunks = load_chunks()
    by_id = {c["id"]: c for c in chunks}
    keyword = KeywordSearch(chunks)
    kw = [keyword.search(t, k=TUNED["pool"]) for t in texts]
    vec = QdrantSearch().search_vectors(qvecs, k=TUNED["pool"])
    rr_cache = json.loads(RERANK_CACHE.read_text())
    setups = {
        "v1_keyword": [a[:K] for a in kw],
        "v2_vector_qdrant": [b[:K] for b in vec],
        "v3_hybrid_default": [rrf(a[:POOL], b[:POOL], k=K) for a, b in zip(kw, vec)],
        "v3_hybrid_tuned": [weighted_rrf(a, b, **TUNED, k=K) for a, b in zip(kw, vec)],
        "v3_hybrid_default_rerank": [[by_id[i] for i in rr_cache[t]] for t in texts],
    }

    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    def run(i):
        union = {r["id"]: r for s in setups.values() for r in s[i]}
        if texts[i] in cache and set(cache[texts[i]]["judged"]) >= set(union):
            return
        cache[texts[i]] = {"judged": list(union), "answering": judge(texts[i], list(union.values()))}
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(run, range(len(texts))))
    CACHE.write_text(json.dumps(cache, indent=1))
    relevant = [set(cache[t]["answering"]) for t in texts]

    # Held-out test split, identical to scripts/tune_hybrid.py (by source chunk, seed 42, 40%).
    chunk_ids = sorted({q["chunk_id"] for q in all_q})
    random.Random(42).shuffle(chunk_ids)
    test_chunks = set(chunk_ids[: int(len(chunk_ids) * 0.4)])
    subsets = {
        "test": [i for i, q in enumerate(questions) if q["chunk_id"] in test_chunks],
        "all": list(range(len(questions))),
        "table_source": [i for i, q in enumerate(questions) if q["source_type"] == "table_or_figure"],
    }
    out = {"judge_model": MODEL, "n": {k: len(v) for k, v in subsets.items()}}
    for sub, idx in subsets.items():
        out[sub] = {}
        print(f"\n== {sub} ({len(idx)} questions) ==")
        for name, res in setups.items():
            r = [res[i] for i in idx]
            m = {**metrics([questions[i] for i in idx], r), **judged_metrics(r, [relevant[i] for i in idx])}
            out[sub][name] = m
            print(f"{name:26s} judged Hit@5={m['judged_hit_rate']:.3f} MRR={m['judged_mrr']:.3f} "
                  f"P@5={m['judged_precision']:.3f} | exact Hit@5={m['hit_rate']:.3f} | overlap Hit@5={m['overlap_hit_rate']:.3f}")
    RESULTS.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
