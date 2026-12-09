"""Tune the keyword-search field boost (document-title weight vs chunk text) with Hyperopt (TPE).

minsearch scores each field with TF-IDF and multiplies it by its boost; the text boost is fixed at 1, so only
the title weight matters. Objective: overlap MRR@5 of keyword search on the VALIDATION (tuning) split, called 'train' in code; the result is then
checked on the held-out TEST split, keyword-only and inside the tuned hybrid search. Same split as
scripts/tune_hybrid.py (by source chunk, seed 42, 40% test). No API calls.

    docker compose up -d
    PYTHONPATH=src uv run python scripts/tune_boost.py
"""
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
from hyperopt import STATUS_OK, Trials, fmin, hp, tpe

sys.path.insert(0, str(Path(__file__).parent))
from evaluate_retrieval import metrics  # noqa: E402

from coastal.embeddings import vectors_path  # noqa: E402
from coastal.hybrid import TUNED, weighted_rrf  # noqa: E402
from coastal.ingest import load_chunks  # noqa: E402
from coastal.search_qdrant import QdrantSearch  # noqa: E402
from coastal.search_v1 import KeywordSearch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GT = ROOT / "data" / "eval" / "ground_truth.csv"
QEMB = vectors_path("question_embeddings", ROOT / "data" / "eval")
RESULTS = ROOT / "results" / "boost_tuning.json"
SEED, TEST_SHARE, N_TRIALS = 42, 0.4, 60
SPACE = {"doc_title": hp.uniform("doc_title", 0.0, 2.0)}


def main():
    questions = list(csv.DictReader(GT.open()))
    chunk_ids = sorted({q["chunk_id"] for q in questions})
    random.Random(SEED).shuffle(chunk_ids)
    test_chunks = set(chunk_ids[: int(len(chunk_ids) * TEST_SHARE)])
    train = [q for q in questions if q["chunk_id"] not in test_chunks]
    test = [q for q in questions if q["chunk_id"] in test_chunks]
    keyword = KeywordSearch(load_chunks())

    def kw(qs, title, k=5):
        return [keyword.search(q["question"], k=k, boost={"text": 1.0, "doc_title": title}) for q in qs]

    def objective(p):
        return {"loss": -metrics(train, kw(train, p["doc_title"]))["overlap_mrr"], "status": STATUS_OK}

    best = fmin(objective, SPACE, algo=tpe.suggest, max_evals=N_TRIALS, trials=Trials(),
                rstate=np.random.default_rng(SEED), show_progressbar=False)
    title = round(float(best["doc_title"]), 3)

    # inside the hybrid search (tuned RRF settings), on the held-out test questions
    test_idx = [i for i, q in enumerate(questions) if q["chunk_id"] in test_chunks]
    vec = QdrantSearch().search_vectors(np.load(QEMB)[test_idx], k=TUNED["pool"])

    def hybrid(title_boost):
        return metrics(test, [weighted_rrf(a, b, **TUNED) for a, b in zip(kw(test, title_boost, TUNED["pool"]), vec,
                                                                          strict=True)])

    out = {"n_trials": N_TRIALS, "space": "doc_title boost in [0, 2], text boost 1", "best_doc_title_boost": title,
           "keyword_train": {"title_0": metrics(train, kw(train, 0.0)), "tuned": metrics(train, kw(train, title))},
           "keyword_test": {"title_0": metrics(test, kw(test, 0.0)), "tuned": metrics(test, kw(test, title))},
           "hybrid_test": {"title_0": hybrid(0.0), "tuned": hybrid(title)}}
    RESULTS.write_text(json.dumps(out, indent=2))
    print(f"best title boost: {title}")
    for part in ("keyword_train", "keyword_test", "hybrid_test"):
        for name, m in out[part].items():
            print(f"{part:14s} {name:8s} Hit@5={m['hit_rate']:.3f} MRR={m['mrr']:.3f} "
                  f"overlap MRR={m['overlap_mrr']:.3f}")


if __name__ == "__main__":
    main()
