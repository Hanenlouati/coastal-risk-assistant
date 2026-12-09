"""Tune the hybrid-search settings with Hyperopt (TPE) instead of guessing them.

Search space (weighted Reciprocal Rank Fusion):
- w_vector: weight of the vector list vs the keyword list (keyword weight = 1 - w_vector)
- rrf_k:    RRF constant in 1 / (rrf_k + rank); small = top ranks dominate
- pool:     how many candidates each retriever sends into the fusion

Objective: maximise overlap MRR@5 (see evaluate_retrieval.py) on the VALIDATION (tuning) split.
Naming: nothing is trained in retrieval, so the 60% split used to choose settings is a VALIDATION (tuning)
split; the code and result files call it 'train' for history. The 40% TEST split is only used to report.
Results are reported on a held-out TEST split, so the tuning cannot overfit the numbers we publish.
The split is by source chunk: all 5 questions of one chunk go to the same side (no leakage).

Each trial is pure Python: keyword and vector results are computed once (top 50) and then sliced,
so 200 trials cost nothing in API calls.

Run:  docker compose up -d
      PYTHONPATH=src uv run python scripts/tune_hybrid.py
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

from coastal.embeddings import embed, vectors_path  # noqa: E402
from coastal.hybrid import weighted_rrf  # noqa: E402
from coastal.ingest import load_chunks  # noqa: E402
from coastal.search_qdrant import QdrantSearch  # noqa: E402
from coastal.search_v1 import KeywordSearch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GT = ROOT / "data" / "eval" / "ground_truth.csv"
QEMB = vectors_path("question_embeddings", ROOT / "data" / "eval")
RESULTS = ROOT / "results" / "hybrid_tuning.json"
MAX_POOL = 50
N_TRIALS = 200
SEED = 42
TEST_SHARE = 0.4

SPACE = {
    "w_vector": hp.uniform("w_vector", 0.0, 1.0),
    "rrf_k": hp.quniform("rrf_k", 1, 100, 1),
    "pool": hp.quniform("pool", 5, MAX_POOL, 5),
}
DEFAULT = {"w_vector": 0.5, "rrf_k": 60, "pool": 20}   # the hand-picked v3 settings


def evaluate(params, questions, kw, vec):
    p = {"w_vector": params["w_vector"], "rrf_k": int(params["rrf_k"]), "pool": int(params["pool"])}
    return metrics(questions, [weighted_rrf(a, b, **p) for a, b in zip(kw, vec)])


def main():
    questions = list(csv.DictReader(GT.open()))
    texts = [q["question"] for q in questions]

    # Candidates computed once. Question embeddings are cached so reruns make no API call.
    if QEMB.exists():
        qvecs = np.load(QEMB)
    else:
        qvecs = embed(texts, kind="query")
        np.save(QEMB, qvecs)
    keyword = KeywordSearch(load_chunks())
    kw_all = [keyword.search(t, k=MAX_POOL) for t in texts]
    vec_all = QdrantSearch().search_vectors(qvecs, k=MAX_POOL)

    # Split by source chunk (grouped), so near-identical questions never sit on both sides.
    chunk_ids = sorted({q["chunk_id"] for q in questions})
    random.Random(SEED).shuffle(chunk_ids)
    test_chunks = set(chunk_ids[: int(len(chunk_ids) * TEST_SHARE)])
    train = [i for i, q in enumerate(questions) if q["chunk_id"] not in test_chunks]
    test = [i for i, q in enumerate(questions) if q["chunk_id"] in test_chunks]
    pick = lambda idx, xs: [xs[i] for i in idx]
    tr = (pick(train, questions), pick(train, kw_all), pick(train, vec_all))
    te = (pick(test, questions), pick(test, kw_all), pick(test, vec_all))

    def objective(params):
        m = evaluate(params, *tr)
        return {"loss": -m["overlap_mrr"], "status": STATUS_OK, "metrics": m}

    trials = Trials()
    best = fmin(objective, SPACE, algo=tpe.suggest, max_evals=N_TRIALS, trials=trials,
                rstate=np.random.default_rng(SEED), show_progressbar=False)
    best = {"w_vector": round(float(best["w_vector"]), 3), "rrf_k": int(best["rrf_k"]), "pool": int(best["pool"])}

    out = {"n_train": len(train), "n_test": len(test), "n_trials": N_TRIALS, "objective": "overlap_mrr@5 on train",
           "default_params": DEFAULT, "best_params": best,
           "keyword_only_test": metrics(te[0], [a[:5] for a in te[1]]),
           "vector_only_test": metrics(te[0], [b[:5] for b in te[2]])}
    for name, params in (("default", DEFAULT), ("tuned", best)):
        out[f"{name}_train"] = evaluate(params, *tr)
        out[f"{name}_test"] = evaluate(params, *te)
    RESULTS.write_text(json.dumps(out, indent=2))

    print(f"train {len(train)} questions, test {len(test)} questions, {N_TRIALS} trials")
    print(f"best params: {best}")
    for name in ("keyword_only_test", "vector_only_test", "default_train", "tuned_train", "default_test", "tuned_test"):
        m = out[name]
        print(f"{name:18s} exact Hit@5={m['hit_rate']:.3f} MRR={m['mrr']:.3f} | "
              f"overlap Hit@5={m['overlap_hit_rate']:.3f} MRR={m['overlap_mrr']:.3f} | page Hit@5={m['page_hit_rate']:.3f}")


if __name__ == "__main__":
    main()
