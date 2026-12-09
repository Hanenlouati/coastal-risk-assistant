"""Hybrid search by weighted sum of scores (LLM Zoomcamp 06-best-practices), compared with our weighted RRF.

    score = alpha * vector_score + (1 - alpha) * keyword_score

Keyword score: TF-IDF cosine of the chunk text (the minsearch index, text field). Vector score: cosine of the bge
embeddings. The two scales differ, so each is min-max normalised per query over all chunks before mixing.
alpha is tuned with Hyperopt on the VALIDATION (tuning) split, called 'train' in code (same split as tune_hybrid.py) and reported on the held-out TEST
split next to the current weighted RRF. No API calls.

    PYTHONPATH=src uv run python scripts/tune_weighted_sum.py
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
from coastal.search_v1 import KeywordSearch  # noqa: E402
from coastal.search_v2 import EMB  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GT = ROOT / "data" / "eval" / "ground_truth.csv"
QEMB = vectors_path("question_embeddings", ROOT / "data" / "eval")
OUT = ROOT / "results" / "weighted_sum_tuning.json"
SEED, TEST_SHARE = 42, 0.4


def minmax(s: np.ndarray) -> np.ndarray:
    lo, hi = s.min(axis=1, keepdims=True), s.max(axis=1, keepdims=True)
    return (s - lo) / np.where(hi > lo, hi - lo, 1)


def main():
    questions = list(csv.DictReader(GT.open()))
    chunk_ids = sorted({q["chunk_id"] for q in questions})
    random.Random(SEED).shuffle(chunk_ids)
    test_chunks = set(chunk_ids[: int(len(chunk_ids) * TEST_SHARE)])
    train = [i for i, q in enumerate(questions) if q["chunk_id"] not in test_chunks]
    test = [i for i, q in enumerate(questions) if q["chunk_id"] in test_chunks]

    chunks = load_chunks()
    texts = [q["question"] for q in questions]
    keyword = KeywordSearch(chunks)
    vec = keyword.index.vectorizers["text"]
    kw_scores = (vec.transform(texts) @ keyword.index.text_matrices["text"].T).toarray()   # TF-IDF cosine
    vec_scores = np.load(QEMB) @ np.load(EMB).T                                            # embedding cosine
    kw_n, vec_n = minmax(kw_scores), minmax(vec_scores)

    def ranked(alpha, idx, k=5):
        s = alpha * vec_n[idx] + (1 - alpha) * kw_n[idx]
        return [[chunks[j] for j in np.argsort(-row)[:k]] for row in s]

    pick = lambda idx: [questions[i] for i in idx]

    def objective(p):
        return {"loss": -metrics(pick(train), ranked(p["alpha"], train))["overlap_mrr"], "status": STATUS_OK}
    best = fmin(objective, {"alpha": hp.uniform("alpha", 0, 1)}, algo=tpe.suggest, max_evals=100, trials=Trials(),
                rstate=np.random.default_rng(SEED), show_progressbar=False)
    alpha = round(float(best["alpha"]), 3)

    def top(scores, idx, k):
        return [[chunks[j] for j in np.argsort(-scores[i])[:k]] for i in idx]
    kw_lists, vec_lists = top(kw_scores, test, TUNED["pool"]), top(vec_scores, test, TUNED["pool"])
    rrf = [weighted_rrf(a, b, **TUNED) for a, b in zip(kw_lists, vec_lists, strict=True)]

    out = {"best_alpha": alpha, "n_train": len(train), "n_test": len(test), "test": {
        "keyword only (alpha 0)": metrics(pick(test), ranked(0.0, test)),
        "vector only (alpha 1)": metrics(pick(test), ranked(1.0, test)),
        "weighted sum, alpha 0.5": metrics(pick(test), ranked(0.5, test)),
        f"weighted sum, tuned alpha {alpha}": metrics(pick(test), ranked(alpha, test)),
        "weighted RRF (current, tuned)": metrics(pick(test), rrf)}}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"best alpha (train): {alpha}")
    for name, m in out["test"].items():
        print(f"  {name:34s} Hit@5={m['hit_rate']:.3f} MRR={m['mrr']:.3f} overlap Hit@5={m['overlap_hit_rate']:.3f} "
              f"overlap MRR={m['overlap_mrr']:.3f}")


if __name__ == "__main__":
    main()
