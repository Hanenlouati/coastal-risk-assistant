"""Sanity check of the feedback classifier's method on a standard public benchmark: SST-2 (Stanford Sentiment
Treebank, binary sentiment of movie-review sentences; Socher et al. 2013, https://huggingface.co/datasets/stanfordnlp/sst2).

Same pipeline as coastal/feedback_classifier.py: bge-small sentence embedding -> L2 logistic regression, with
the regularisation strength picked by cross-validation on train; TF-IDF + logistic regression as the baseline.
SST-2's test labels are hidden, so, as is standard, the 872-sentence validation set is the test set here (never
used to choose anything).

Why: on the feedback task the scores are modest (README). This shows the method itself reaches the usual numbers
on a clean benchmark, so the gap on real chatbot feedback comes from the task and its noisy labels, not the code.

    PYTHONPATH=src uv run python scripts/benchmark_sst2.py     # ~3 MB download, a few minutes of embedding (CPU)
The data and the cached vectors stay in data/raw/sst2/ (git-ignored); only scores go to results/sst2_benchmark.json.
"""
import json
import os
import time
from pathlib import Path

import numpy as np

from coastal import embeddings

ROOT = Path(__file__).resolve().parents[1]
DIR = Path(os.getenv("SST2_DIR", ROOT / "data" / "raw" / "sst2"))
OUT = ROOT / "results" / "sst2_benchmark.json"


def load(split: str) -> tuple[list[str], np.ndarray]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("stanfordnlp/sst2", f"data/{split}-00000-of-00001.parquet", repo_type="dataset",
                           local_dir=DIR)
    t = pq.read_table(path, columns=["sentence", "label"]).to_pydict()
    return [s.strip() for s in t["sentence"]], np.array(t["label"])


def vectors(name: str, texts: list[str]) -> np.ndarray:
    """bge-small embeddings, cached on disk (embedding 67k sentences takes a few minutes)."""
    cache = DIR / f"{name}_{embeddings.SUFFIX}.npy"
    if cache.exists():
        return np.load(cache)
    X = embeddings.embed(texts, kind="passage")
    np.save(cache, X)
    return X


def fit(X, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    search = GridSearchCV(LogisticRegression(max_iter=3000), {"C": [0.1, 1, 10]},
                          cv=StratifiedKFold(3, shuffle=True, random_state=0), scoring="accuracy").fit(X, y)
    return search.best_estimator_, round(float(search.best_score_), 4)


def main() -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import accuracy_score, f1_score
    DIR.mkdir(parents=True, exist_ok=True)
    tr_text, y_tr = load("train")
    te_text, y_te = load("validation")
    results = {"dataset": "stanfordnlp/sst2", "train_size": len(y_tr), "test_size (validation split)": len(y_te),
               "majority_baseline": round(float(max(y_te.mean(), 1 - y_te.mean())), 4), "models": {}}
    tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2).fit(tr_text)
    start = time.time()
    feats = {"tfidf_logreg": (tfidf.transform(tr_text), tfidf.transform(te_text)),
             "bge_small_logreg": (vectors("train", tr_text), vectors("validation", te_text))}
    results["embedding_seconds"] = round(time.time() - start)
    for name, (Xtr, Xte) in feats.items():
        clf, cv_acc = fit(Xtr, y_tr)
        pred = clf.predict(Xte)
        results["models"][name] = {"C": float(clf.C), "cv_accuracy": cv_acc,
                                   "train_accuracy": round(float(accuracy_score(y_tr, clf.predict(Xtr))), 4),
                                   "test_accuracy": round(float(accuracy_score(y_te, pred)), 4),
                                   "test_macro_f1": round(float(f1_score(y_te, pred, average="macro")), 4)}
        print(name, results["models"][name])
    OUT.write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    main()
