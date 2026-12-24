"""Implicit-feedback classifier: reads the user's NEXT message after an answer and predicts what it says about
that answer, as two labels:

    feedback_type   thanks_or_praise | new_question | rephrase | wrong_or_ungrounded | not_specific
                    | irrelevant_or_no_answer          (definitions in FEEDBACK_TYPES)
    sentiment       positive | neutral | negative     (how satisfied the user sounds with the previous answer)

A small classic-ML model, not an LLM: the project's sentence embedder (bge-small, coastal/embeddings.py) turns the
message into 384 numbers, and two logistic regressions (one per label) turn those into probabilities. It runs
in a few milliseconds on CPU, costs nothing and needs no API key.

Model comparison (python -m coastal.feedback_classifier eval), all trained on data/feedback/train.csv and
scored once on data/feedback/test.csv (never used for tuning: regularisation strength C and class weights are
picked by repeated cross-validation on train; the results also hold an L2 vs L1 vs elastic-net study):
    tfidf        TF-IDF of words and word pairs -> logistic regression   (classic text baseline)
    avg_words    average of the word embeddings -> softmax regression    (bag of word vectors: ignores word order)
    sentence     embedding of the whole message -> logistic regression   (sees word order; the served model)

Training needs scikit-learn (experiments group). Serving needs only numpy: the trained weights are saved to
models/feedback_classifier.npz and prediction is softmax(x @ W + b).

    PYTHONPATH=src uv run python -m coastal.feedback_classifier train
    PYTHONPATH=src uv run python -m coastal.feedback_classifier eval        # writes results/feedback_classifier.json
    PYTHONPATH=src uv run python -m coastal.feedback_classifier "that's not what I asked"

In the API it runs only when FEEDBACK_CLASSIFIER=1 (see coastal/api.py).
"""
import csv
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

from coastal import embeddings

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "feedback"
MODEL_PATH = Path(os.getenv("FEEDBACK_MODEL", ROOT / "models" / "feedback_classifier.npz"))
RESULTS = ROOT / "results" / "feedback_classifier.json"
ENABLED = os.getenv("FEEDBACK_CLASSIFIER", "0") == "1"

FEEDBACK_TYPES = {
    "thanks_or_praise": "the user is satisfied: thanks, praise, 'that's what I needed'",
    "new_question": "a new or follow-up question with no judgement of the previous answer (no feedback signal)",
    "rephrase": "the user repeats or clarifies the same question: the answer misread what was asked",
    "wrong_or_ungrounded": "the user says a fact, number or citation is wrong, unsupported or made up",
    "not_specific": "the answer was on topic but too vague: the user asks for numbers, detail, the local value",
    "irrelevant_or_no_answer": "the answer was off-topic, a refusal, empty, or did not answer at all",
}
SENTIMENTS = ["positive", "neutral", "negative"]
SENTIMENT_SCORE = {"positive": 1, "neutral": 0, "negative": -1}   # Langfuse score value, like 👍 = 1 / 👎 = -1
HEADS = ("feedback_type", "sentiment")
# Messages where word order decides the label (not in train or test; shown in the results, never used to choose):
WORD_ORDER_PROBES = ["Not helpful, thanks.", "Helpful, thanks.", "No complaints, this is right.",
                     "That is not wrong, great answer.", "You did not answer, the question was clear."]


# ---------- data and features ----------

def load_split(name: str, folder: Path = DATA) -> dict[str, list[str]]:
    """{"text": [...], "feedback_type": [...], "sentiment": [...]} from data/feedback/<name>.csv."""
    with (folder / f"{name}.csv").open() as f:
        rows = list(csv.DictReader(f))
    return {col: [r[col] for r in rows] for col in ("text", *HEADS)}


def sentence_features(texts: list[str]) -> np.ndarray:
    """One vector per message (bge-small, passage mode: no search-instruction prefix)."""
    return embeddings.embed(texts, kind="passage")


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def avg_word_features(texts: list[str]) -> np.ndarray:
    """Average of the embeddings of each word, the 'bag of word vectors' idea: word order is lost."""
    vocab = sorted({w for t in texts for w in words(t)})
    table = dict(zip(vocab, sentence_features(vocab)))
    rows = [np.mean([table[w] for w in words(t)], axis=0) if words(t) else np.zeros(len(table[vocab[0]]))
            for t in texts]
    return embeddings._normalise(np.array(rows) + 1e-9)


# ---------- the served model: softmax(x @ W + b), numpy only ----------

def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class FeedbackClassifier:
    def __init__(self, heads: dict[str, dict], embedder: str):
        self.heads, self.embedder = heads, embedder   # head -> {"W": (d, k), "b": (k,), "classes": [k names]}

    def predict_features(self, X: np.ndarray) -> list[dict]:
        out = [{} for _ in range(len(X))]
        for name, h in self.heads.items():
            proba = softmax(X @ h["W"] + h["b"])
            for row, p in zip(out, proba):
                i = int(p.argmax())
                row[name], row[f"{name}_confidence"] = h["classes"][i], round(float(p[i]), 3)
        return out

    def predict(self, texts: list[str]) -> list[dict]:
        if self.embedder != embeddings.EMBEDDER:
            raise RuntimeError(f"model trained on {self.embedder} vectors, EMBEDDER is {embeddings.EMBEDDER}")
        return self.predict_features(sentence_features(texts))

    def save(self, path: Path = MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"embedder": np.array(self.embedder)}
        for name, h in self.heads.items():
            arrays |= {f"{name}.W": h["W"], f"{name}.b": h["b"], f"{name}.classes": np.array(h["classes"])}
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> FeedbackClassifier:
        z = np.load(path)
        heads = {n: {"W": z[f"{n}.W"], "b": z[f"{n}.b"], "classes": [str(c) for c in z[f"{n}.classes"]]}
                 for n in HEADS}
        return cls(heads, str(z["embedder"]))


_model: FeedbackClassifier | None = None


def get_model() -> FeedbackClassifier:
    """The trained model, loaded once per process."""
    global _model
    if _model is None:
        _model = FeedbackClassifier.load()
    return _model


def classify(text: str) -> dict:
    """{"feedback_type", "feedback_type_confidence", "sentiment", "sentiment_confidence"} for one message."""
    return get_model().predict([text])[0]


# ---------- training and evaluation (scikit-learn) ----------

def cv_splits():
    """5-fold cross-validation repeated 3 times (15 scores): steadier than one 5-fold run on 162 messages."""
    from sklearn.model_selection import RepeatedStratifiedKFold
    return RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0)


def fit_logreg(X, y: list[str]):
    """L2-regularised logistic regression. The regularisation strength (C: smaller = stronger) and class weights are
    picked by cross-validated macro-F1 on the training data only; the test set plays no part. Returns the model
    refit on all of train, with its cross-validation score as .cv_f1 = (mean, std)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV
    search = GridSearchCV(LogisticRegression(max_iter=5000),
                          {"C": [0.1, 0.3, 1, 3, 10, 30, 100], "class_weight": [None, "balanced"]},
                          cv=cv_splits(), scoring="f1_macro").fit(X, y)
    clf, i = search.best_estimator_, search.best_index_
    clf.cv_f1 = (round(float(search.cv_results_["mean_test_score"][i]), 3),
                 round(float(search.cv_results_["std_test_score"][i]), 3))
    return clf


def regularisation_study(X, y: list[str]) -> list[dict]:
    """Cross-validated macro-F1 (train only) of L2, L1 and elastic-net penalties at several strengths."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    rows = []
    for penalty, extra in (("l2", {}), ("l1", {"solver": "saga"}), ("elasticnet", {"solver": "saga", "l1_ratio": 0.5})):
        for C in (1, 10, 100):
            f1 = cross_val_score(LogisticRegression(C=C, penalty=penalty, max_iter=5000, **extra), X, y,
                                 cv=cv_splits(), scoring="f1_macro")
            rows.append({"penalty": penalty, "C": C, "cv_macro_f1": round(f1.mean(), 3), "std": round(f1.std(), 3)})
    return rows


def bootstrap_ci(y_true: list[str], y_pred: list[str], labels: list[str], n: int = 2000) -> dict:
    """95% interval of test accuracy and macro-F1, resampling the test messages with replacement."""
    from sklearn.metrics import f1_score
    yt, yp, rng = np.array(y_true), np.array(y_pred), np.random.default_rng(0)
    acc, f1 = [], []
    for _ in range(n):
        i = rng.integers(0, len(yt), len(yt))
        acc.append((yt[i] == yp[i]).mean())
        f1.append(f1_score(yt[i], yp[i], labels=labels, average="macro", zero_division=0))
    q = lambda v: [round(float(x), 3) for x in np.percentile(v, [2.5, 97.5])]
    return {"accuracy_95ci": q(acc), "macro_f1_95ci": q(f1)}


def train(train_split: dict | None = None, features=sentence_features) -> FeedbackClassifier:
    data = train_split or load_split("train")
    X = features(data["text"])
    heads = {}
    for name in HEADS:
        clf = fit_logreg(X, data[name])
        k = len(clf.classes_)
        W, b = (clf.coef_.T, clf.intercept_) if k > 2 else (np.c_[-clf.coef_.T, clf.coef_.T] / 2,
                                                                np.r_[-clf.intercept_, clf.intercept_] / 2)
        heads[name] = {"W": W.astype(np.float32), "b": b.astype(np.float32), "classes": [str(c) for c in clf.classes_],
                       "C": float(clf.C)}
    return FeedbackClassifier(heads, embeddings.EMBEDDER)


def scores(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    return {"accuracy": round(accuracy_score(y_true, y_pred), 3),
            "macro_f1": round(f1_score(y_true, y_pred, labels=labels, average="macro"), 3),
            "labels": labels,
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist()}   # rows = true


def evaluate() -> dict:
    """Train the three models on train.csv, score each once on test.csv, save the served model and the results."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    tr, te = load_split("train"), load_split("test")
    labels = {"feedback_type": list(FEEDBACK_TYPES), "sentiment": SENTIMENTS}
    results = {"train_size": len(tr["text"]), "test_size": len(te["text"]), "embedder": embeddings.EMBEDDER,
               "models": {}}

    tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(tr["text"])
    feats = {"tfidf": (tfidf.transform(tr["text"]), tfidf.transform(te["text"])),
             "avg_words": (avg_word_features(tr["text"]), avg_word_features(te["text"])),
             "sentence": (sentence_features(tr["text"]), sentence_features(te["text"]))}
    for model_name, (Xtr, Xte) in feats.items():
        entry = {}
        for head in HEADS:
            clf = fit_logreg(Xtr, tr[head])
            pred = list(clf.predict(Xte))
            train_acc = round(float((clf.predict(Xtr) == np.array(tr[head])).mean()), 3)
            entry[head] = {"C": float(clf.C), "class_weight": clf.class_weight, "train_accuracy": train_acc,
                           "cv_macro_f1": clf.cv_f1[0],
                           "cv_std": clf.cv_f1[1], **scores(te[head], pred, labels[head]),
                           **bootstrap_ci(te[head], pred, labels[head])}
        if model_name != "tfidf":   # the lab's point: averaging word vectors loses "not"
            Xp = (avg_word_features if model_name == "avg_words" else sentence_features)(WORD_ORDER_PROBES)
            pred = train(tr, features=lambda _, X=Xtr: X).predict_features(Xp)
            entry["word_order_probes"] = {t: f"{p['feedback_type']} / {p['sentiment']}"
                                          for t, p in zip(WORD_ORDER_PROBES, pred)}
        results["models"][model_name] = entry
        print(f"{model_name:10s} type cv F1 {entry['feedback_type']['cv_macro_f1']:.3f} "
              f"test acc {entry['feedback_type']['accuracy']:.3f} "
              f"F1 {entry['feedback_type']['macro_f1']:.3f} | sentiment acc {entry['sentiment']['accuracy']:.3f} "
              f"F1 {entry['sentiment']['macro_f1']:.3f}")

    results["regularisation_study"] = regularisation_study(feats["sentence"][0], tr["feedback_type"])
    model = train(tr)                                    # the served model: sentence embedding + logreg
    model.save()
    errors = [{"text": t, "true": y, "predicted": p["feedback_type"]}
              for t, y, p in zip(te["text"], te["feedback_type"], model.predict(te["text"])) if p["feedback_type"] != y]
    results["sentence_errors"] = errors
    RESULTS.parent.mkdir(exist_ok=True)
    if RESULTS.exists():   # keep what other scripts added (the LSTM study of coastal/feedback_lstm.py)
        old = json.loads(RESULTS.read_text())
        results |= {k: v for k, v in old.items() if k not in results}
    RESULTS.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    return results


if __name__ == "__main__":
    arg = " ".join(sys.argv[1:]).strip()
    if arg == "train":
        train().save()
        print(f"saved {MODEL_PATH}")
    elif arg == "eval":
        evaluate()
        print(f"saved {RESULTS} and {MODEL_PATH}")
    elif arg:
        print(json.dumps(classify(arg), indent=2))
    else:
        print(__doc__)
