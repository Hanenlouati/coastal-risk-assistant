"""LSTM feedback classifier and a high-variance study (evaluation only: needs PyTorch, the lstm group; the API
keeps serving the logistic-regression model of coastal/feedback_classifier.py).

Model, the idea of a sequence model over pretrained word vectors (like the Emojifier-V2 of the Sequence Models
course), written for this project:
    words -> frozen bge-small word vectors (384) -> LSTM layers (dropout between) -> dropout -> linear -> softmax
Unlike averaged word vectors it reads the words in order, so "not helpful" can differ from "helpful".

High-variance study: 162 training messages and ~400k LSTM weights (128 units, 2 layers), so the plain LSTM fits train perfectly and
generalises worse. Each row adds one fix and reports train accuracy (fit), cross-validated accuracy and macro-F1
on train (5 folds: the score used to compare), and test accuracy (shown, never used to choose):
    L2 weight decay (lambda) | dropout | early stopping on a validation split from the training fold |
    data augmentation (word dropout + nearest-neighbour word swap, training fold only) | a smaller network

    PYTHONPATH=src uv run --group lstm python -m coastal.feedback_lstm   # ~5 min on a laptop CPU; run after
    # `python -m coastal.feedback_classifier eval`: adds "lstm" and "high_variance_study" to its results JSON
"""
import json
import random

import numpy as np
import torch
from torch import nn

from coastal import feedback_classifier as fc

SEEDS = (0, 1, 2)   # LSTM results move with the random start: every score is the mean over these seeds
BASE = {"hidden": 128, "layers": 2, "dropout": 0.0, "weight_decay": 0.0, "early_stopping": False,
        "augment": 0, "epochs": 60, "lr": 3e-3, "patience": 15}
STUDY = [   # (name, changes to BASE): one fix at a time on the plain LSTM, then combinations
    ("plain LSTM (128 units, 2 layers)", {}),
    ("+ L2 weight decay, lambda 1e-4", {"weight_decay": 1e-4}),
    ("+ L2 weight decay, lambda 1e-3", {"weight_decay": 1e-3}),
    ("+ dropout 0.3", {"dropout": 0.3}),
    ("+ dropout 0.5", {"dropout": 0.5}),
    ("+ early stopping", {"early_stopping": True}),
    ("+ data augmentation (x3)", {"augment": 3}),
    ("smaller network (32 units, 1 layer)", {"hidden": 32, "layers": 1}),
    ("smaller network + dropout 0.5 + L2 1e-3 + early stopping + augmentation",
     {"hidden": 32, "layers": 1, "dropout": 0.5, "weight_decay": 1e-3, "early_stopping": True, "augment": 3}),
    ("all fixes, 128 units, 2 layers",
     {"dropout": 0.5, "weight_decay": 1e-3, "early_stopping": True, "augment": 3}),
]


# ---------- words -> indices -> frozen vectors ----------

class Vocab:
    """Word index + frozen bge-small vector for every word seen (index 0 = padding)."""

    def __init__(self, texts: list[str]):
        self.words = ["<pad>"] + sorted({w for t in texts for w in fc.words(t)})
        self.index = {w: i for i, w in enumerate(self.words)}
        vecs = fc.sentence_features(self.words[1:])
        self.vectors = np.vstack([np.zeros((1, vecs.shape[1]), np.float32), vecs])
        sims = self.vectors[1:] @ self.vectors[1:].T
        np.fill_diagonal(sims, -1)
        self.neighbour = {self.words[i + 1]: self.words[j + 1] for i, j in enumerate(sims.argmax(axis=1))}

    def encode(self, texts: list[str]) -> torch.Tensor:
        ids = [[self.index[w] for w in fc.words(t)] or [0] for t in texts]
        out = torch.zeros(len(ids), max(map(len, ids)), dtype=torch.long)
        for row, seq in zip(out, ids):
            row[:len(seq)] = torch.tensor(seq)
        return out


def augment(text: str, vocab: Vocab, rng: random.Random) -> str:
    """A noisy copy: drop each word with p=0.1 and swap each with its nearest word vector with p=0.15."""
    out = []
    for w in fc.words(text):
        if rng.random() < 0.1:
            continue
        out.append(vocab.neighbour.get(w, w) if rng.random() < 0.15 else w)
    return " ".join(out) or text


# ---------- model and training ----------

class LSTMClassifier(nn.Module):
    def __init__(self, vectors: np.ndarray, n_classes: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.embed = nn.Embedding.from_pretrained(torch.tensor(vectors), freeze=True, padding_idx=0)
        self.lstm = nn.LSTM(vectors.shape[1], hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, n_classes)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        lengths = (ids != 0).sum(1).clamp(min=1)
        packed = nn.utils.rnn.pack_padded_sequence(self.embed(ids), lengths.cpu(), batch_first=True,
                                                   enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        return self.out(self.drop(h[-1]))   # last layer's state after the last real word


def fit(texts, labels, classes, vocab, cfg, seed) -> LSTMClassifier:
    rng = random.Random(seed)
    torch.manual_seed(seed)
    texts, labels = list(texts), list(labels)
    val = None
    if cfg["early_stopping"]:   # hold out 20% of the training fold (stratified) to decide when to stop
        order = sorted(range(len(texts)), key=lambda i: (labels[i], rng.random()))
        val_idx = set(order[::5])
        val = ([texts[i] for i in val_idx], [labels[i] for i in val_idx])
        texts, labels = ([texts[i] for i in order if i not in val_idx], [labels[i] for i in order if i not in val_idx])
    originals = list(zip(texts, labels))
    for _ in range(cfg["augment"]):   # noisy copies of the original messages only
        texts += [augment(t, vocab, rng) for t, _ in originals]
        labels += [lab for _, lab in originals]
    X, y = vocab.encode(texts), torch.tensor([classes.index(c) for c in labels])
    model = LSTMClassifier(vocab.vectors, len(classes), cfg["hidden"], cfg["layers"], cfg["dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    best, best_state, patience = float("inf"), None, 0
    for _ in range(cfg["epochs"]):
        model.train()
        for batch in torch.randperm(len(y)).split(32):
            opt.zero_grad()
            nn.functional.cross_entropy(model(X[batch]), y[batch]).backward()
            opt.step()
        if val is not None:   # validation loss: smoother than accuracy on ~26 messages
            model.eval()
            with torch.no_grad():
                loss = float(nn.functional.cross_entropy(model(vocab.encode(val[0])),
                                                         torch.tensor([classes.index(c) for c in val[1]])))
            if loss < best:
                best, best_state, patience = loss, {k: v.clone() for k, v in model.state_dict().items()}, 0
            elif (patience := patience + 1) >= cfg["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def predict(model, vocab, texts, classes) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return np.array(classes)[model(vocab.encode(texts)).argmax(1).numpy()]


def score(cfg, vocab, tr, te, head) -> dict:
    """Train accuracy, 5-fold CV accuracy / macro-F1 on train, and test accuracy, each averaged over SEEDS."""
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedKFold
    classes = sorted(set(tr[head]))
    texts, labels = np.array(tr["text"]), np.array(tr[head])
    rows = {"train_acc": [], "cv_acc": [], "cv_macro_f1": [], "test_acc": [], "test_macro_f1": []}
    for seed in SEEDS:
        for fit_idx, val_idx in StratifiedKFold(5, shuffle=True, random_state=seed).split(texts, labels):
            m = fit(texts[fit_idx], labels[fit_idx], classes, vocab, cfg, seed)
            p = predict(m, vocab, list(texts[val_idx]), classes)
            rows["cv_acc"].append((p == labels[val_idx]).mean())
            rows["cv_macro_f1"].append(f1_score(labels[val_idx], p, average="macro"))
        m = fit(texts, labels, classes, vocab, cfg, seed)
        rows["train_acc"].append((predict(m, vocab, list(texts), classes) == labels).mean())
        p = predict(m, vocab, te["text"], classes)
        rows["test_acc"].append((p == np.array(te[head])).mean())
        rows["test_macro_f1"].append(f1_score(te[head], p, average="macro"))
    return {k: round(float(np.mean(v)), 3) for k, v in rows.items()}


def main() -> dict:
    torch.set_num_threads(4)
    tr, te = fc.load_split("train"), fc.load_split("test")
    vocab = Vocab(tr["text"] + te["text"])   # word vectors only (no labels): test words need a vector too
    study = []
    for name, changes in STUDY:
        cfg = BASE | changes
        row = {"model": name, "config": cfg, **score(cfg, vocab, tr, te, "feedback_type")}
        row["gap_train_minus_cv"] = round(row["train_acc"] - row["cv_acc"], 3)
        study.append(row)
        print(f"{name:75s} train {row['train_acc']:.3f}  cv {row['cv_acc']:.3f}  (F1 {row['cv_macro_f1']:.3f})  "
              f"test {row['test_acc']:.3f}")
    best = max(study, key=lambda r: r["cv_macro_f1"])   # chosen on CV only
    lstm = {"chosen_by_cv": best["model"], "feedback_type": {k: best[k] for k in
            ("train_acc", "cv_acc", "cv_macro_f1", "test_acc", "test_macro_f1")},
            "sentiment": score(best["config"], vocab, tr, te, "sentiment")}
    results = json.loads(fc.RESULTS.read_text())
    results["lstm"] = lstm
    results["high_variance_study"] = study
    fc.RESULTS.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print("chosen:", best["model"], lstm)
    return results


if __name__ == "__main__":
    main()
