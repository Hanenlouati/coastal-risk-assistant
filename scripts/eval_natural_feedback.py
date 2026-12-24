"""Test the served feedback classifier on REAL user messages: the "Naturally Occurring Feedback" dataset
(Don-Yehiya et al. 2024, https://huggingface.co/datasets/shachardon/naturally_occurring_feedback, MIT): 170k
chatbot turns where a user reacted to the previous answer, labelled with a feedback category and +1 / -1.

That dataset holds only conversation ids; the text comes from LMSYS-Chat-1M (gated: accept its terms on
https://huggingface.co/datasets/lmsys/lmsys-chat-1m with your Hugging Face account first, ~1.5 GB). Its licence
does not allow re-sharing, so the messages stay in NATURAL_FEEDBACK_DIR (git-ignored, default
data/raw/natural_feedback/) and only aggregate scores go to results/natural_feedback_eval.json.

Their categories mapped to ours (no equivalent of our new_question or irrelevant_or_no_answer):
    UR1 repeat or rephrase          -> rephrase
    UR2 wrong, with a correction    -> wrong_or_ungrounded
    UR3 wrong, without a correction -> wrong_or_ungrounded
    UR4 asks for what was missing   -> not_specific
    UR5 positive feedback           -> thanks_or_praise
    label +1 / -1                   -> sentiment positive / negative

    PYTHONPATH=src uv run python scripts/eval_natural_feedback.py   # also picks and saves the served model
Free (no API call). Their labels were extracted automatically, so they are noisy: read the scores as agreement
with another labelling, not as ground truth.
"""
import csv
import json
import os
import random
from collections import Counter
from pathlib import Path

from coastal import feedback_classifier as fc

ROOT = Path(__file__).resolve().parents[1]
DIR = Path(os.getenv("NATURAL_FEEDBACK_DIR", ROOT / "data" / "raw" / "natural_feedback"))
OUT = ROOT / "results" / "natural_feedback_eval.json"
MAP = {"UR1": "rephrase", "UR2": "wrong_or_ungrounded", "UR3": "wrong_or_ungrounded", "UR4": "not_specific",
       "UR5": "thanks_or_praise"}
PER_CATEGORY = 500    # sample size per category (balanced, seed 0)
MAX_CHARS = 300       # longer turns are usually a new prompt pasted in, not a reaction


def download() -> list[Path]:
    from huggingface_hub import HfApi, hf_hub_download
    hf_hub_download("shachardon/naturally_occurring_feedback", "train.csv", repo_type="dataset", local_dir=DIR)
    files = [s.rfilename for s in HfApi().dataset_info("lmsys/lmsys-chat-1m").siblings
             if s.rfilename.endswith(".parquet")]
    return [Path(hf_hub_download("lmsys/lmsys-chat-1m", f, repo_type="dataset", local_dir=DIR / "lmsys"))
            for f in files]


def extract(parquets: list[Path]) -> list[dict]:
    """The user's feedback message of each labelled turn (English, short), sampled per category."""
    import pyarrow.parquet as pq
    with (DIR / "train.csv").open() as f:
        labels = {r["conversation_id"]: r for r in csv.DictReader(f)}
    rows = []
    for p in parquets:
        t = pq.read_table(p, columns=["conversation_id", "conversation", "language"]).to_pylist()
        for conv in t:
            lab = labels.get(conv["conversation_id"])
            if not lab or conv["language"] != "English":
                continue
            i = int(lab["feedback_turn"]) * 2      # the user turn right after the answer it reacts to
            turns = conv["conversation"]
            if i < len(turns) and turns[i]["role"] == "user" and 0 < len(turns[i]["content"]) <= MAX_CHARS:
                prev = turns[i - 2]["content"].strip()[:1000] if i >= 2 and turns[i - 2]["role"] == "user" else ""
                rows.append({"text": turns[i]["content"].strip(), "previous_question": prev,
                             "category": lab["category"], "label": lab["label"]})
    rng, sample = random.Random(0), []
    for cat in sorted(MAP):
        group = [r for r in rows if r["category"] == cat]
        sample += rng.sample(group, min(PER_CATEGORY, len(group)))
    with (DIR / "feedback_messages.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, ["text", "previous_question", "category", "label"])
        w.writeheader()
        w.writerows(sample)
    return sample


def evaluate(sample: list[dict]) -> dict:
    preds = fc.get_model().predict([r["text"] for r in sample], [r["previous_question"] for r in sample])
    per_cat = {}
    for cat in sorted(MAP):
        idx = [i for i, r in enumerate(sample) if r["category"] == cat]
        per_cat[cat] = {"expected": MAP[cat], "n": len(idx),
                        "type_agreement": round(sum(preds[i]["feedback_type"] == MAP[cat] for i in idx) / len(idx), 3),
                        "predicted": dict(Counter(preds[i]["feedback_type"] for i in idx).most_common())}
    want = {"1": "positive", "-1": "negative"}
    sentiment_ok = [p["sentiment"] == want[r["label"]] for r, p in zip(sample, preds)]
    return {"source": "shachardon/naturally_occurring_feedback + lmsys/lmsys-chat-1m (English, <= 300 chars)",
            "n": len(sample),
            "type_agreement": round(sum(p["feedback_type"] == MAP[r["category"]] for r, p in zip(sample, preds))
                                    / len(sample), 3),
            "sentiment_agreement": round(sum(sentiment_ok) / len(sample), 3),
            "negative_recall": round(sum(ok for ok, r in zip(sentiment_ok, sample) if r["label"] == "-1")
                                     / max(1, sum(r["label"] == "-1" for r in sample)), 3),
            "per_category": per_cat}


def as_split(rows: list[dict]) -> dict[str, list[str]]:
    """Real rows in the column layout of fc.load_split, with our labels."""
    want = {"1": "positive", "-1": "negative"}
    return {"text": [r["text"] for r in rows], "previous_question": [r["previous_question"] for r in rows],
            "feedback_type": [MAP[r["category"]] for r in rows], "sentiment": [want[r["label"]] for r in rows]}


def join(*splits: dict) -> dict:
    return {k: [v for s in splits for v in s[k]] for k in splits[0]}


def scores(model, split: dict) -> dict:
    """Type macro-F1 over the types present, type and sentiment agreement, rephrase recall."""
    from sklearn.metrics import f1_score
    pred = model.predict(split["text"], split["previous_question"])
    types, sents = [p["feedback_type"] for p in pred], [p["sentiment"] for p in pred]
    present = sorted(set(split["feedback_type"]))
    reph = [t == "rephrase" for t, y in zip(types, split["feedback_type"]) if y == "rephrase"]
    return {"type_macro_f1": round(f1_score(split["feedback_type"], types, labels=present, average="macro"), 3),
            "type_accuracy": round(sum(a == b for a, b in zip(types, split["feedback_type"])) / len(types), 3),
            "sentiment_accuracy": round(sum(a == b for a, b in zip(sents, split["sentiment"])) / len(sents), 3),
            "rephrase_recall": round(sum(reph) / len(reph), 3) if reph else None}


CANDIDATES = {   # name: (uses the real training messages, uses the previous question)
    "ours": (False, False), "ours + context": (False, True),
    "ours + real": (True, False), "ours + real + context": (True, True)}


def select_and_save(sample: list[dict]) -> dict:
    """Pick the served model fairly and save it.

    Real messages: 50% train, 25% validation, 25% test (seed 0). Each candidate gets a selection score = mean of
    (a) its type macro-F1 in 5-fold cross-validation on OUR training messages (real training messages added to
    every training fold when the candidate uses them) and (b) its type macro-F1 on the real VALIDATION set. The
    winner is refit on everything except the two test sets, saved as the served model, and scored once on our
    test set and the real test set. Selection uses a fixed C (=10, balanced) for speed; the refit picks C by CV.
    """
    import numpy as np
    from sklearn.model_selection import StratifiedKFold
    real = sample[:]
    random.Random(0).shuffle(real)
    n = len(real)
    r_train, r_val, r_test = (as_split(real[:n // 2]), as_split(real[n // 2:3 * n // 4]),
                              as_split(real[3 * n // 4:]))
    ours, ours_test = fc.load_split("train"), fc.load_split("test")
    pick = lambda s, idx: {k: [v[i] for i in idx] for k, v in s.items()}
    out = {"real_sizes": {"train": len(r_train["text"]), "validation": len(r_val["text"]), "test": len(r_test["text"])},
           "candidates": {}}
    for name, (use_real, ctx) in CANDIDATES.items():
        folds = []
        for tr_idx, va_idx in StratifiedKFold(5, shuffle=True, random_state=0).split(ours["text"], ours["feedback_type"]):
            fold_train = pick(ours, tr_idx)
            m = fc.train(join(fold_train, r_train) if use_real else fold_train, context=ctx, grid=False)
            folds.append(scores(m, pick(ours, va_idx))["type_macro_f1"])
        m = fc.train(join(ours, r_train) if use_real else ours, context=ctx, grid=False)
        val = scores(m, r_val)
        out["candidates"][name] = {"our_cv_type_macro_f1": round(float(np.mean(folds)), 3),
                                   "real_val_type_macro_f1": val["type_macro_f1"],
                                   "real_val_sentiment_accuracy": val["sentiment_accuracy"],
                                   "real_val_rephrase_recall": val["rephrase_recall"]}
        out["candidates"][name]["selection_score"] = round((np.mean(folds) + val["type_macro_f1"]) / 2, 3)
        print(name, out["candidates"][name])
    best = max(out["candidates"], key=lambda k: out["candidates"][k]["selection_score"])
    use_real, ctx = CANDIDATES[best]
    model = fc.train(join(ours, r_train, r_val) if use_real else ours, context=ctx)
    model.save()
    out["served"] = {"model": best, "our_test": scores(model, ours_test), "real_test": scores(model, r_test)}
    types, sents = Counter(r_test["feedback_type"]), Counter(r_test["sentiment"])
    out["real_test_constant_guess"] = {
        "type": types.most_common(1)[0][0], "type_accuracy": round(types.most_common(1)[0][1] / len(r_test["text"]), 3),
        "sentiment": sents.most_common(1)[0][0],
        "sentiment_accuracy": round(sents.most_common(1)[0][1] / len(r_test["text"]), 3)}
    print("served:", best, out["served"])
    return out


if __name__ == "__main__":
    DIR.mkdir(parents=True, exist_ok=True)
    cached = DIR / "feedback_messages.csv"
    if cached.exists():
        with cached.open() as f:
            sample = list(csv.DictReader(f))
    else:
        sample = extract(download())
    result = evaluate(sample)
    result["model_selection"] = select_and_save(sample)   # saves the chosen model to models/
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
