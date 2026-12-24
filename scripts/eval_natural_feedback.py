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

    PYTHONPATH=src uv run python scripts/eval_natural_feedback.py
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
                rows.append({"text": turns[i]["content"].strip(), "category": lab["category"], "label": lab["label"]})
    rng, sample = random.Random(0), []
    for cat in sorted(MAP):
        group = [r for r in rows if r["category"] == cat]
        sample += rng.sample(group, min(PER_CATEGORY, len(group)))
    with (DIR / "feedback_messages.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, ["text", "category", "label"])
        w.writeheader()
        w.writerows(sample)
    return sample


def evaluate(sample: list[dict]) -> dict:
    preds = fc.get_model().predict([r["text"] for r in sample])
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


if __name__ == "__main__":
    DIR.mkdir(parents=True, exist_ok=True)
    cached = DIR / "feedback_messages.csv"
    if cached.exists():
        with cached.open() as f:
            sample = list(csv.DictReader(f))
    else:
        sample = extract(download())
    result = evaluate(sample)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
