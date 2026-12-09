"""Build files to read the ground-truth questions and see where search fails.

Writes:
- review/questions_review.csv : every question, its source chunk (start), and whether the tuned
  hybrid search found it (exact / overlap / page), plus what it returned first.
- review/misses.md            : the questions search missed, with the source text next to the
  first result, easy to read.
Run:  PYTHONPATH=src uv run python scripts/build_review.py
"""
import csv
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from evaluate_retrieval import _split  # noqa: E402

from coastal.embeddings import vectors_path  # noqa: E402
from coastal.hybrid import TUNED, weighted_rrf  # noqa: E402
from coastal.ingest import load_chunks  # noqa: E402
from coastal.search_qdrant import QdrantSearch  # noqa: E402
from coastal.search_v1 import KeywordSearch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GT = ROOT / "data" / "eval" / "ground_truth.csv"
QEMB = vectors_path("question_embeddings", ROOT / "data" / "eval")
OUT = ROOT / "review"
VAGUE = ("the text", "the passage", "this section", "the chapter", "the report", "mentioned", "described", "discussed", "according to")


def excerpt(text, n=60):
    w = text.split()
    return " ".join(w[:n]) + (" ..." if len(w) > n else "")


def main():
    questions = list(csv.DictReader(GT.open()))
    chunks = load_chunks()
    by_id = {c["id"]: c for c in chunks}
    keyword = KeywordSearch(chunks)
    kw = [keyword.search(q["question"], k=TUNED["pool"]) for q in questions]
    vec = QdrantSearch().search_vectors(np.load(QEMB), k=TUNED["pool"])
    rows, misses = [], []
    for q, a, b in zip(questions, kw, vec):
        top = weighted_rrf(a, b, **TUNED)
        ids = [r["id"] for r in top]
        base, c = _split(q["chunk_id"])
        exact = q["chunk_id"] in ids
        overlap = any(_split(i)[0] == base and abs(_split(i)[1] - c) <= 1 for i in ids)
        page = any(r["doc"] == q["doc"] and str(r["page"]) == q["page"] for r in top)
        vague = any(v in q["question"].lower() for v in VAGUE)
        row = {"question": q["question"], "source_chunk": q["chunk_id"], "doc": q["doc"], "page": q["page"],
               "found_exact": exact, "found_overlap": overlap, "found_page": page, "vague_wording": vague,
               "first_result": ids[0], "source_start": excerpt(by_id[q["chunk_id"]]["text"], 40)}
        rows.append(row)
        if not overlap:
            misses.append((q, top))
    OUT.mkdir(exist_ok=True)
    with (OUT / "questions_review.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    lines = ["# Questions that search missed (tuned hybrid, top 5)\n",
             f"{len(misses)} of {n} questions: neither the source chunk nor its neighbour was in the top 5.\n",
             "For each one, ask: is the question clear on its own? Would a real user ask it?",
             "Is the first result a good answer anyway?\n"]
    for q, top in random.Random(0).sample(misses, min(40, len(misses))):
        src = by_id[q["chunk_id"]]
        lines += [f"## {q['question']}\n",
                  f"**Source** ({src['doc']}, p.{src['page']}): {excerpt(src['text'])}\n",
                  f"**First result** ({top[0]['doc']}, p.{top[0]['page']}): {excerpt(top[0]['text'])}\n",
                  "**My verdict:** bad question / search miss / first result also answers\n"]
    (OUT / "misses.md").write_text("\n".join(lines))
    print(f"{n} questions, {len(misses)} missed (overlap); vague wording in "
          f"{sum(r['vague_wording'] for r in rows)} questions")


if __name__ == "__main__":
    main()
