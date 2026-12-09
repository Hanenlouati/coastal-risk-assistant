"""Compare the two embedders on the same IPCC test questions (no API calls).

OpenAI text-embedding-3-small (saved vectors from the v2-v3 experiments) vs local BAAI/bge-small-en-v1.5
(fastembed, ONNX). Same 500 questions, same train/test split as scripts/tune_hybrid.py (by source chunk),
same metrics; vector-only and hybrid (weighted RRF with the tuned settings and the hand-picked ones).
Exact brute-force search in NumPy for both, so only the embedder differs.

    PYTHONPATH=src uv run python scripts/compare_embedders.py   -> results/embedder_comparison.json
"""
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from evaluate_retrieval import metrics  # noqa: E402
from tune_hybrid import DEFAULT, SEED, TEST_SHARE  # noqa: E402

from coastal import embeddings  # noqa: E402
from coastal.hybrid import TUNED, weighted_rrf  # noqa: E402
from coastal.ingest import load_chunks  # noqa: E402
from coastal.search_v1 import KeywordSearch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GT = ROOT / "data" / "eval" / "ground_truth.csv"
OUT = ROOT / "results" / "embedder_comparison.json"
POOL = 50


def top_lists(chunks, chunk_vecs, q_vecs, k=POOL):
    scores = q_vecs @ chunk_vecs.T
    return [[chunks[i] for i in row] for row in np.argsort(-scores, axis=1)[:, :k]]


def main():
    questions = list(csv.DictReader(GT.open()))
    texts = [q["question"] for q in questions]
    chunks = load_chunks()
    keyword = KeywordSearch(chunks)
    kw = [keyword.search(t, k=POOL) for t in texts]

    chunk_ids = sorted({q["chunk_id"] for q in questions})
    random.Random(SEED).shuffle(chunk_ids)
    test_chunks = set(chunk_ids[: int(len(chunk_ids) * TEST_SHARE)])
    test = [i for i, q in enumerate(questions) if q["chunk_id"] in test_chunks]
    pick = lambda xs: [xs[i] for i in test]

    out = {"n_test": len(test), "keyword_only": metrics(pick(questions), [r[:5] for r in pick(kw)])}
    for name in ("openai", "bge-small"):
        chunk_vecs = np.load(embeddings.vectors_path("embeddings", embedder=name))
        qpath = embeddings.vectors_path("question_embeddings", ROOT / "data" / "eval", embedder=name)
        if not qpath.exists():
            if name != embeddings.EMBEDDER:
                raise SystemExit(f"{qpath.name} missing; run with EMBEDDER={name} once to create it")
            np.save(qpath, embeddings.embed(texts, kind="query"))
        vec = top_lists(chunks, chunk_vecs, np.load(qpath))
        out[name] = {
            "dims": int(chunk_vecs.shape[1]),
            "vector_only": metrics(pick(questions), [r[:5] for r in pick(vec)]),
            "hybrid_hand_picked": metrics(pick(questions), [weighted_rrf(a, b, **DEFAULT) for a, b in zip(pick(kw), pick(vec))]),
            "hybrid_tuned": metrics(pick(questions), [weighted_rrf(a, b, **TUNED) for a, b in zip(pick(kw), pick(vec))]),
        }
    OUT.write_text(json.dumps(out, indent=2))

    print(f"test questions: {len(test)}")
    rows = [("keyword only", out["keyword_only"])]
    for name in ("openai", "bge-small"):
        rows += [(f"{name} {kind}", out[name][kind]) for kind in ("vector_only", "hybrid_hand_picked", "hybrid_tuned")]
    for label, m in rows:
        print(f"{label:32s} exact Hit@5={m['hit_rate']:.3f} MRR={m['mrr']:.3f} | "
              f"overlap Hit@5={m['overlap_hit_rate']:.3f} MRR={m['overlap_mrr']:.3f} | page Hit@5={m['page_hit_rate']:.3f}")


if __name__ == "__main__":
    main()
