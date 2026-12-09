"""Offline answer evaluation with an LLM judge (module 4, "LLM as a judge").

For a fixed sample of ground-truth questions, each retrieval setup gives 5 chunks, the RAG prompt
writes an answer, and a judge LLM grades it on two things:
- relevance:    does the answer address the question?           RELEVANT / PARTLY_RELEVANT / NON_RELEVANT
- faithfulness: is every claim supported by the retrieved text,
                with the right year, scenario and numbers?       FAITHFUL / PARTLY_FAITHFUL / UNFAITHFUL

Answers and grades are cached (data/eval/answer_cache.json), so reruns are free.
The judge is checked by hand: data/eval/judge_review.md lists a sample to read.

Run:  docker compose up -d
      PYTHONPATH=src uv run python scripts/evaluate_answers.py
"""
import csv
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from coastal.hybrid import POOL, RERANK_POOL, rrf
from coastal.ingest import load_chunks
from coastal.rag import answer, build_context
from coastal.rerank import rerank
from coastal.search_qdrant import QdrantSearch
from coastal.search_v1 import KeywordSearch

ROOT = Path(__file__).resolve().parents[1]
GT = ROOT / "data" / "eval" / "ground_truth.csv"
CACHE = ROOT / "data" / "eval" / "answer_cache.json"
RERANK_CACHE = ROOT / "data" / "eval" / "rerank_cache.json"
REVIEW = ROOT / "data" / "eval" / "judge_review.md"
RESULTS = ROOT / "results" / "answer_eval.json"
N_SAMPLE = 100
SEED = 42
K = 5
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-4.1-mini")   # gpt-4o-mini missed a 2150-as-2100 error (scripts/test_judge.py)

JUDGE_PROMPT = """You are an expert evaluator for a question-answering system built on IPCC climate reports.
Grade the ANSWER using the QUESTION and the CONTEXT that the system retrieved.

relevance:
- RELEVANT: directly answers the question.
- PARTLY_RELEVANT: answers part of it, or mostly talks around it.
- NON_RELEVANT: does not answer it (a correct "the excerpts do not answer this" counts as NON_RELEVANT).

faithfulness (check every claim against the CONTEXT; judge ONLY support here, not completeness:
an answer that is short, incomplete or off-topic can still be FAITHFUL):
- FAITHFUL: every claim is supported by the CONTEXT, with the same numbers, years, scenarios and confidence.
- PARTLY_FAITHFUL: mostly supported, but at least one claim is missing from the CONTEXT or changes
  a number, year, scenario or confidence level (e.g. a 2150 value presented as 2100).
- UNFAITHFUL: the main claims are not supported by the CONTEXT.
  A refusal that says the context does not contain the answer is FAITHFUL.

QUESTION: {question}

CONTEXT:
{context}

ANSWER:
{answer}

First list each factual claim of the ANSWER and say whether the CONTEXT supports it (quote the number,
year and scenario from the CONTEXT). Then grade.

Return JSON: {{"claims": [{{"claim": "...", "supported": true}}], "relevance": "...", "faithfulness": "...",
"explanation": "one or two sentences"}}"""
JUDGE_VERSION = f"judge_v2_{JUDGE_MODEL}"   # v1 mixed completeness into faithfulness (found by hand check); v2 checks claim by claim

load_dotenv()
client = OpenAI()


def judge(question: str, chunks: list[dict], ans: str) -> dict:
    reply = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(
            question=question, context=build_context(chunks), answer=ans)}],
        response_format={"type": "json_object"},
        temperature=0,
    )
    return json.loads(reply.choices[0].message.content)


def main():
    questions = list(csv.DictReader(GT.open()))
    sample = random.Random(SEED).sample(questions, N_SAMPLE)
    texts = [q["question"] for q in sample]

    chunks = load_chunks()
    by_id = {c["id"]: c for c in chunks}
    keyword = KeywordSearch(chunks)
    qdrant = QdrantSearch()
    kw = [keyword.search(t, k=POOL) for t in texts]
    vec = qdrant.search_many(texts, k=POOL)

    rr_cache = json.loads(RERANK_CACHE.read_text()) if RERANK_CACHE.exists() else {}
    def reranked(i):
        if texts[i] not in rr_cache:
            rr_cache[texts[i]] = [c["id"] for c in rerank(texts[i], rrf(kw[i], vec[i], k=RERANK_POOL), k=K)]
        return [by_id[j] for j in rr_cache[texts[i]]]

    setups = {
        "v1_keyword": [a[:K] for a in kw],
        "v3_hybrid": [rrf(a, b, k=K) for a, b in zip(kw, vec)],
        "v3_hybrid_rerank": [reranked(i) for i in range(len(texts))],
    }
    RERANK_CACHE.write_text(json.dumps(rr_cache, indent=1))

    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}

    def run(job):
        name, i = job
        key = f"{name}||{texts[i]}"
        ctx = setups[name][i]
        if key not in cache:
            cache[key] = {"answer": answer(texts[i], ctx), "chunks": [c["id"] for c in ctx]}
        if JUDGE_VERSION not in cache[key]:
            cache[key][JUDGE_VERSION] = judge(texts[i], ctx, cache[key]["answer"])
        return key

    jobs = [(name, i) for name in setups for i in range(len(texts))]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(run, jobs))
    CACHE.write_text(json.dumps(cache, indent=1))

    out = {}
    for name in setups:
        grades = [{**cache[f"{name}||{t}"][JUDGE_VERSION], "answer": cache[f"{name}||{t}"]["answer"]} for t in texts]
        n = len(grades)

        def share(field, value, grades=grades, n=n):
            return round(sum(g.get(field) == value for g in grades) / n, 3)

        out[name] = {
            "relevant": share("relevance", "RELEVANT"),
            "partly_relevant": share("relevance", "PARTLY_RELEVANT"),
            "non_relevant": share("relevance", "NON_RELEVANT"),
            "faithful": share("faithfulness", "FAITHFUL"),
            "partly_faithful": share("faithfulness", "PARTLY_FAITHFUL"),
            "unfaithful": share("faithfulness", "UNFAITHFUL"),
            # full refusal = the answer only says the excerpts do not answer (partial answers may also contain the phrase)
            "refusals": round(sum(g["answer"].strip().startswith("The IPCC excerpts I found do not answer this")
                                  for g in grades) / n, 3),
            "n_questions": n,
        }
        m = out[name]
        print(f"{name:18s} relevant={m['relevant']:.2f} partly={m['partly_relevant']:.2f} "
              f"| faithful={m['faithful']:.2f} partly={m['partly_faithful']:.2f} unfaithful={m['unfaithful']:.2f} "
              f"| refusals={m['refusals']:.2f}")
    out["judge"] = {"model": JUDGE_MODEL, "version": JUDGE_VERSION}
    RESULTS.write_text(json.dumps(out, indent=2))

    # Sample for checking the judge by hand.
    rng = random.Random(SEED + 1)
    lines = ["# Judge review sample (hybrid setup)\n", "Mark each grade as agree / disagree.\n"]
    for t in rng.sample(texts, 15):
        g = {**cache[f"v3_hybrid||{t}"], **cache[f"v3_hybrid||{t}"][JUDGE_VERSION]}
        lines += [f"## {t}\n", f"**Answer:** {g['answer']}\n",
                  f"**Judge:** {g['relevance']} / {g['faithfulness']} — {g['explanation']}\n",
                  f"**Chunks:** {', '.join(g['chunks'])}\n", "**My check:** \n"]
    REVIEW.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
