"""Clean the generated test questions before measuring search on them.

Two problems found by reading the misses (review/misses.md):
1. Source chunks that are table / figure residue: the PDF reader turns tables into number soup,
   so questions about them test the PDF parser, not search.
2. Questions that only make sense next to the passage ("described in the text", "this study"):
   a real user would never ask them.

One LLM call per source chunk (100 calls) labels the chunk type and checks each of its 5 questions.
Nothing is rewritten: questions are only kept or removed, and every removal is logged with its reason.

Decision after reading the LLM labels by hand:
- REMOVE only questions whose wording points at the passage (word list below). Clearly not real user questions.
- KEEP questions from table/figure chunks: they are often the most important questions
  ("Antarctic contribution by 2100?") and other prose chunks answer them. Removing them would hide hard cases.
  They are tagged, and judged retrieval (scripts/judge_retrieval.py) evaluates them fairly.
- The LLM "standalone" flag is logged but NOT used: by hand it was too strict
  (e.g. "How did Hurricane Sandy influence managed retreat in Staten Island?" was flagged).

Run:  PYTHONPATH=src uv run python scripts/clean_ground_truth.py
"""
import csv
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from coastal.ingest import load_chunks

ROOT = Path(__file__).resolve().parents[1]
GT = ROOT / "data" / "eval" / "ground_truth.csv"
CLEAN = ROOT / "data" / "eval" / "ground_truth_clean.csv"
LOG = ROOT / "data" / "eval" / "cleaning_log.json"
MODEL = "gpt-4.1-mini"

PROMPT = """You check test questions for a search engine over IPCC climate reports.

PASSAGE (extracted from a PDF):
{passage}

1. chunk_type: is the PASSAGE mostly readable sentences ("prose"), or mostly table / figure residue
   (numbers, axis labels, broken cells) that a reader cannot follow ("table_or_figure")?

2. For each QUESTION, standalone = true if a user who has NOT seen the passage could ask it and it is
   clear on its own. false if it points at the passage ("in the text", "this study", "the table",
   "mentioned", "the authors") or is too unclear to search for.

QUESTIONS:
{questions}

Return JSON: {{"chunk_type": "prose" | "table_or_figure",
"questions": [{{"n": 1, "standalone": true, "reason": "short"}}, ...]}}"""

VAGUE = ("in the text", "the passage", "this section", "this study", "the authors", "mentioned", "described in",
         "discussed", "according to the", "the chapter", "the report")

load_dotenv()
client = OpenAI()


def check(chunk, qs):
    listed = "\n".join(f"{i}. {q['question']}" for i, q in enumerate(qs, start=1))
    reply = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": PROMPT.format(passage=chunk["text"], questions=listed)}],
        response_format={"type": "json_object"},
        temperature=0,
    )
    return json.loads(reply.choices[0].message.content)


def main():
    questions = list(csv.DictReader(GT.open()))
    by_chunk = defaultdict(list)
    for q in questions:
        by_chunk[q["chunk_id"]].append(q)
    chunks = {c["id"]: c for c in load_chunks()}

    log = json.loads(LOG.read_text()) if LOG.exists() else {}
    todo = [cid for cid in by_chunk if cid not in log]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for cid, res in zip(todo, pool.map(lambda c: check(chunks[c], by_chunk[c]), todo)):
            log[cid] = res
    LOG.write_text(json.dumps(log, indent=1))

    kept, removed = [], defaultdict(list)
    for cid, qs in by_chunk.items():
        res = log[cid]
        for q in qs:
            if any(w in q["question"].lower() for w in VAGUE):
                removed["points_at_passage"].append(q["question"])
            else:
                kept.append({**q, "source_type": res.get("chunk_type", "prose")})

    with CLEAN.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(questions[0]) + ["source_type"])
        w.writeheader()
        w.writerows(kept)
    summary = {"original": len(questions), "kept": len(kept),
               "kept_from_table_or_figure_chunks": sum(q["source_type"] == "table_or_figure" for q in kept),
               "removed": {k: len(v) for k, v in removed.items()}, "examples": {k: v[:10] for k, v in removed.items()}}
    (ROOT / "results" / "ground_truth_cleaning.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("original", "kept", "kept_from_table_or_figure_chunks", "removed")}))
    for k, v in removed.items():
        print(f"\n{k}:")
        for x in v:
            print("  -", x)


if __name__ == "__main__":
    main()
