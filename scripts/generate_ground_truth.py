"""Ground truth for retrieval evaluation (module 4: A -> Q*).

For a random sample of chunks, an LLM writes questions that the chunk answers.
Each question keeps the id of its source chunk: that is the "relevant document"
used later to compute Hit Rate and MRR.

Calls run in parallel with ThreadPoolExecutor (LLM calls are I/O-bound).
Run:  PYTHONPATH=src uv run python scripts/generate_ground_truth.py
"""
import csv
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from coastal.ingest import load_chunks

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "eval" / "ground_truth.csv"
N_CHUNKS = 100
N_QUESTIONS = 5
MODEL = "gpt-4o-mini"
SEED = 42

PROMPT = """You are helping evaluate a search engine over IPCC reports on sea-level rise and coastal flooding.
Write {n} questions that a policy maker, journalist or coastal engineer might ask,
which are answered by the passage below.
Rules:
- Use your own words; do not copy long phrases from the passage.
- Each question must be answerable from this passage alone.
- Keep each question short (under 20 words).
Return JSON: {{"questions": ["...", "..."]}}

Passage ({doc}, page {page}):
{text}"""

load_dotenv()
client = OpenAI()


def questions_for(chunk: dict) -> list[dict]:
    reply = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": PROMPT.format(n=N_QUESTIONS, **chunk)}],
        response_format={"type": "json_object"},
        temperature=0.7,
    )
    questions = json.loads(reply.choices[0].message.content).get("questions", [])
    return [{"question": q.strip(), "chunk_id": chunk["id"], "doc": chunk["doc"], "page": chunk["page"]}
            for q in questions if q.strip()]


def main():
    chunks = load_chunks()
    sample = random.Random(SEED).sample(chunks, N_CHUNKS)
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = [row for batch in pool.map(questions_for, sample) for row in batch]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "chunk_id", "doc", "page"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} questions from {N_CHUNKS} chunks -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
