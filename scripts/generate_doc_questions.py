"""doc2query: write 3 questions per chunk, to index as a 'questions' field next to the passage text.

Same idea as the LLM Zoomcamp FAQ index (a question field and an answer field with their own boosts), for documents
that have no questions of their own. Generated with Claude Haiku and a different prompt from the one that wrote the
evaluation questions (gpt-4o-mini), to limit style leakage. Cached: data/processed/doc_questions.json.

    PYTHONPATH=src uv run python scripts/generate_doc_questions.py      # ~1,200 chunks, about $0.15
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from coastal import llm  # noqa: E402

OUT = ROOT / "data" / "processed" / "doc_questions.json"
PROMPT = """Here is a passage from a document on sea level, coastal flooding or climate risk.
List 3 short, different questions a reader might type into a search box that this passage answers.
Use plain words a non-expert would use; do not copy long phrases from the passage.

PASSAGE:
{text}"""
SCHEMA = {"type": "json_schema", "schema": {
    "type": "object", "properties": {"questions": {"type": "array", "items": {"type": "string"}}},
    "required": ["questions"], "additionalProperties": False}}


def main():
    chunks = json.loads((ROOT / "data" / "processed" / "chunks.json").read_text()) + \
        json.loads((ROOT / "data" / "processed" / "papers_chunks.json").read_text())
    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    cost = [0.0]

    def one(c):
        if c["id"] in done:
            return
        r = llm.create(llm.FAST_MODEL, max_tokens=1000, output_config={"format": SCHEMA},
                       messages=[{"role": "user", "content": PROMPT.format(text=c["text"])}])
        done[c["id"]] = json.loads(llm.text_of(r))["questions"][:3]
        cost[0] += llm.cost_usd(llm.FAST_MODEL, llm.usage_of(r)) or 0

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(one, chunks))
    OUT.write_text(json.dumps(done, ensure_ascii=False, indent=0))
    print(f"{len(done)} chunks with questions, cost ${cost[0]:.3f}")


if __name__ == "__main__":
    main()
