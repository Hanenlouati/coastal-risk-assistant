"""Re-ranking: a second, stronger pass over the top candidates of hybrid search.

Retrieval (keyword + vector) is fast but rough; the re-ranker reads the question and each candidate
and re-orders them by how well they answer it. Here the re-ranker is an LLM (listwise ranking):
it sees the question and N numbered passages and returns the passage numbers, best first.

A cross-encoder (e.g. bge-reranker) is the usual cheaper alternative; an LLM keeps the setup simple.
"""
import json

from coastal import llm

MODEL = llm.FAST_MODEL   # the published re-ranker scores were produced with gpt-4o-mini
MAX_WORDS = 120          # each passage is truncated to keep the prompt short and cheap

PROMPT = """You rank passages from IPCC reports for a search engine.
Question: {question}

Passages:
{passages}

Rank ALL passages from most to least useful for answering the question.
Return the passage numbers, best first."""

RANKING_SCHEMA = {"type": "json_schema", "schema": {
    "type": "object",
    "properties": {"ranking": {"type": "array", "items": {"type": "integer"}}},
    "required": ["ranking"],
    "additionalProperties": False,
}}


def rerank(question: str, candidates: list[dict], k: int = 5) -> list[dict]:
    passages = "\n\n".join(
        f"[{i}] ({c['doc']}, p.{c['page']}) " + " ".join(c["text"].split()[:MAX_WORDS])
        for i, c in enumerate(candidates)
    )
    reply = llm.create(
        MODEL, max_tokens=4000,
        messages=[{"role": "user", "content": PROMPT.format(question=question, passages=passages)}],
        output_config={"format": RANKING_SCHEMA},
    )
    try:
        order = json.loads(llm.text_of(reply))["ranking"]
        order = [int(i) for i in order if 0 <= int(i) < len(candidates)]
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        order = []
    seen, ranked = set(), []
    for i in order + list(range(len(candidates))):   # fall back to the original order for anything missing
        if i not in seen:
            seen.add(i)
            ranked.append(candidates[i])
    return ranked[:k]
