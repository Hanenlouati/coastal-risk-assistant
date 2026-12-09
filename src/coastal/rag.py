"""RAG: retrieve IPCC chunks, then let an LLM answer from them only, with page citations.

    PYTHONPATH=src uv run python -m coastal.rag "How much will sea level rise by 2100 under SSP5-8.5?"
"""
import sys

from coastal import llm

MODEL = llm.FAST_MODEL   # the published v1-v3 answer scores were produced with gpt-4o-mini

SHORT_NAMES = {
    "IPCC_AR6_WGI_SPM": "AR6 WGI SPM",
    "IPCC_AR6_WGI_Chapter09": "AR6 WGI Ch.9",
    "08_SROCC_Ch04_FINAL": "SROCC Ch.4",
}

PROMPT = """You are a coastal climate-risk assistant. Answer the QUESTION using only the CONTEXT,
which contains excerpts from IPCC reports.

Rules:
- Use only facts from the CONTEXT. Do not add outside knowledge.
- Cite the source after each fact, like [SROCC Ch.4, p.12].
- Numbers must keep the year, scenario (e.g. SSP5-8.5) and baseline they have in the CONTEXT.
  If the CONTEXT gives a number for a different year than asked, say so instead of using it.
- Keep the IPCC confidence/likelihood wording when the context gives it (e.g. "high confidence", "likely").
- If the CONTEXT does not contain the answer, say: "The IPCC excerpts I found do not answer this."
- Answer in at most 5 sentences.

QUESTION: {question}

CONTEXT:
{context}"""

def cite(chunk: dict) -> str:
    return f"{SHORT_NAMES.get(chunk['doc'], chunk['doc'])}, p.{chunk['page']}"


def build_context(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{cite(c)}]\n{c['text']}" for c in chunks)


def generate(question: str, chunks: list[dict], model: str = MODEL) -> tuple[str, dict]:
    """The answer and its token usage."""
    reply = llm.create(
        model, max_tokens=4000,
        messages=[{"role": "user", "content": PROMPT.format(question=question, context=build_context(chunks))}],
    )
    if reply.stop_reason == "refusal":
        return "I can't answer this request.", llm.usage_of(reply)
    return llm.text_of(reply), llm.usage_of(reply)


def answer(question: str, chunks: list[dict], model: str = MODEL) -> str:
    return generate(question, chunks, model)[0]


if __name__ == "__main__":
    from coastal.hybrid import HybridSearch

    question = " ".join(sys.argv[1:]) or "How much will global mean sea level rise by 2100 under SSP5-8.5?"
    chunks = HybridSearch().search(question, k=5)
    print(answer(question, chunks))
    print("\nSources:", "; ".join(cite(c) for c in chunks))
