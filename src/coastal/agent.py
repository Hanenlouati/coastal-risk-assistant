"""v4: an agent. The LLM decides which tool to call, reads the result, and repeats until it can answer.

Tools:
- search_ipcc: hybrid search over the IPCC reports (v3)
- search_papers: hybrid search over research papers on Italian coastal flooding (coastal/papers.py)
- flood_metrics: my Lecce coastal-flooding results (area, depth, volume; data/public/lecce_flood_results.csv)
- web_search:  Tavily web search, for recent events and local places the reports don't cover
               (needs TAVILY_API_KEY in .env; without it the tool says so and the agent must cope)

    PYTHONPATH=src uv run python -m coastal.agent "Which areas near Lecce flooded this year?"
"""
import json
import os
import sys
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

import httpx

from coastal import llm
from coastal.rag import cite

MODEL = os.getenv("AGENT_MODEL", llm.FAST_MODEL)
MAX_TOKENS = 8000  # per LLM call (includes the model's thinking)
MAX_STEPS = 6  # tool rounds before we force an answer

SYSTEM = """You are a coastal climate-risk assistant. Today is {today}. You have tools; decide which ones the question needs.

- search_ipcc: IPCC reports (AR6 WGI Summary for Policymakers, AR6 WGI Ch.9, SROCC Ch.4).
  Use it for climate science: sea-level rise, projections, scenarios, causes, adaptation options.
  The reports are global: they rarely name small regions or cities, and they stop at 2021.
- search_papers: research papers on coastal flooding in Italy: Lecce / Puglia (Adriatic) flood hazard
  and dune breaches, inundation scenarios for Italian coasts, coastal vulnerability of Italian coasts,
  a European database of past coastal floods, extreme sea levels, flood-model methods (bathtub,
  roughness). Use it for Italian places, local flood maps and modelling questions.
- flood_metrics: numbers from my Lecce coastal-flooding model: flooded area (km2), mean and
  maximum flood depth (m) and flood volume, for the 100-year extreme sea level (storms) and for mean
  sea level (permanent flooding), SSP2-4.5 and SSP5-8.5, 2020/2040/2060/2080, with or without
  vertical land movement (land subsidence). Use it for any "how much / how deep / how large" question
  about flooding on the Lecce coast. You can call it once and compare rows yourself.
- web_search: the web. Use it for recent events, news, specific places (towns, regions), and
  anything after 2021.
- You may call tools several times, with different queries, and combine both sources.
- If a tool returns ERROR, do not call it again with the same query.
- Anything that could relate to sea level, coasts, flooding, climate, its impacts on people, or
  adaptation (including governance, participation, migration, relocation, islands, flood models) is in
  scope: search before answering. Only if the question is clearly unrelated (recipes, poems,
  restaurants), say in one sentence that you only help with coastal climate risk, and call no tools.
- Never answer a factual question without searching first.
- If you are not sure which source has the answer, call search_ipcc and search_papers together
  (several tool calls in one turn).
- Don't use web_search for climate science the IPCC reports cover, unless the question asks for
  something recent or local.

Answer rules:
- Use only facts from tool results. Do not answer from your own memory.
- Cite after each fact: IPCC as [SROCC Ch.4, p.12], papers as [Mannarini et al. 2025 (Lecce), p.4],
  flood numbers as [Lecce flood model],
  web as [web: example.com].
- Numbers keep their year, scenario (e.g. SSP5-8.5) and baseline. IPCC passages often give several
  years side by side (2050, 2100, 2150): before using a number, check which year it belongs to.
  If you only find a number for a different year or place than asked, say so.
- If the tools don't give the answer, say what is missing instead of guessing.
- At most 6 sentences."""

_TOOL_SPECS = [  # name, description, JSON-schema parameters
    {"type": "function", "function": {
        "name": "search_ipcc",
        "description": "Search IPCC report excerpts on sea level, ocean and coastal climate risk. Returns 5 passages with citations.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Search query in English"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "search_papers",
        "description": "Search research papers on coastal flooding in Italy (Lecce/Puglia, Italian coasts), past European coastal floods, extreme sea levels and flood-model methods. Returns 5 passages with citations.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Search query in English (one paper is in Italian)"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "flood_metrics",
        "description": ("Flood results for the Lecce coast (Italy) from my coastal-flooding model: flooded area (km2), "
                        "mean depth (m), max depth (m) and volume (million m3), by sea level, scenario, land subsidence "
                        "and year. Leave a filter empty to get all matching rows."),
        "parameters": {"type": "object", "properties": {
            "sea_level": {"type": "string", "enum": ["extreme", "mean"],
                          "description": "extreme = 100-year storm event; mean = permanent sea-level rise"},
            "scenario": {"type": "string", "enum": ["SSP2-4.5", "SSP5-8.5"]},
            "vertical_land_movement": {"type": "string", "enum": ["with", "without"],
                                       "description": "with = includes land subsidence (default in the study maps)"},
            "year": {"type": "integer", "enum": [2020, 2040, 2060, 2080]}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "web_search",
        "description": "Search the web for recent news, events and information about specific places. Returns 5 results.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Search query"}},
            "required": ["query"]}}},
]
TOOLS = [{"name": t["function"]["name"], "description": t["function"]["description"],
          "input_schema": t["function"]["parameters"]} for t in _TOOL_SPECS]   # Claude tool format

_hybrid = None


def search_ipcc(query: str) -> tuple[str, list[str]]:
    global _hybrid
    if _hybrid is None:
        from coastal.hybrid import HybridSearch
        _hybrid = HybridSearch()
    chunks = _hybrid.search(query, k=5)
    return "\n\n".join(f"[{cite(c)}]\n{c['text']}" for c in chunks), [c["id"] for c in chunks]


_papers = None


def search_papers(query: str) -> tuple[str, list[str]]:
    global _papers
    if _papers is None:
        from coastal.papers import PaperSearch
        _papers = PaperSearch()
    from coastal.papers import cite_paper
    chunks = _papers.search(query, k=5)
    return "\n\n".join(f"[{cite_paper(c)}]\n{c['text']}" for c in chunks), [c["id"] for c in chunks]


FLOOD_CSV = Path(__file__).resolve().parents[2] / "data" / "public" / "lecce_flood_results.csv"
FLOOD_NOTE = """Source: my coastal-flooding model of the Lecce coast (github.com/Hanenlouati/coastal-flooding, v1).
Cite as [Lecce flood model]. Enhanced bathtub on a 1 m terrain model: only cells connected to the sea flood,
and depth is reduced by terrain friction (slope x land-cover roughness). Sea levels: AdriaClimPlus projections
(mean sea level; 100-year extreme sea level with storm surge and waves). Coast from Torre Rinalda to Frigole;
hot spots: Idume and the Acquatina lagoon. Projections stop at 2080."""


def flood_metrics(sea_level: str | None = None, scenario: str | None = None,
                  vertical_land_movement: str | None = None, year: int | None = None) -> str:
    import csv
    wanted = {"sea_level": sea_level, "scenario": scenario,
              "vertical_land_movement": vertical_land_movement, "year": year}
    rows = [r for r in csv.DictReader(FLOOD_CSV.open())
            if all(v in (None, "") or str(r[k]) == str(v) for k, v in wanted.items())]
    if not rows:
        return "No rows for these filters. " + FLOOD_NOTE
    cols = list(rows[0])
    return FLOOD_NOTE + "\n\n" + "\n".join([",".join(cols)] + [",".join(r[c] for c in cols) for r in rows])


def web_search(query: str) -> str:
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        return "ERROR: web search is not available (no TAVILY_API_KEY configured)."
    r = httpx.post("https://api.tavily.com/search",
                   headers={"Authorization": f"Bearer {key}"},
                   json={"query": query, "max_results": 5, "search_depth": "basic"}, timeout=30)
    r.raise_for_status()
    results = r.json().get("results", [])
    if not results:
        return "No web results."
    return "\n\n".join(f"[web: {urlparse(x['url']).netloc}] {x.get('title', '')}\n{x['url']}\n{x.get('content', '')}"
                       for x in results)


FUNCTIONS = {"search_ipcc": search_ipcc, "search_papers": search_papers,
             "flood_metrics": flood_metrics, "web_search": web_search}


def warm_up():
    """Load both search indexes once (call before running the agent from several threads)."""
    search_ipcc("sea level")
    search_papers("Lecce")


def run(question: str, model: str = MODEL, verbose: bool = False) -> dict:
    """Returns {"answer", "steps": [{"tool", "query", "result", "ids"}], "llm_calls", "usage"}."""
    system = SYSTEM.format(today=date.today().isoformat())
    messages = [{"role": "user", "content": question}]
    steps, usage = [], {"input_tokens": 0, "output_tokens": 0}

    def done(answer: str, llm_calls: int) -> dict:
        return {"answer": answer, "steps": steps, "llm_calls": llm_calls, "usage": usage}

    for llm_calls in range(1, MAX_STEPS + 2):
        last = llm_calls > MAX_STEPS            # last round: no more tools, answer with what we have
        response = llm.create(model, system=system, messages=messages, max_tokens=MAX_TOKENS,
                              tools=TOOLS, tool_choice={"type": "none" if last else "auto"})
        for key, n in llm.usage_of(response).items():
            usage[key] += n
        if response.stop_reason == "refusal":
            return done("I can't help with this request.", llm_calls)
        tool_uses = [b for b in response.content if b.type == "tool_use"]
        if response.stop_reason != "tool_use" or not tool_uses:
            answer = llm.text_of(response)
            if response.stop_reason == "max_tokens":
                answer += " [answer cut: output limit reached]"
            return done(answer, llm_calls)

        messages.append({"role": "assistant", "content": response.content})   # unchanged, thinking included
        results = []
        for call in tool_uses:
            args, ids, failed = dict(call.input or {}), [], False
            try:
                result = FUNCTIONS[call.name](**args)
                if isinstance(result, tuple):  # search tools: (text, chunk ids)
                    result, ids = result
            except Exception as e:  # a failing tool should not kill the agent; it sees the error
                result, failed = f"ERROR: {type(e).__name__}: {e}", True
            steps.append({"tool": call.name, "query": args.get("query", json.dumps(args)),
                          "result": result, "ids": ids})
            if verbose:
                print(f"  -> {call.name}({args})")
            results.append({"type": "tool_result", "tool_use_id": call.id, "content": result,
                            **({"is_error": True} if failed else {})})
        messages.append({"role": "user", "content": results})   # all results of this round in one message
    return done("", MAX_STEPS + 1)


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "How much will sea level rise by 2100 under SSP5-8.5?"
    out = run(q, verbose=True)
    print("\n" + out["answer"])
