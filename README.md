# Coastal Climate-Risk Assistant

An LLM assistant that answers sea-level-rise and coastal-flooding questions **with citations** from IPCC reports.
It is built in measured versions: each step is kept only if the evaluation shows it helps.

**Status:** v1 keyword, v2 vector search in Qdrant (Docker, HNSW index), v3 hybrid search and an LLM re-ranker evaluated offline; answer quality graded by an LLM judge. v4: a tool-calling agent (IPCC search, paper search, flood-results table, web search); its evaluation is being redone on the final corpus. Next: production build (see `PLAN.md`).

## Data
Public IPCC reports, split into 300-word chunks with 100-word overlap, each with its page number for citations:

| Report | Chunks |
|---|---|
| AR6 WGI Summary for Policymakers | 90 |
| AR6 WGI Chapter 9 – Ocean, Cryosphere and Sea Level Change | 461 |
| SROCC Chapter 4 – Sea Level Rise and Implications for Coasts | 406 |
| **Total** | **957** |

Plus, for the agent:

| Source | What | Where |
|---|---|---|
| 6 open-access papers (CC BY) on Italian / Lecce coastal flooding, extreme sea levels, past European floods | 256 chunks, own Qdrant collection | `data/raw/papers/SOURCES.md` |
| My Lecce coastal-flooding results ([coastal-flooding](https://github.com/Hanenlouati/coastal-flooding), v2 model, k = 0.005): storm flooding (10-, 50-, 100-year extreme sea level), SSP2-4.5 / SSP5-8.5, 2020–2080, for the whole coast and 8 areas (Torre Rinalda … Frigole) | 216-row table | `data/public/lecce_flood_by_area.csv` |

The PDFs are not stored in the repo (`data/raw/` is git-ignored); `data/raw/papers/SOURCES.md` lists where to get them.

The flood table is computed by `scripts/build_flood_by_area.py` from my v2 depth rasters and the 8 area
polygons (neither is published; only the aggregated numbers are). Check: the whole-coast rows match the v2 results
of the coastal-flooding repo in all 24 runs (largest difference 0.0007 km²). The areas overlap slightly, so their
sum is about 1% above the whole-coast value; the tool tells the agent never to add areas up.

## Evaluation
- **Ground truth:** gpt-4o-mini wrote 5 questions for each of 100 randomly sampled chunks (500 questions).
  Each question keeps the id of the chunk it came from.
- **Hit Rate@5:** share of questions whose source chunk is in the top 5 results.
- **MRR@5:** mean of 1/rank of the source chunk (0 if not in the top 5).
- **Overlap Hit Rate / MRR@5:** also accepts the source chunk's direct neighbours on the same page
  (chunks overlap by 100 words, so a neighbour contains part of the same text).
- **Page Hit Rate@5:** any result from the source page.

## Results (same 500 questions, k = 5)

| Version | Search | Exact Hit@5 | Exact MRR | Overlap Hit@5 | Overlap MRR | Page Hit@5 |
|---|---|---|---|---|---|---|
| v1 | Keyword + document-title boost 0.5 | 0.586 | 0.402 | 0.666 | 0.507 | 0.684 |
| v1 | Keyword (TF-IDF), text only | 0.630 | 0.428 | 0.708 | 0.534 | 0.728 |
| v2 | Vector (text-embedding-3-small) in Qdrant, HNSW index | 0.584 | 0.403 | 0.690 | 0.537 | 0.708 |
| v3 | Hybrid: keyword + Qdrant vector (RRF) | **0.648** | **0.459** | 0.736 | 0.576 | 0.752 |
| v3 + rerank | Hybrid top 15 → LLM re-ranker (gpt-4o-mini) | 0.608 | 0.426 | **0.754** | **0.613** | **0.768** |

Findings:
- Boosting the document title hurt (every chunk of a report shares those words), so it was removed.
- Vector search alone did not beat keyword search: the generated questions reuse exact IPCC terms
  (e.g. "SSP5-8.5", "thermal expansion"), which keyword search matches well.
- Hybrid search (RRF) beats both single methods on every metric.
- Qdrant's HNSW index (approximate search) returned exactly the same top 5 as brute-force search for
  all 500 questions, at about 1 ms per query. (HNSW was forced on: by default Qdrant only builds it for larger collections.)
- The re-ranker gives the best overlap and page metrics (overlap MRR +6% over hybrid, +15% over keyword),
  but a lower exact score: it often prefers the overlapping neighbour chunk that holds the answer.
  The exact metric is too strict for overlapping chunks, so both are reported.
- Next: re-rank with full passages (now truncated to 120 words) and remove near-duplicate overlapping chunks from the top 5.

## Tuning hybrid search with Hyperopt

Instead of guessing the fusion settings, Hyperopt (TPE, 200 trials) searched:
vector-vs-keyword weight, RRF constant, and the number of candidates per retriever.
It optimised overlap MRR@5 on **300 train questions**; results below are on **200 held-out test questions**
(split by source chunk, so no question leaks between the two sides).

| Test set (200 questions) | Exact Hit@5 | Exact MRR | Overlap Hit@5 | Overlap MRR | Page Hit@5 |
|---|---|---|---|---|---|
| Keyword only | 0.650 | 0.477 | 0.740 | 0.575 | 0.760 |
| Vector only | 0.625 | 0.429 | 0.700 | 0.542 | 0.710 |
| Hybrid, hand-picked (weight 0.5, k=60, 20 candidates) | 0.645 | 0.473 | 0.745 | 0.586 | 0.760 |
| Hybrid, Hyperopt (weight 0.45, k=5, 40 candidates) | **0.685** | **0.492** | **0.780** | **0.601** | **0.790** |

Best settings: slightly more weight on keyword search, a small RRF constant (the top ranks of each list
count much more), and a larger candidate pool. These are now the defaults in `src/coastal/hybrid.py`.
Gain on the test set is +4 points Hit@5 (about 8 of 200 questions): real but modest.

## Local embedder instead of an API (free, no key)

The production setup embeds with **BAAI/bge-small-en-v1.5** run locally (fastembed, ONNX runtime, no PyTorch)
instead of OpenAI's text-embedding-3-small. Same 200 test questions, same split, exact search
(`scripts/compare_embedders.py` → `results/embedder_comparison.json`):

| Test set (200 questions) | Exact Hit@5 | Exact MRR | Overlap Hit@5 | Overlap MRR |
|---|---|---|---|---|
| Vector only, OpenAI (1536 dims) | 0.625 | 0.429 | 0.700 | 0.542 |
| Vector only, bge-small (384 dims) | 0.600 | 0.410 | 0.670 | 0.525 |
| Hybrid tuned, OpenAI | 0.685 | 0.492 | **0.780** | 0.601 |
| Hybrid tuned, bge-small | **0.705** | **0.512** | 0.770 | **0.608** |

Alone, the small local model is slightly weaker; inside hybrid search the difference disappears
(±2 points on 200 questions is noise). So the deployed app needs no embedding API and no PyTorch,
and the vectors are 4× smaller. The OpenAI numbers above reproduce the published v2/v3 results exactly.

## Cleaned questions and judged retrieval

Reading the misses (`review/misses.md`) showed two problems in the test set, not in search:
- Some questions only make sense next to the passage ("…mentioned in the passage?"). **20 removed** → 480 left.
- General questions ("sea-level rise by 2100?") are answered by many chunks, but exact metrics accept only one.
  Questions written from PDF tables (47) were found only ~30% of the time by exact match, although
  prose chunks elsewhere answer them. They are **kept**, since removing them would hide hard cases.

So an LLM judge (gpt-4.1-mini) reads every returned chunk and says whether it answers the question.
Held-out **test** questions (194, not used by Hyperopt):

| Setup | Judged Hit@5 | Judged MRR | Judged Precision@5 | Exact Hit@5 | Overlap Hit@5 |
|---|---|---|---|---|---|
| v1 keyword | 0.974 | 0.875 | 0.408 | 0.670 | 0.758 |
| v2 vector (Qdrant) | 0.918 | 0.786 | 0.448 | 0.634 | 0.706 |
| v3 hybrid, hand-picked | 0.969 | 0.873 | 0.463 | 0.665 | 0.758 |
| v3 hybrid, Hyperopt | **0.985** | 0.901 | 0.471 | **0.706** | **0.799** |
| v3 hybrid + LLM re-ranker | **0.985** | **0.923** | **0.564** | 0.670 | 0.789 |

What this shows:
- Almost every question gets at least one answering chunk in the top 5. Search quality differs in the
  **ranking** (MRR) and in how much of the top 5 is useful (precision).
- The re-ranker's real value is now visible: the best first result (MRR 0.92) and the most useful top 5
  (+20% precision over hybrid). The exact-chunk metric had hidden this.
- On table-based questions: exact Hit@5 ~0.30, judged Hit@5 0.94–1.00, so the exact metric was unfair there.
- Limit: by hand, about 1 in 6 sampled "answers" decisions was too lenient (same topic, no answer), so
  judged Hit@5 is optimistic. The **comparison** between setups uses the same judge and is fairer than the absolute value.

## Answer quality (LLM judge, 100 sampled questions)

The RAG prompt (gpt-4o-mini) answers from the 5 retrieved chunks only, with page citations.
A judge LLM grades each answer: **relevance** (does it answer the question?) and
**faithfulness** (is every claim supported by the retrieved text, with the right numbers, years and scenarios?).

| Retrieval | Relevant | Faithful | Partly faithful | Unfaithful | Refusals |
|---|---|---|---|---|---|
| v1 keyword | 0.94 | 0.90 | 0.07 | 0.03 | 0.05 |
| v3 hybrid (Qdrant) | 0.97 | **0.94** | 0.05 | 0.01 | 0.03 |
| v3 hybrid + re-ranker | **0.99** | 0.93 | 0.07 | 0.00 | 0.00 |

Validating the judge (`scripts/test_judge.py`):
- A real error found by hand: the RAG gave the **2150** projection (1.0–1.9 m) as the **2100** answer.
  Fixed in the prompt ("numbers keep their year and scenario"); the correct 2100 value is 0.63–1.01 m.
- The first judge (gpt-4o-mini) graded that wrong answer FAITHFUL, and mixed completeness into
  faithfulness (about 5 of 7 flags were false alarms when read by hand).
- Judge v2: claim-by-claim check, and a different, stronger model (gpt-4.1-mini). It passes all known-error tests.
- With 100 questions, a difference of 1–3 points is within noise; the clear result is that better retrieval
  gives more relevant answers and fewer refusals.

Cost of all LLM calls so far (question generation, embeddings, re-ranking): well under $1.

## v4: agent with tools

RAG always does the same thing: search, then one LLM call. The agent instead **decides** which tool to
call, reads the result, and repeats (at most 6 rounds). The loop is written by hand with function
calling (`src/coastal/agent.py`), no framework, so every step is visible.

| Tool | What it returns |
|---|---|
| `search_ipcc` | 5 IPCC passages (the v3 hybrid search) |
| `search_papers` | 5 passages from the 6 papers (same hybrid search, own Qdrant collection) |
| `flood_metrics` | rows of my Lecce flood table, filtered by area, storm return period, scenario and year |
| `web_search` | Tavily results for recent or local news (needs `TAVILY_API_KEY`) |

First tests on an earlier corpus showed why numbers belong in a structured tool: read from PDF text, the
agent misread values and mixed units, while the table tool answered every number question correctly.
The agent evaluation is being redone on the final corpus, with questions I write and check myself.

## API, MCP server and Docker
The assistant runs as three containers (`docker-compose.yml`):

| Service | What | Port |
|---|---|---|
| `api` | FastAPI app, request/response models in Pydantic (`coastal/schemas.py`), interactive docs at `/docs` | 8000 |
| `mcp` | MCP server (official `mcp` SDK) exposing my Lecce flood table as a read-only tool + a method resource | 8001 (`/mcp`) |
| `qdrant` | Vector database with the IPCC and paper collections | 6333 |

| Endpoint | Does |
|---|---|
| `POST /ask` | `{"question", "mode": "agent" \| "rag"}` → answer, tools used, token usage, **cost in USD**, latency |
| `POST /feedback` | `{"request_id", "rating": 1 \| -1, "comment"}`, joined to the answer by `request_id` |
| `GET /flood` | The flood table with filters (no LLM, no cost) |
| `GET /health` | Qdrant reachable? Claude key configured? |

Answers and ratings are appended to JSON-lines logs (`data/logs/`, git-ignored) to build an evaluation set
from real use. Bad input is refused with 422 before any LLM call; a missing key gives 503, provider rate
limits 429, provider errors 502. The flood logic lives once in `coastal/flood.py` and serves the agent tool,
`/flood` and the MCP server.

```bash
docker compose up -d --build                          # API on :8000/docs, MCP on :8001/mcp
docker compose run --rm api python -m coastal.index   # first time: load the saved vectors into Qdrant
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "How much of the Lecce coast floods in a 100-year storm in 2080 under SSP5-8.5?"}'
```

Use the flood tool from Claude Code (stdio):
`claude mcp add lecce-flood -- uv --directory $PWD run python -m coastal.mcp_server`

The image (python:3.14-slim + uv, ~1.3 GB, mostly the ONNX runtime and the embedding model baked in) runs as
a non-root user, holds no secrets (keys come from `.env` at run time) and has a health check.

## Run it
Keys go in `.env` (copy `.env.example`): `ANTHROPIC_API_KEY` for Claude, `TAVILY_API_KEY` for web search.
The v1–v3 LLM steps were measured with OpenAI models (gpt-4o-mini, gpt-4.1-mini); the app now uses
Claude Haiku 5.5 (fast) and Claude Sonnet 5.5 (judge, strong model).

```bash
uv sync
docker compose up -d                                            # Qdrant on localhost:6333 (dashboard: /dashboard)
uv run python scripts/build_flood_by_area.py <v2_rasters> <area_polygons>   # -> data/public/lecce_flood_by_area.csv
PYTHONPATH=src uv run python -m coastal.ingest                  # IPCC PDFs -> data/processed/chunks.json
PYTHONPATH=src uv run python scripts/generate_ground_truth.py   # original experiment: needs OPENAI_API_KEY
PYTHONPATH=src uv run python -m coastal.search_v2               # chunk embeddings (local bge-small; EMBEDDER=openai for the original)
PYTHONPATH=src uv run python scripts/compare_embedders.py      # OpenAI vs local embedder -> results/embedder_comparison.json
PYTHONPATH=src uv run python -m coastal.search_qdrant           # load them into Qdrant
PYTHONPATH=src uv run python scripts/evaluate_retrieval.py      # -> results/retrieval_eval.json
PYTHONPATH=src uv run python scripts/tune_hybrid.py             # Hyperopt -> results/hybrid_tuning.json
PYTHONPATH=src uv run python scripts/clean_ground_truth.py     # -> data/eval/ground_truth_clean.csv
PYTHONPATH=src uv run python scripts/judge_retrieval.py         # judged retrieval -> results/judged_retrieval.json
PYTHONPATH=src uv run python scripts/test_judge.py              # judge must catch known errors
PYTHONPATH=src uv run python scripts/evaluate_answers.py        # -> results/answer_eval.json
PYTHONPATH=src uv run python -m coastal.papers                  # 6 papers -> Qdrant 'paper_chunks'
PYTHONPATH=src uv run python -m coastal.agent "How deep will floods be in Lecce in 2080?"
```

## Tests and CI
56 unit tests run in a few seconds with no API key and no money spent: Claude is replaced by scripted
replies, so the tests check our code (agent tool loop, refusals, tool errors, forced last answer,
re-ranker JSON fallback, RRF fusion, chunking, the flood table, API validation and error codes, the MCP
server through the official MCP client) and not the model.
GitHub Actions (`.github/workflows/ci.yml`) runs `ruff` and `pytest`, then builds the Docker image and checks
`/health` and `/flood` in the running container, on every push and pull request.

```bash
uv run ruff check src scripts tests
uv run pytest
```

## Roadmap
Done: tests + CI, FastAPI + Pydantic API, MCP flood server, Docker Compose.
Next (details in `PLAN.md`): gold question set, agent evaluation and model comparison, evaluation gate in
GitHub Actions, Langfuse tracing, MLflow, AWS with Terraform.
