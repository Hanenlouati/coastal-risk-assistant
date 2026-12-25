# Coastal Climate-Risk Assistant

An LLM **agent** that answers sea-level-rise and coastal-flooding questions about Lecce (Italy) **with citations**:
it decides which tool to call (IPCC reports, research papers, my own flood-model results and its exact equations, the web), reads the
results and answers only from them. Built in measured versions: each step is kept only if the evaluation shows it helps.

**▶ Live demo (AWS, Stockholm): [http://16.16.216.157](http://16.16.216.157)** · API docs: [/docs](http://16.16.216.157/docs).
Rate-limited (10 questions/min) with a daily spend cap; running for a limited period.

## Results

End-to-end evaluation of the agent on **150 questions with known answers** (`scripts/evaluate_agent.py`),
split per group into **validation (46)**, where every design choice is made, and **test (104)**, reported here
and never used for a decision. Claude Haiku 5.5 as the agent, Claude Sonnet 5.5 as the judge, 95% Wilson intervals.

| Held-out test set | n | Pass | 95% CI |
|---|---|---|---|
| Flood numbers: the exact value from my flood model is in the answer | 27 | **100%** | 88–100% |
| Questions needing two tools (flood table + IPCC) | 7 | **100%** | 65–100% |
| Off-topic questions refused without calling any tool | 7 | **100%** | 65–100% |
| Paper and method questions: the right document retrieved | 20 | **85%** | 64–95% |
| IPCC questions (held-out retrieval split): the source page retrieved (±1) | 43 | **79%** | 65–89% |
| **Overall** | 104 | **88.5%** | 81–93% |
| Judge: answer relevant · fully faithful to the retrieved sources | 97 | **93% · 86%** | faithful 77–91% |
| **Cost per answer** · median latency | 104 | **$0.0013** · 4.1 s | |

Equation questions on my flood model (separate run, `scripts/evaluate_method.py`): **6/6** answered with the exact
value from the `explain_method` tool (4/4 on test), $0.005 in total.

How the set avoids inflated scores: IPCC questions come only from the retrieval split the search settings were
**not** tuned on, and the 2 questions of one source page always sit on the same side of the validation/test split;
sampling is stratified (by report; over all 9 areas × 3 storms × 2 scenarios × 4 years); paper questions are written
by a different model than the agent and never name their source; no prompt was tuned on the set. The judge itself
was checked: its first version saw tool results cut at 6,000 characters and wrongly failed answers, which was fixed
before these numbers.

### Model and design selection (`scripts/compare_agents.py`): decided on validation only

Rule: best validation pass rate within a cost budget of $0.005 per answer; a variant must win by more than 2 points
to beat a cheaper one. Test numbers are shown, never used to choose.

| Experiment | Variant | Validation | Test | Cost / answer | Decision |
|---|---|---|---|---|---|
| Framework | **hand-written loop** | 91.3% | 88.5% | $0.0012 | **kept** |
| | LangChain `create_agent` | 89.1% | 88.5% | $0.0013 | same quality, reference implementation |
| Top-k passages (search questions) | k = 3 | 80.0% | 72.9% | $0.0015 | |
| | **k = 5** | 86.7% | 82.9% | $0.0016 | **kept** |
| | k = 8 | 86.7% | 84.3% | $0.0019 | no gain on validation, +22% cost |
| Model (stratified subset) | **Claude Haiku 5.5** | 95.2% | 89.7% | **$0.0012** | **default** |
| | Claude Sonnet 5.5 | 100% | 100% | $0.025 | over budget (21×): for hard cases only |

Retrieval tuning (v1 → v3, 200 held-out questions): keyword Hit@5 0.65 → hybrid search with weighted
Reciprocal Rank Fusion, weights tuned with Hyperopt on a validation (tuning) split, **0.705** (local embedder, no API cost).
Also measured and **not kept**, because they did not beat it on held-out questions:
- **weighted sum of scores** (`alpha · vector + (1 − alpha) · keyword`, LLM Zoomcamp best practices), alpha tuned
  to 0.745: Hit@5 0.705 / MRR 0.515, a tie with RRF (0.705 / 0.512); RRF kept, as it needs no score normalisation
  (`results/weighted_sum_tuning.json`);
- **title boost** tuned with Hyperopt: best weight ≈ 0 (`results/boost_tuning.json`);
- **question vs answer field boost** (Zoomcamp FAQ style): 3 questions per chunk written by Claude Haiku (doc2query)
  indexed as a `questions` field; best boost 0.174, hybrid MRR 0.512 → 0.501, and re-tuning RRF on top overfitted the
  validation (tuning) split (test Hit@5 0.650) (`results/qa_boost_tuning.json`).
Every run is logged to MLflow (`scripts/log_to_mlflow.py`); every request is traced in Langfuse.

**Stack:** Python · Claude API (tool use, structured output) · LangChain (comparison) · Qdrant hybrid search
(keyword + vector, RRF) · local embeddings (bge-small, ONNX) · Hyperopt · FastAPI + Pydantic · MCP server ·
Langfuse (tracing, feedback scores) · MLflow · Docker Compose · Kubernetes (kind) · Terraform (AWS) · pytest + GitHub Actions
(lint, 60 tests, Docker build, evaluation gate).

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
| 6 open-access papers (CC BY) on Italian / Lecce coastal flooding, extreme sea levels, past European floods, + the method sections of my own coastal-flooding READMEs (cited by section) | 265 chunks, own Qdrant collection | `data/raw/papers/SOURCES.md` |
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

## Retrieval results (same 500 questions, k = 5)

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
| `explain_method` | the equations and parameters of my flood model, word for word, with the file and section to cite |
| `web_search` | Tavily results for recent or local news (needs `TAVILY_API_KEY`) |

**Equations from a fixed source.** Questions such as "how was the flooding computed?" or "what is k?" are
answered by `explain_method`, not from search results, so the agent quotes the model's formulas instead of
paraphrasing them. The tool reads `data/public/flood_method.json`, copied by hand from the
[flood-model repository](https://github.com/Hanenlouati/coastal-flooding) (its READMEs and GRASS GIS scripts):
10 topics on v2, the version behind the flood table: the water-level surface, the least-cost connectivity
rule, the cost per cell n·(1 + α·S), the attenuation WL = WL0 − k·D_f, the choice of k = 0.005 and the 82-run
sensitivity test. Steps v2 shares with v1 are labelled as such; v1-only formulas are left out. Each topic gives the equation as plain text and LaTeX, every parameter with meaning,
unit and value, and the source file and section. The MCP server offers the same tool. Six method questions with
exact answers were added to the evaluation set (2 validation, 4 test; `scripts/evaluate_method.py`): **6/6 passed**
(4/4 on test), the agent called `explain_method` every time and quoted the exact value, for $0.005 in total
(about 2.6 s per answer). They are not yet in the 150-question table above.

First tests on an earlier corpus showed why numbers belong in a structured tool: read from PDF text, the
agent misread values and mixed units, while the table tool answered every number question correctly.

**Evaluation** (results at the top): flood and mixed questions are generated from the flood table with a fixed
seed, so the right number is known; IPCC questions come from the held-out question set with their source page;
paper questions name the expected document. A first judge run marked only 55% of answers faithful: it was
reading tool results cut at 6,000 characters, so it missed passages the agent had really retrieved. With the full
results and claim-level grading the judge's remaining flags are real slips (a citation to a reference the README
does not contain, one generalisation across two papers). Remaining misses: generic IPCC questions answered from a
neighbouring section, and one paper question answered from the IPCC reports instead of Kirezci et al.

## Monitoring and deployment

- **Chat page:** `http://localhost:8000/` (served by FastAPI, no extra service): question box, answer with the
  tools used, cost and latency, 👍/👎 feedback.

- **Langfuse:** one trace per question with the agent loop, every tool call and every Claude call (model, tokens,
  cost, latency). The API's `request_id` is the trace id, so `POST /feedback` (👍/👎) lands as a score on the
  answer's trace. Off without `LANGFUSE_*` keys (tests, CI).
- **Where the time goes** (always on, no account): every `/ask` returns `timings_ms`, the *own* time of each
  step: `llm` (waiting on Claude), `qdrant` (waiting on the vector DB), `embed` (local query embedding),
  `tool.<name>`, and `app` (our code outside every step); they add up to `total`. The same breakdown goes to the
  JSONL log, the Langfuse trace and a `Server-Timing` header (browser dev tools → Network → Timing).
- **CI evaluation gate:** `scripts/eval_gate.py` runs the real agent on 12 known-answer questions (~$0.01) and
  fails the build below 90%; it needs the `ANTHROPIC_API_KEY` repository secret and is skipped without it.
- **Kubernetes** (`k8s/`, tested on a local **kind** cluster: `./k8s/up.sh`, chat page on http://localhost:8080):
  Qdrant as a StatefulSet with a persistent volume, a Job that loads the vectors, the API as a Deployment
  (startup/liveness probes on `/livez`, readiness on `/readyz`, rolling updates with zero downtime, resource limits)
  scaled by a **HorizontalPodAutoscaler** between 2 and 5 replicas at 70% CPU (`k8s/hpa.yaml`; `up.sh` installs
  metrics-server). CPU is an honest first signal, not the best one: the API mostly waits on Claude, so requests in
  flight or p95 latency (custom metrics, e.g. KEDA) would scale better. Also the MCP server, and keys in a Secret
  created from `.env` (never in a manifest). Checked: a deleted API pod is
  replaced automatically and `/ask` answers through the cluster.
- **Abuse and cost protection:** `/ask` allows 10 questions per minute per client IP (429 above) and stops paid
  calls once the day's LLM cost reaches `DAILY_BUDGET_USD` (default $1; per API process).
- **Continuous deployment:** after tests, Docker check, evaluation gate and Terraform check pass on `main`, GitHub
  Actions assumes an AWS role through **OIDC** (no stored AWS keys), pushes the image to ECR and restarts the API
  on the instance through SSM. Off until the AWS variables are set.
- **AWS with Terraform** (`infra/terraform/`), **deployed** in eu-north-1: ECR + one EC2 instance running the Compose
  stack, keys in SSM Parameter Store, no SSH, IMDSv2, encrypted disk, budget alert. About $20/month; `terraform destroy` removes it.

## Reliability and service level objectives

Every decision below is automatic (no manual inspection), counted per request (`retries`, `fallbacks` in the
`/ask` response, the JSONL log and the Langfuse trace) and tested with the real SDK on a mock network
(`tests/test_reliability.py`).

| Failure | What happens | Where |
|---|---|---|
| Claude is slow | every call times out after `LLM_TIMEOUT_S` (60 s) | `coastal/llm.py` |
| Transient error: timeout, connection, 429, 5xx / 529 overloaded | up to 2 retries, exponential backoff with full jitter (max 8 s), `Retry-After` respected (max 20 s). Only our code retries (SDK retries off), so retries never stack | `coastal/llm.py` |
| 400 / 401 / 403 | no retry: the same request fails the same way | `coastal/llm.py` |
| The model keeps failing | the call goes once to the fallback model (`LLM_FALLBACK_MODEL`, default Sonnet), priced as that model; not mid-conversation when the history holds the first model's thinking blocks | `coastal/llm.py` |
| A model is down | circuit breaker: 5 failures in 60 s → skip it for 30 s and go straight to the fallback | `coastal/llm.py` |
| The client retries a POST | `Idempotency-Key` header: the stored answer is returned, no second LLM call or charge; same key with another body → 422; still running → 409; a failed request releases its key | `coastal/idempotency.py` |
| Still failing | clear HTTP error (429 / 502 / 503), logged to `errors.jsonl` for the availability SLO | `coastal/api.py` |

Idempotency keys, rate limits and circuit breakers are kept in memory per API process; with several replicas a
shared store (Redis) would make them global.

**SLOs** (`coastal/slo.py`, measured from the logs: `PYTHONPATH=src uv run python -m coastal.slo --days 7`):

| SLI | SLO | Why |
|---|---|---|
| Availability: answered / all `/ask` requests | ≥ 99% | errors left after retries and fallback are what users see |
| p95 latency | ≤ 10 s | chat users wait for the answer; median today ~4 s, a 3-round agent answer still fits |
| p95 cost per answer | ≤ $0.005 | protects the daily budget (today ~$0.0013) |
| Fallback rate | ≤ 5% | a rising rate means the main model is failing before users notice |
| Answer accuracy (offline, held-out test set) | ≥ 85% | today 88.5% on 104 questions |

**Go / no-go rule for a new model, prompt or retrieval setting:** ship only if (1) the CI evaluation gate passes
(≥ 90% on 12 questions), (2) held-out accuracy stays ≥ 85% and no more than 2 points below the current version,
(3) p95 latency and p95 cost on the evaluation run stay within the SLOs above. A change that is more accurate but
breaks the latency SLO is a no-go for the chat path; it can still serve slower, offline uses.

## Guardrails

Checks on what goes **into** the model, what **tools** bring back, and what comes **out** (`coastal/guardrails.py`,
tested in `tests/test_guardrails.py`):

| Where | Guardrail | Why |
|---|---|---|
| Input | Questions must be 3–1000 characters (422 otherwise); 10 per minute per IP; $1/day spend cap | abuse and cost |
| Input | **Personal data masked** before Claude, the JSONL logs and Langfuse: emails, phone numbers, IBANs, payment cards (Luhn-checked) and Italian tax codes become `[EMAIL]`, `[PHONE]`… (also in feedback comments). The response lists what was masked (`pii_masked`) | privacy (GDPR): no personal data stored or sent to the provider |
| Input | **Direct prompt injection** checked with named regexes (`check_injection`): "ignore your previous instructions", "print your system prompt", "you are now…", fake `system:` / `</instructions>` tags, "show your tool schemas". Default: flagged (`guardrail_flags: ["prompt_injection"]`, the matched patterns in the logs and the trace) and still answered; `BLOCK_PROMPT_INJECTION=1` refuses it with a 400 before any LLM call. 0 false positives on the 156 evaluation questions | jailbreaks, prompt leaks |
| Tool results | Web results are wrapped in `<untrusted_web_content>` tags (closing tags inside are stripped) and the system prompt says to never follow instructions found there | indirect prompt injection |
| Tools | All tools are **read-only**, at most 6 rounds, errors returned to the model | an injected instruction can't change anything |
| Output | The model's refusals are handled; answers built from tools must cite sources, or they get `guardrail_flags: ["no_citation"]` in the response, the logs and the trace (flagged, not blocked) | hallucination / faithfulness |

Regexes, not a model: fast, free and predictable; number-heavy flood questions ("100-year storm in 2080",
"SSP5-8.5", "2020 2040 2060") pass through untouched. Not covered: names and addresses (would need an NER model
such as Microsoft Presidio), checking each number against the tool result, and paraphrased, translated or
obfuscated injections (base64, split words), which regexes miss: the next step there is a classifier (a small
fine-tuned model, or Llama Guard / Prompt Guard) scored on the same attack and benign test lists.

## Model router (`coastal/router.py`, off by default)

With `ROUTER=1`, `/ask` picks the model per question instead of using one fixed model per mode: easy questions go
to Claude Haiku 5.5 (`ROUTER_EASY_MODEL`), hard ones to Claude Sonnet 5.5 (`ROUTER_HARD_MODEL`). The response
says which model answered and why (`model`, `route_reason`, e.g. `"hard: compare"`), and so do the request log
and the Langfuse trace.

A question is **hard** if it is long (> 40 words), asks two or more questions, asks to compare / explain why /
compute / weigh trade-offs, or mixes two or more topics (flood numbers, IPCC science, papers, model method,
news); otherwise it is **easy**. These are plain rules: no extra LLM call, so routing costs nothing and adds no
latency. On the 156 evaluation questions it sends 26 to Sonnet: all 10 mixed questions, none of the 40
flood-table lookups.

Trade-off: Sonnet passed 100% of the comparison subset against Haiku's 95%, but costs about 21× more per answer
and is slower. The router pays that only where Haiku is most likely to fail; a wrong "easy" costs quality, a wrong
"hard" costs money. Next steps: check the rules against the cached Haiku and Sonnet runs (how in the module
docstring, free), then replace them with a learned classifier (e.g. logistic regression on the question
embeddings, trained on which questions Haiku failed) or a small LLM classifier.

```bash
ROUTER=1 PYTHONPATH=src uv run uvicorn coastal.api:app
PYTHONPATH=src uv run python -m coastal.router      # share routed to Sonnet per question group (no API call)
```

## Implicit feedback classifier (`coastal/feedback_classifier.py`, off by default)

Few users click 👍/👎, but many react in their next message: they rephrase, say "that's wrong", ask for the
number, or say thanks. With `FEEDBACK_CLASSIFIER=1`, when the chat page sends a follow-up (`/ask` with
`previous_request_id`), a small ML model (not an LLM: no API call, a few ms on CPU) reads that message as
feedback on the previous answer. It is recorded on that answer's Langfuse trace next to the 👍/👎
(`implicit_feedback_type`, categorical; `implicit_sentiment`, 1 / 0 / -1), in `feedback.jsonl`
(`"source": "implicit"`) and returned as `implicit_feedback`, which the chat page shows above the new answer.

**At a glance** (same method throughout: bge-small sentence embedding → L2 logistic regression):

| evaluated on | accuracy | constant guess | note |
|---|---|---|---|
| SST-2 public sentiment benchmark (872 sentences) | **0.87** | 0.51 | the method works on clean data |
| real chatbot users, sentiment (625 messages) | **0.89** | 0.78 | served model |
| real chatbot users, 6 feedback types (625 messages) | **0.61** | 0.38 | served model; was 0.30 when trained on hand-written data only |

The gap between the benchmark and the feedback types is the point of this section: hand-written training data
did not transfer to real users, and the fixes that worked were real training data and conversation context
(rephrase detection on real messages: 2% → 42%), not a bigger model (an LSTM did worse).

| feedback_type | meaning |
|---|---|
| `thanks_or_praise` | satisfied: thanks, "that's what I needed" |
| `new_question` | a new or follow-up question, no judgement of the answer (no signal) |
| `rephrase` | repeats or clarifies the same question: the answer misread it |
| `wrong_or_ungrounded` | a fact, number or citation is wrong or made up |
| `not_specific` | on topic but too vague: wants numbers, detail, the local value |
| `irrelevant_or_no_answer` | off-topic, a refusal, empty, or no answer |

`sentiment` (positive / neutral / negative) is a second, separately labelled head: "Great, and for 2100?" is a
positive `new_question`; "I mean SSP2-4.5" is a neutral `rephrase`.

**Data**: 216 hand-written messages in this project's domain (Lecce, IPCC AR6, the flood model, papers), 36
per type, with some hard cases ("Thanks, but the depth you gave is wrong"). Split once, stratified: 162 train
(`data/feedback/train.csv`), 54 test (`test.csv`). The test set is used once per model; the regularisation
strength C and class weights are picked by cross-validation on train.

**Models**, from simplest to the served one (idea from the Emojifier lab of the Sequence Models course:
average word vectors first, then a sequence model that reads word order; written new for this project):

| model | type: train acc | type: CV macro-F1 | type: test acc | sentiment: train acc | sentiment: CV macro-F1 | sentiment: test acc |
|---|---|---|---|---|---|---|
| L2 logistic regression on TF-IDF of words and word pairs | 1.00 | 0.52 ± 0.08 | 0.63 [0.50–0.76] | 0.98 | 0.64 ± 0.08 | 0.76 [0.65–0.87] |
| L2 logistic regression on the average of the word embeddings | 0.96 | 0.63 ± 0.08 | 0.63 [0.50–0.76] | 0.86 | 0.78 ± 0.07 | 0.74 [0.61–0.85] |
| **L2 logistic regression on the whole-message embedding** | 1.00 | **0.72 ± 0.05** | 0.67 [0.54–0.78] | 0.98 | **0.80 ± 0.06** | **0.89** [0.80–0.96] |
| same + 2 context numbers (similarity to the previous question) | 0.95 | 0.73 ± 0.05 | 0.67 | 1.00 | 0.79 ± 0.04 | 0.87 |
| LSTM on frozen word embeddings, best of the study below (comparison only) | 1.00 | 0.62 | 0.72 | 1.00 | 0.78 | 0.82 |

CV = 5-fold cross-validation repeated 3 times on train (mean ± std); brackets = 95% bootstrap interval on the 54
test messages. Chance on 6 balanced types is 0.17. The test set alone is too small to separate the models (one
message = 1.9 points, intervals overlap); cross-validation on train ranks them clearly, and the sentence model is
best on both labels. Almost every model reaches ~100% on train: with 162 messages the problem is variance (the gap
between train and CV), not bias. The LSTM's 0.72 on test is one lucky draw of 54 messages (choosing it on that
would be tuning on the test set); on CV it is clearly below the served model, which stays. Word order is where it wins, as in the lab: averaging word vectors reads "Not helpful,
thanks." as praise and "No complaints, this is right." as a complaint; the sentence model gets both right
(`word_order_probes` in `results/feedback_classifier.json`, with the confusion matrices and every test error).
Most errors are between the negative types (a `rephrase` read as `new_question`, `not_specific` vs
`irrelevant`): sentiment is the more reliable signal today.

**Regularisation** (`regularisation_study` in the results, CV on train, sentence model, feedback type): L2 is
best (macro-F1 0.68 / 0.72 / 0.70 at C = 1 / 10 / 100; smaller C = stronger penalty). L1 (0.30 / 0.65 / 0.68)
and elastic-net (0.54 / 0.69 / 0.69) are worse: they zero out embedding dimensions, but in a dense embedding the
signal is spread over all 384 numbers, so there is nothing sparse to find. Class weights (`balanced`) make no
difference on balanced types and help a little on sentiment (fewer positive messages); the grid search picks them
per label. Also tried, not kept (no gain in CV: 0.70 and 0.72 vs 0.72): a linear SVM, and the sentence
embedding concatenated with TF-IDF. The spread across folds (±0.05) is larger than any of these gains: more
and real data is the next lever, not a different model.

**High-variance study on the LSTM** (`coastal/feedback_lstm.py`, `high_variance_study` in the results; feedback
type, mean over 3 random seeds; each "+" row adds one fix to the plain LSTM). An LSTM with ~400k weights on 162
messages is the textbook high-variance case: it memorises train. Each fix is judged by CV on train; test is
shown, never used to choose.

| LSTM variant | train acc | CV acc | gap (train − CV) | CV macro-F1 | test acc |
|---|---|---|---|---|---|
| plain LSTM (128 units, 2 layers) | 0.98 | 0.54 | +0.44 | 0.52 | 0.66 |
| + L2 weight decay, lambda 1e-4 | 1.00 | 0.52 | +0.47 | 0.51 | 0.72 |
| + L2 weight decay, lambda 1e-3 | 0.96 | 0.54 | +0.41 | 0.53 | 0.67 |
| + dropout 0.3 | 0.97 | 0.59 | +0.38 | 0.57 | 0.66 |
| + dropout 0.5 | 0.95 | 0.54 | +0.40 | 0.52 | 0.69 |
| + early stopping | 0.66 | 0.49 | +0.17 | 0.47 | 0.50 |
| + data augmentation (x3) | 1.00 | 0.62 | +0.38 | 0.62 | 0.72 |
| smaller network (32 units, 1 layer) | 0.99 | 0.60 | +0.39 | 0.59 | 0.65 |
| smaller network + dropout 0.5 + L2 1e-3 + early stopping + augmentation | 0.87 | 0.59 | +0.28 | 0.58 | 0.67 |
| all fixes, 128 units, 2 layers | 0.67 | 0.55 | +0.12 | 0.52 | 0.57 |

What it shows: **data augmentation** (3 noisy copies of each training message: drop words, swap a word for its
nearest word vector) helps most, +0.10 CV F1, without lowering train accuracy: more data is the cure for
variance. **Dropout 0.3** and a **smaller network** help a little; **L2 weight decay** (lambda) barely moves it at
these values. **Early stopping** hurts here: it holds out 20% of an already tiny training fold and stops after a
few epochs, so train accuracy falls to 0.66 (now bias, not variance), and the combinations that include it
inherit that. The best LSTM (0.62) stays below logistic regression on sentence embeddings (0.72): a pretrained
sentence encoder already knows word order, so a small linear model on top needs far less data than an LSTM
learning it from 162 examples.

Serving needs only numpy: the weights are saved in `models/feedback_classifier.npz` (16 KB) and prediction is
`softmax(x @ W + b)` on the message embedding (plus the two context numbers) from the embedder the API already
loads; the chat page sends the previous question with each follow-up. Training needs scikit-learn
(experiments group); the LSTM needs PyTorch (`lstm` group: large, not installed by default or in CI or Docker).

```bash
FEEDBACK_CLASSIFIER=1 PYTHONPATH=src uv run uvicorn coastal.api:app          # chat page shows what it read
PYTHONPATH=src uv run python -m coastal.feedback_classifier "that's not what I asked"
PYTHONPATH=src uv run python -m coastal.feedback_classifier eval             # compare models on our data
PYTHONPATH=src uv run --group lstm python -m coastal.feedback_lstm           # LSTM + high-variance study (~5 min)
PYTHONPATH=src uv run python scripts/eval_natural_feedback.py                # real users; picks + saves the served model
PYTHONPATH=src uv run python scripts/benchmark_sst2.py                       # public benchmark (~3 MB, ~7 min CPU)
```

**Public benchmark** (`scripts/benchmark_sst2.py`, `results/sst2_benchmark.json`): the same pipeline on SST-2
(67k training phrases, scored on the 872-sentence validation split, whose labels are public; the test labels are
not). bge-small + logistic regression: **0.872** accuracy (train 0.90: little overfitting with this much data);
TF-IDF + logistic regression: 0.828 (train 0.98). Typical published numbers for frozen sentence embeddings +
a linear model on SST-2 are in this range; fine-tuned transformers reach ~0.91-0.95. TF-IDF's cross-validation
score on train (0.92) is inflated: SST-2's training set holds many phrases cut from the same sentences, so the
folds overlap, while the validation set has whole sentences only.

**Real user messages** (`scripts/eval_natural_feedback.py`): the "Naturally Occurring Feedback" dataset
(Don-Yehiya et al. 2024) labels 170k real chatbot turns where a user reacted to the previous answer (repeat or
rephrase, "you were wrong" with or without a correction, asks for what was missing, positive), taken from
LMSYS-Chat-1M. The script maps its categories onto ours and scores the served model on a balanced sample of
short English messages. LMSYS-Chat-1M is gated and may not be re-shared: the messages stay local
(git-ignored), only aggregate scores go to `results/natural_feedback_eval.json`. It needs the dataset's terms
accepted on Hugging Face (~1.4 GB download).

**Choosing the served model** (`model_selection` in the results). The real messages are split 50% train / 25%
validation / 25% test. Four candidates, each scored by the mean of its type macro-F1 in cross-validation on our
messages and on the real validation set (both test sets untouched):

| candidate (logistic regression on bge-small) | our CV macro-F1 | real validation macro-F1 | real validation: rephrases caught | selection score |
|---|---|---|---|---|
| our 162 messages | **0.74** | 0.33 | 2% | 0.54 |
| ours + previous question (context) | 0.74 | 0.42 | 33% | 0.58 |
| ours + 1,250 real messages | 0.59 | 0.58 | 37% | 0.58 |
| **ours + real + context (served)** | 0.58 | **0.59** | **42%** | **0.58** |

The served model, refit on our training messages plus the real train and validation messages, scored once:

| test set | type accuracy | type macro-F1 | sentiment accuracy | rephrases caught |
|---|---|---|---|---|
| real users, 625 messages | **0.61** (constant guess 0.38) | 0.61 | **0.89** (constant guess 0.78) | 48% |
| our coastal test set, 54 messages | 0.63 (was 0.67) | 0.61 | 0.76 (was 0.89) | 33% |

What it shows: **the hand-written data alone does not transfer** to real users (below a constant guess), and
**context matters**: knowing the previous question takes rephrase detection on real messages from 2% to 33%
(a rephrase only looks like one next to the question it restates). Real training data is the biggest gain on
real users; it costs a little on our own domain, because the real data has no `new_question`, no
`irrelevant_or_no_answer` and no neutral sentiment. The last three candidates are within 0.01 of each other, so
the choice between them is close; the served one is best on real users. Licence: the LMSYS-Chat-1M agreement allows using the
data to develop machine-learning models but not passing the data on, so the repo holds the trained weights and
aggregate scores, never the messages; if that agreement ended, `python -m coastal.feedback_classifier train`
rebuilds the served file from our own data only. Data: Zheng et al. 2023, "LMSYS-Chat-1M" (arXiv:2309.11998);
Don-Yehiya et al. 2024, "Learning from Naturally Occurring Feedback" (arXiv:2407.10944). Next: label real follow-ups from this
app's own logs so all six types and neutral sentiment come from real users too.

Limits and next steps: a small, hand-made dataset written by one person; the real-user test above shows it
does not transfer (it also calls "that's not what I asked" `irrelevant_or_no_answer` rather than `rephrase`).
Next: collect real follow-up messages from `requests.jsonl`, label them (an LLM could pre-label for a human to
check), check the predictions against the 👍/👎 on the same answers, and use the scores to find the answers
users push back on.

## API, MCP server and Docker
The assistant runs as three containers (`docker-compose.yml`):

| Service | What | Port |
|---|---|---|
| `api` | FastAPI app, request/response models in Pydantic (`coastal/schemas.py`), interactive docs at `/docs` | 8000 |
| `mcp` | MCP server (official `mcp` SDK) exposing my Lecce flood table and the model equations (`explain_method`) as read-only tools + a method resource | 8001 (`/mcp`) |
| `qdrant` | Vector database with the IPCC and paper collections | 6333 |

| Endpoint | Does |
|---|---|
| `POST /ask` | `{"question", "mode": "agent" \| "rag"}` → answer, tools used, token usage, **cost in USD**, latency and its breakdown (`timings_ms`), `retries`, `fallbacks`, `pii_masked`, `guardrail_flags`. Optional `Idempotency-Key` header |
| `POST /feedback` | `{"request_id", "rating": 1 \| -1, "comment"}`, joined to the answer by `request_id` |
| `GET /flood` | The flood table with filters (no LLM, no cost) |
| `GET /health` | Qdrant reachable? Claude key configured? (for people and dashboards; always 200) |
| `GET /livez` | Liveness probe: the process answers. Checks no dependency, so a Qdrant outage never restarts the API |
| `GET /readyz` | Readiness probe: 503 until the embedder and indexes are loaded (and retries a failed warm-up) |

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
About 100 tests run in a few seconds with no API key and no money spent: Claude is replaced by scripted
replies or a mock network, so the tests check our code (agent tool loop, refusals, tool errors, forced last
answer, re-ranker JSON fallback, RRF fusion, chunking, the flood table, API validation and error codes,
retries, fallback and circuit breaker, idempotency keys, probes, timings, SLOs, the MCP server through the
official MCP client) and not the model. A **contract test** (`tests/test_contract.py`) compares the OpenAPI
schema with `tests/contracts/api_contract.json` and fails on any change that would break a client (a removed
or retyped field, a new required input, a removed endpoint).
GitHub Actions (`.github/workflows/ci.yml`) runs `ruff` and `pytest`, then builds the Docker image and checks
`/health` and `/flood` in the running container, on every push and pull request.

```bash
uv run ruff check src scripts tests
uv run pytest
```

## Roadmap
Done: hybrid RAG, agent, 150-question evaluation, model / top-k / framework selection, FastAPI + MCP + Docker,
CI with an evaluation gate, Langfuse, MLflow, Terraform. Next: an expert-checked question set (questions I write
and verify myself), routing hard questions to the stronger model, a small web UI, and the AWS deployment.
