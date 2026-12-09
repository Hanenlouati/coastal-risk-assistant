# Coastal-risk assistant – project plan

Goal: an end-to-end, production-style LLM assistant that answers coastal-flood questions about Lecce and
sea-level rise **with citations**, built to show the tools AI-engineer job posts ask for.
Principle: simplest approach that works, every choice backed by a measurement.

## Data (decided 2026-12-09)

| Source | Type | Where |
|---|---|---|
| 3 IPCC reports (AR6 WGI SPM, AR6 WGI Ch.9, SROCC Ch.4) | Text, RAG (957 chunks) | data/raw/ipcc/ (not committed) |
| 6 open-access papers (Mannarini 2025, Cappucci 2024, Perini 2016, Vafeidis 2019, Kirezci 2020, Le Gal 2023) | Text, RAG (256 chunks) + my 2 method READMEs (9 chunks) | data/raw/papers/ (SOURCES.md) |
| My Lecce flood results (coastal-flooding repo, v2, extreme sea level only) | Structured table, 216 rows: whole coast + 8 areas × 24 storm runs | data/public/lecce_flood_by_area.csv |
| Web (Tavily) | Live search | – |

Only my own flood version is used. Unused, paywalled and unpublished material lives outside the repo
(~/Documents/coastal-risk-assistant-archive/).

## Stack (approved 2026-12-09, from 30 current job posts in Paris, Munich, UAE, Italy)

| Layer | Choice | Job-post share |
|---|---|---|
| Language | Python | 70% |
| API | FastAPI + Pydantic | 27% |
| Agent | Hand-written tool loop; flood table also as an MCP server | agents 70%, MCP 17% |
| Retrieval | Qdrant + hybrid search (keyword + vector, weighted RRF, k=5); LLM re-ranker only if eval shows it pays | RAG 37% |
| LLMs | Claude Haiku 5.5 (agent, answers, re-ranker) + Claude Sonnet 5.5 (judge, strong model); OpenAI / Mistral optional in v5 | 17–20% each |
| Embeddings | Local BAAI/bge-small-en-v1.5 (fastembed, ONNX): free, no key; hybrid scores = OpenAI's | – |
| Evaluation | Retrieval metrics (Hit@5, MRR), LLM judge validated by me, my own expert questions, eval gate in CI | 50% |
| Observability | Langfuse (traces, latency, cost, scores) | LLM observability ~10% each tool |
| Tracking | MLflow | 17% |
| Packaging / CI | Docker + Compose, GitHub Actions | 30% / 27% |
| Cloud | AWS with Terraform (ask before creating paid resources) | 27% / 17% |
| Optional | Kubernetes (kind), Airflow monthly re-ingestion, small React UI | 23% / 10% / 20% |

Dropped: Kafka (1/30 posts), LangGraph, Kestra, Streamlit/Gradio.

## Measured so far (see README)

v1 keyword → v2 vector (Qdrant, HNSW) → v3 hybrid RRF (tuned with Hyperopt: test Hit@5 0.645 → 0.685) +
LLM re-ranker (best judged MRR 0.92); answers 97% relevant / 94% faithful (100 questions).
v4 agent built; its evaluation is redone on the final corpus.

## Next steps

| Step | Done means | Paid API? |
|---|---|---|
| ~~S0 Clean repo + tests + CI~~ ✅ | Unit tests (mocked Claude), ruff, GitHub Actions green | No |
| ~~Eval set~~ ✅ | 150 questions with known answers, stratified, held-out IPCC split, Wilson CIs | ~$3.30 spent |
| ~~v4 eval + v5 selection~~ ✅ | 89% pass, 84% faithful, $0.0013/answer; LangChain = same; top-k 5; Haiku default (Sonnet 100% at 21× cost) | ~$2.70 spent |
| ~~API + MCP + Docker~~ ✅ | FastAPI /ask /feedback /flood /health, Pydantic schemas, MCP flood server (stdio + HTTP), Compose with 3 services, image build checked in CI | No |
| ~~Langfuse + MLflow~~ ✅ | Traces + feedback scores in Langfuse; 9 runs in MLflow; CI eval gate (needs the repo secret) | Free tiers |
| Deploy (AWS, Terraform) | Terraform written (not applied); apply only on request | ~$15–20/month (ask) |
| Optional | Kubernetes, Airflow, React UI | – |

## Rules

- Secrets only in `.env` (git-ignored) or GitHub / cloud secrets.
- Estimate and ask before any run over ~$2.
- README results table per version: that's what recruiters read.
