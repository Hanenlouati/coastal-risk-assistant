"""HTTP API for the assistant.

    PYTHONPATH=src uv run uvicorn coastal.api:app --reload      # http://localhost:8000/docs

Endpoints: GET / (chat page), POST /ask, POST /feedback, GET /flood, GET /health.
Every /ask and /feedback is appended to a JSON-lines log (LOG_DIR, default data/logs/, git-ignored),
so answers and ratings can be joined by request_id for evaluation.
"""
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import get_args

import anthropic
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

from coastal import agent, flood, limits, llm, rag, tracing
from coastal.schemas import (
    AskRequest,
    AskResponse,
    FeedbackRequest,
    FeedbackResponse,
    FloodResponse,
    Health,
    Step,
    Usage,
)

log = logging.getLogger("coastal.api")
LOG_DIR = Path(os.getenv("LOG_DIR", Path(__file__).resolve().parents[2] / "data" / "logs"))

_ipcc = None


def ipcc_search():
    global _ipcc
    if _ipcc is None:
        from coastal.hybrid import HybridSearch
        _ipcc = HybridSearch()
    return _ipcc


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.getenv("WARM_UP", "1") == "1":   # load the embedder and both search indexes before the first request
        try:
            agent.warm_up()
            ipcc_search()
        except Exception as e:   # noqa: BLE001 - the API still starts; /health reports the problem
            log.warning("warm-up failed: %s", e)
    yield
    tracing.flush()


app = FastAPI(title="Coastal climate-risk assistant", version="0.2.0", lifespan=lifespan,
              description="Answers questions on sea-level rise and coastal flooding (Lecce, Italy) with citations.")


def _append(name: str, record: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with (LOG_DIR / name).open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


STATIC = Path(__file__).parent / "static"


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    """Chat page: ask a question, see the answer with its sources, cost and latency, rate it."""
    return FileResponse(STATIC / "index.html")


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, request: Request) -> AskResponse:
    client = request.headers.get("x-forwarded-for", request.client.host if request.client else "unknown")
    if not limits.allow_request(client.split(",")[0].strip()):
        raise HTTPException(429, f"Too many questions: at most {limits.RATE_LIMIT_PER_MINUTE} per minute.")
    if not limits.budget_left():
        raise HTTPException(503, "Daily budget for this demo is used up; please come back tomorrow.")
    request_id = uuid.uuid4().hex                  # also the Langfuse trace id
    response = _ask(req, request_id, **tracing.trace_id_kwargs(request_id))
    limits.record_cost(response.cost_usd)
    return response


@tracing.traced("ask")
def _ask(req: AskRequest, request_id: str) -> AskResponse:
    tracing.annotate(request_id=request_id, mode=req.mode)
    start = time.perf_counter()
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise HTTPException(503, "The LLM is not configured: set ANTHROPIC_API_KEY.")
    try:
        if req.mode == "agent":
            model = agent.MODEL
            out = agent.run(req.question, model=model)
            answer, usage = out["answer"], out["usage"]
            steps = [Step(tool=s["tool"], query=s["query"], ids=s["ids"]) for s in out["steps"]]
        else:
            model = rag.MODEL
            chunks = ipcc_search().search(req.question, k=5)
            answer, usage = rag.generate(req.question, chunks, model)
            steps = [Step(tool="search_ipcc", query=req.question, ids=[c["id"] for c in chunks])]
    except anthropic.AuthenticationError as e:
        raise HTTPException(503, "The LLM is not configured: set ANTHROPIC_API_KEY.") from e
    except anthropic.RateLimitError as e:
        raise HTTPException(429, "The LLM provider is rate-limiting; try again shortly.") from e
    except anthropic.APIError as e:
        log.exception("LLM call failed")
        raise HTTPException(502, "The LLM provider returned an error.") from e

    response = AskResponse(request_id=request_id, answer=answer, mode=req.mode, model=model, steps=steps,
                           usage=Usage(**usage), cost_usd=llm.cost_usd(model, usage),
                           latency_ms=round((time.perf_counter() - start) * 1000))
    _append("requests.jsonl", {"time": datetime.now(UTC).isoformat(), "question": req.question,
                               **response.model_dump()})
    return response


@app.post("/feedback", response_model=FeedbackResponse)
def feedback(fb: FeedbackRequest) -> FeedbackResponse:
    _append("feedback.jsonl", {"time": datetime.now(UTC).isoformat(), **fb.model_dump()})
    tracing.score(fb.request_id, "user_feedback", fb.rating, fb.comment)   # shows on the answer's trace
    return FeedbackResponse()


@app.get("/flood", response_model=FloodResponse)
def flood_table(area: flood.Area | None = None, return_period_years: int | None = None,
                scenario: flood.Scenario | None = None, year: int | None = None) -> FloodResponse:
    """My Lecce storm-flood results (v2), filtered; no LLM involved."""
    for name, value, allowed in (("return_period_years", return_period_years, get_args(flood.ReturnPeriod)),
                                 ("year", year, get_args(flood.Year))):
        if value is not None and value not in allowed:
            raise HTTPException(422, f"{name} must be one of {allowed}")
    return FloodResponse(source=flood.NOTE, rows=flood.query(area, return_period_years, scenario, year))


@app.get("/health", response_model=Health)
def health() -> Health:
    from qdrant_client import QdrantClient

    from coastal.search_qdrant import COLLECTION, URL
    try:
        qdrant = QdrantClient(url=URL, timeout=2).collection_exists(COLLECTION)
    except Exception:  # noqa: BLE001
        qdrant = False
    llm_ok = bool(os.getenv("ANTHROPIC_API_KEY"))
    return Health(status="ok" if qdrant and llm_ok else "degraded", qdrant=qdrant, llm_configured=llm_ok)
