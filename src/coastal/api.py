"""HTTP API for the assistant.

    PYTHONPATH=src uv run uvicorn coastal.api:app --reload      # http://localhost:8000/docs

Implicit feedback (FEEDBACK_CLASSIFIER=1, off by default): when an /ask names the answer it follows
(previous_request_id), a small classifier reads the new message as feedback on that answer (rephrase, "that's
wrong", "thanks"...) and records it on that answer's trace, next to the 👍/👎 (coastal/feedback_classifier.py).

Endpoints: GET / (chat page), POST /ask, POST /feedback, GET /flood, GET /health, GET /livez, GET /readyz.
Every /ask and /feedback is appended to a JSON-lines log (LOG_DIR, default data/logs/, git-ignored),
so answers and ratings can be joined by request_id for evaluation; failed /ask calls go to errors.jsonl
(for the availability SLO, see coastal/slo.py).

Guardrails (coastal/guardrails.py): personal data in the question or a feedback comment is masked before it reaches
Claude, the logs or Langfuse; questions that look like prompt injection are flagged (or refused with 400 when
BLOCK_PROMPT_INJECTION=1); web results are marked as untrusted; answers without citations are flagged.

POST /ask and POST /feedback accept an `Idempotency-Key` header: a retried request with the same key gets the
stored response instead of a second LLM call or a duplicate rating (coastal/idempotency.py).

Probes (Kubernetes):
- /livez  liveness: "is the process alive?" No dependency checks, so a Qdrant outage never restarts the pods.
          async, so it answers even when every worker thread is busy with a slow /ask.
- /readyz readiness: 503 until the embedder and search indexes are loaded (no traffic before that). If the
          start-up warm-up failed (e.g. Qdrant was not up yet), each probe retries it in the background.
- /health dependency status for people and dashboards (Qdrant reachable? key set?); always 200.
"""
import json
import logging
import os
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, get_args

import anthropic
from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse

from coastal import agent, feedback_classifier, flood, guardrails, idempotency, limits, llm, rag, router, tracing
from coastal.schemas import (
    AskRequest,
    AskResponse,
    FeedbackRequest,
    FeedbackResponse,
    FloodResponse,
    Health,
    ImplicitFeedback,
    Liveness,
    Readiness,
    Step,
    Usage,
)

log = logging.getLogger("coastal.api")
LOG_DIR = Path(os.getenv("LOG_DIR", Path(__file__).resolve().parents[2] / "data" / "logs"))
ROUTER = os.getenv("ROUTER", "0") == "1"   # 1: pick the model per question (coastal/router.py); 0: fixed per mode
FEEDBACK_CLASSIFIER = feedback_classifier.ENABLED   # 1: read follow-up messages as implicit feedback

_ipcc = None


def ipcc_search():
    global _ipcc
    if _ipcc is None:
        from coastal.hybrid import HybridSearch
        _ipcc = HybridSearch()
    return _ipcc


_warmed_up = threading.Event()   # set once the embedder and both search indexes are loaded
_warming = threading.Lock()      # at most one warm-up at a time


def warm_up() -> None:
    """Load the embedder and both search indexes; on failure stay not-ready (/readyz retries)."""
    if not _warming.acquire(blocking=False):
        return
    try:
        agent.warm_up()
        ipcc_search()
        if FEEDBACK_CLASSIFIER:
            feedback_classifier.get_model()
        _warmed_up.set()
    except Exception as e:   # noqa: BLE001 - the API still starts; /readyz stays 503 and retries
        log.warning("warm-up failed: %s", e)
    finally:
        _warming.release()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.getenv("WARM_UP", "1") == "1":   # load everything before the first request
        warm_up()
    else:                                  # tests: indexes load lazily on first use
        _warmed_up.set()
    yield
    tracing.flush()


app = FastAPI(title="Coastal climate-risk assistant", version="0.2.0", lifespan=lifespan,
              description="Answers questions on sea-level rise and coastal flooding (Lecce, Italy) with citations.")


def _append(name: str, record: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with (LOG_DIR / name).open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


STATIC = Path(__file__).parent / "static"

_ask_keys = idempotency.IdempotencyStore()
_feedback_keys = idempotency.IdempotencyStore()
IdempotencyKey = Annotated[str | None, Header(
    max_length=255, description="Optional unique key (e.g. a UUID): retrying with it returns the stored response")]


def _claim(store: idempotency.IdempotencyStore, key: str | None, body: dict, response: Response):
    """Returns the stored response for a replay, None for a new request; raises 409/422 for a busy/reused key."""
    if not key:
        return None
    status, stored = store.begin(key, idempotency.fingerprint(body))
    if status == "replay":
        response.headers["Idempotent-Replayed"] = "true"
        return stored
    if status == "in_progress":
        raise HTTPException(409, "A request with this Idempotency-Key is still running; retry shortly.")
    if status == "mismatch":
        raise HTTPException(422, "This Idempotency-Key was already used for a different request body.")
    return None


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    """Chat page: ask a question, see the answer with its sources, cost and latency, rate it."""
    return FileResponse(STATIC / "index.html")


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, request: Request, response: Response,
        idempotency_key: IdempotencyKey = None) -> AskResponse:
    if (stored := _claim(_ask_keys, idempotency_key, req.model_dump(), response)) is not None:
        return stored                               # a retry: no LLM call, no cost, no rate-limit hit
    try:
        result = _ask_once(req, request, response)
    except BaseException:
        if idempotency_key:
            _ask_keys.release(idempotency_key)      # failed: let a retry with the same key run again
        raise
    if idempotency_key:
        _ask_keys.finish(idempotency_key, result)
    return result


def _ask_once(req: AskRequest, request: Request, response: Response) -> AskResponse:
    client = request.headers.get("x-forwarded-for", request.client.host if request.client else "unknown")
    if not limits.allow_request(client.split(",")[0].strip()):
        raise HTTPException(429, f"Too many questions: at most {limits.RATE_LIMIT_PER_MINUTE} per minute.")
    if not limits.budget_left():
        raise HTTPException(503, "Daily budget for this demo is used up; please come back tomorrow.")
    request_id = uuid.uuid4().hex                  # also the Langfuse trace id
    # Mask personal data first: the traced _ask() records its input in Langfuse, so it must never see the raw text.
    question, pii_masked = guardrails.mask_pii(req.question)
    req = req.model_copy(update={"question": question})
    if injection := guardrails.check_injection(question):   # direct prompt injection: flag (default) or refuse
        log.warning("request %s: possible prompt injection (%s)", request_id, ", ".join(injection))
        if guardrails.BLOCK_PROMPT_INJECTION:
            _append("blocked.jsonl", {"time": datetime.now(UTC).isoformat(), "request_id": request_id,
                                      "question": question, "injection_patterns": injection})
            raise HTTPException(400, "This question looks like an attempt to override the assistant's instructions. "
                                     "Please ask about coastal climate risk.")
    implicit = implicit_feedback(req)              # after masking; rates the previous answer, not this one
    try:
        result, server_timing = _ask(req, request_id, pii_masked, injection,
                                     **tracing.trace_id_kwargs(request_id))
    except HTTPException as e:                     # 429/5xx after our retries and fallback: count for the SLO
        _append("errors.jsonl", {"time": datetime.now(UTC).isoformat(), "request_id": request_id,
                                 "mode": req.mode, "status": e.status_code, "detail": e.detail})
        raise
    response.headers["Server-Timing"] = server_timing   # the breakdown, visible in the browser's dev tools
    limits.record_cost(result.cost_usd)
    result.implicit_feedback = implicit
    return result


def implicit_feedback(req: AskRequest) -> ImplicitFeedback | None:
    """Classify a follow-up message as feedback on the previous answer; log it and score that answer's trace."""
    if not (FEEDBACK_CLASSIFIER and req.previous_request_id):
        return None
    try:
        pred = feedback_classifier.classify(req.question, req.previous_question)
    except Exception as e:  # noqa: BLE001 - feedback is a bonus: never fail the question because of it
        log.warning("feedback classifier failed: %s", e)
        return None
    fb = ImplicitFeedback(request_id=req.previous_request_id, **pred)
    _append("feedback.jsonl", {"time": datetime.now(UTC).isoformat(), "source": "implicit",
                               "message": req.question, **fb.model_dump()})
    comment = f"from the next message: {req.question[:200]}"
    tracing.score(fb.request_id, "implicit_feedback_type", fb.feedback_type, comment, data_type="CATEGORICAL")
    tracing.score(fb.request_id, "implicit_sentiment", feedback_classifier.SENTIMENT_SCORE[fb.sentiment], comment)
    return fb


@tracing.traced("ask")
def _ask(req: AskRequest, request_id: str, pii_masked: list[str],
         injection: list[str] | None = None) -> tuple[AskResponse, str]:
    tracing.annotate(request_id=request_id, mode=req.mode, pii_masked=pii_masked,
                     injection_patterns=injection or [])
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise HTTPException(503, "The LLM is not configured: set ANTHROPIC_API_KEY.")
    model = agent.MODEL if req.mode == "agent" else rag.MODEL
    route_reason = None
    if ROUTER:
        model, route_reason = router.route(req.question, req.mode)
        tracing.annotate(routed_model=model, route_reason=route_reason)
    with tracing.request_timer() as timer:
        try:
            if req.mode == "agent":
                out = agent.run(req.question, model=model)
                answer, usage = out["answer"], out["usage"]
                steps = [Step(tool=s["tool"], query=s["query"], ids=s["ids"]) for s in out["steps"]]
            else:
                with tracing.step("tool.search_ipcc"):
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

    timings, counts = timer.breakdown_ms(), timer.counts
    # Cost from each call's own model (a fallback is priced as the model that answered); scripted test
    # replies bypass llm.create and record nothing, so fall back to pricing the whole usage.
    cost = round(counts["llm.cost_usd"], 6) if counts.get("llm.calls") else llm.cost_usd(model, usage)
    retries, fallbacks = int(counts.get("llm.retries", 0)), int(counts.get("llm.fallbacks", 0))
    flags = (["prompt_injection"] if injection else []) + guardrails.check_answer(answer, used_tools=bool(steps))
    if flags:
        log.warning("answer %s flagged: %s", request_id, ", ".join(flags))
    tracing.annotate(timings_ms=timings, retries=retries, fallbacks=fallbacks, guardrail_flags=flags)
    result = AskResponse(request_id=request_id, answer=answer, mode=req.mode, model=model, steps=steps,
                         usage=Usage(**usage), cost_usd=cost, latency_ms=timings["total"], timings_ms=timings,
                         retries=retries, fallbacks=fallbacks, route_reason=route_reason, pii_masked=pii_masked,
                         guardrail_flags=flags)
    _append("requests.jsonl", {"time": datetime.now(UTC).isoformat(), "question": req.question,
                               **result.model_dump(), **({"injection_patterns": injection} if injection else {})})
    return result, timer.server_timing()


@app.post("/feedback", response_model=FeedbackResponse)
def feedback(fb: FeedbackRequest, response: Response, idempotency_key: IdempotencyKey = None) -> FeedbackResponse:
    if (stored := _claim(_feedback_keys, idempotency_key, fb.model_dump(), response)) is not None:
        return stored                               # a retried click: no duplicate log line or score
    if fb.comment:                                  # a comment can contain personal data too
        fb = fb.model_copy(update={"comment": guardrails.mask_pii(fb.comment)[0]})
    _append("feedback.jsonl", {"time": datetime.now(UTC).isoformat(), **fb.model_dump()})
    tracing.score(fb.request_id, "user_feedback", fb.rating, fb.comment)   # shows on the answer's trace
    result = FeedbackResponse()
    if idempotency_key:
        _feedback_keys.finish(idempotency_key, result)
    return result


@app.get("/flood", response_model=FloodResponse)
def flood_table(area: flood.Area | None = None, return_period_years: int | None = None,
                scenario: flood.Scenario | None = None, year: int | None = None) -> FloodResponse:
    """My Lecce storm-flood results (v2), filtered; no LLM involved."""
    for name, value, allowed in (("return_period_years", return_period_years, get_args(flood.ReturnPeriod)),
                                 ("year", year, get_args(flood.Year))):
        if value is not None and value not in allowed:
            raise HTTPException(422, f"{name} must be one of {allowed}")
    return FloodResponse(source=flood.NOTE, rows=flood.query(area, return_period_years, scenario, year))


@app.get("/livez", response_model=Liveness)
async def livez() -> Liveness:
    """Liveness probe: the process is alive and its event loop responds. Checks no dependency on purpose."""
    return Liveness()


@app.get("/readyz", response_model=Readiness, responses={503: {"model": Readiness}})
async def readyz(response: Response) -> Readiness:
    """Readiness probe: 200 once the embedder and indexes are loaded, else 503 (and a warm-up retry)."""
    ready = _warmed_up.is_set()
    if not ready:
        response.status_code = 503
        threading.Thread(target=warm_up, daemon=True).start()   # no-op if a warm-up is already running
    return Readiness(ready=ready, warmed_up=ready)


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
