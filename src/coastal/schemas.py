"""Request and response models of the HTTP API (validated by Pydantic, documented at /docs)."""
from typing import Literal

from pydantic import BaseModel, Field

from coastal.flood import FloodRow


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000,
                          examples=["How deep will a 100-year storm flood Lecce in 2080 under SSP5-8.5?"])
    mode: Literal["agent", "rag"] = Field(
        "agent", description="agent: Claude picks tools (IPCC, papers, flood table, web); rag: IPCC search + answer")
    previous_request_id: str | None = Field(
        None, pattern=r"^[0-9a-f]{32}$",
        description=("request_id of the answer this message follows, in the same chat. With FEEDBACK_CLASSIFIER=1 "
                     "the message is read as implicit feedback on that answer (coastal/feedback_classifier.py)"))
    previous_question: str | None = Field(
        None, max_length=1000,
        description="the question of that previous answer: helps tell a rephrase from a new question")


class Step(BaseModel):
    tool: str
    query: str
    ids: list[str] = Field(default_factory=list, description="chunk ids the tool returned")


class Usage(BaseModel):
    input_tokens: int = Field(0, description="input tokens not read from or written to the prompt cache")
    output_tokens: int = 0
    cache_creation_input_tokens: int = Field(0, description="input tokens written to the prompt cache")
    cache_read_input_tokens: int = Field(0, description="input tokens read from the prompt cache")


class ImplicitFeedback(BaseModel):
    """What this message says about the previous answer, as predicted by the feedback classifier."""
    request_id: str = Field(description="the previous answer, whose trace got the scores")
    feedback_type: str = Field(examples=["wrong_or_ungrounded"])
    feedback_type_confidence: float
    sentiment: Literal["positive", "neutral", "negative"]
    sentiment_confidence: float


class AskResponse(BaseModel):
    request_id: str
    answer: str
    mode: Literal["agent", "rag"]
    model: str
    steps: list[Step]
    usage: Usage
    cost_usd: float | None = Field(description="LLM cost of this request; null for a model without a known price")
    latency_ms: int
    timings_ms: dict[str, int] = Field(
        default_factory=dict,
        description=("Where the time went: own time of each step (llm, qdrant, embed, tool.<name>), app = our code "
                     "outside every step, total = latency_ms. Steps + app = total."),
        examples=[{"llm": 3500, "tool.flood_metrics": 2, "qdrant": 180, "embed": 90, "app": 30, "total": 3802}])
    retries: int = Field(0, description="LLM calls retried after a transient error (timeout, 429, 5xx)")
    fallbacks: int = Field(0, description="LLM calls answered by the fallback model after the main one failed")
    route_reason: str | None = Field(None, description="why the router picked `model` (ROUTER=1); null: fixed model",
                                     examples=["hard: compare, topics: flood numbers + ipcc science"])
    implicit_feedback: ImplicitFeedback | None = Field(
        None, description="FEEDBACK_CLASSIFIER=1 and previous_request_id given: how this message rates that answer")
    pii_masked: list[str] = Field(default_factory=list,
                                  description="kinds of personal data masked in the question before any use, e.g. email")
    guardrail_flags: list[str] = Field(default_factory=list,
                                       description="output checks that failed, e.g. no_citation (flagged, not blocked)")


class FeedbackRequest(BaseModel):
    request_id: str = Field(pattern=r"^[0-9a-f]{32}$", description="request_id returned by /ask")
    rating: Literal[1, -1] = Field(description="1 = good answer, -1 = bad answer")
    comment: str | None = Field(None, max_length=2000)


class FeedbackResponse(BaseModel):
    status: Literal["recorded"] = "recorded"


class FloodResponse(BaseModel):
    source: str
    rows: list[FloodRow]


class Liveness(BaseModel):
    status: Literal["alive"] = "alive"


class Readiness(BaseModel):
    ready: bool
    warmed_up: bool = Field(description="embedder and search indexes loaded")


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    qdrant: bool
    llm_configured: bool
