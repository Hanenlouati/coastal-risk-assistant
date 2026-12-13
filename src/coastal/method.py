"""The equations and parameters of my Lecce flood model (v2, the version behind flood_metrics), exactly as written
in its repository.

One fixed source (data/public/flood_method.json, copied by hand from github.com/Hanenlouati/coastal-flooding) so
"which formula / what is k" questions are answered from the model's own text, never paraphrased from search
results. Used by the agent's explain_method tool and the MCP server.
"""
from functools import cache
from pathlib import Path

from pydantic import BaseModel, Field

JSON = Path(__file__).resolve().parents[2] / "data" / "public" / "flood_method.json"


class Equation(BaseModel):
    name: str
    plain: str
    latex: str


class Parameter(BaseModel):
    symbol: str
    meaning: str
    unit: str
    value: str


class Source(BaseModel):
    file: str
    section: str


class Topic(BaseModel):
    id: str
    version: str = Field(description='v2 = current method; shared steps say "same step as v1"')
    title: str
    summary: str
    equations: list[Equation]
    parameters: list[Parameter]
    sources: list[Source]


class Method(BaseModel):
    source_repo: str
    source_commit: str
    cite_as: str
    note: str
    topics: list[Topic]


@cache
def method() -> Method:
    return Method.model_validate_json(JSON.read_text())


def topic_ids() -> list[str]:
    return [t.id for t in method().topics]


def get(topic: str) -> Topic | None:
    wanted = topic.strip().lower()
    return next((t for t in method().topics if t.id == wanted), None)


def as_text(topic: str) -> str:
    """What the LLM reads: the topic's equations and parameters, word for word, with the source to cite."""
    m, t = method(), get(topic or "")
    if t is None:
        lines = [f"Unknown topic {topic!r}. Available topics:"]
        lines += [f"- {x.id}: {x.title}" for x in m.topics]
        return "\n".join(lines)
    out = [f"{t.title}  [{t.version}]  (cite as {m.cite_as})", t.summary]
    if t.equations:
        out.append("Equations (quote exactly):")
        out += [f"- {e.name}: {e.plain}    LaTeX: {e.latex}" for e in t.equations]
    if t.parameters:
        out.append("Parameters:")
        out += [f"- {p.symbol}: {p.meaning}" + (f" [{p.unit}]" if p.unit else "") + (f" = {p.value}" if p.value else "")
                for p in t.parameters]
    out.append(f"Source: {m.source_repo} (commit {m.source_commit}), "
               + "; ".join(f"{s.file} § {s.section}" for s in t.sources))
    return "\n".join(out)

