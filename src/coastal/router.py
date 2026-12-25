"""Model router: send easy questions to the cheap, fast model and hard ones to the strong model.

Rule-based on purpose: no extra LLM call, so routing is free, instant and easy to explain. A question is hard if
any of these holds (thresholds are the named constants below):
- it is long (more than LONG_QUESTION_WORDS words),
- it asks several things (MULTI_QUESTION_MARKS or more question marks),
- it asks for reasoning: compare, explain why, compute, trade-offs (HARD_PATTERNS),
- it mixes several topics (MULTI_TOPIC or more of TOPICS: flood numbers, IPCC science, papers, method, news).
Otherwise it is easy. The same rules hold for both modes (agent, rag).

On by default? No: /ask uses the router only when ROUTER=1 (coastal/api.py); otherwise the model is fixed per mode.

Why: on the agent comparison (README, "Model and design selection") Claude Haiku passed 95% of the validation
subset at $0.0012 per answer and Claude Sonnet 100% at $0.025 (21x). Paying 21x only for the questions Haiku is
likely to miss keeps most of the savings.

How to evaluate it offline (free, no API call):
1. Route every question of data/eval/agent_eval_set.csv and look at the share sent to the strong model per group
   (flood numbers should be mostly easy, mixed questions mostly hard):
       PYTHONPATH=src uv run python -m coastal.router data/eval/agent_eval_set.csv
2. Join with the cached, judged runs in data/eval/ (agent_runs.json for Haiku, variant_runs/handwritten_sonnet_k5.json
   for Sonnet, 60 questions): a good router sends to Sonnet the questions Haiku failed, and few others.
   Expected pass rate = Haiku's result on easy questions + Sonnet's on hard ones; expected cost likewise.
Running new questions through either model costs money: ask first.
"""
import os
import re
import sys

from coastal import llm

EASY_MODEL = os.getenv("ROUTER_EASY_MODEL", llm.FAST_MODEL)      # claude-haiku-5-5
HARD_MODEL = os.getenv("ROUTER_HARD_MODEL", llm.STRONG_MODEL)    # claude-sonnet-5-5 (also the fallback model)

LONG_QUESTION_WORDS = 40     # longer questions usually carry several constraints
MULTI_QUESTION_MARKS = 2     # "What ...? And why ...?"
MULTI_TOPIC = 2              # e.g. flood numbers + IPCC projections in one question

HARD_PATTERNS = {
    "compare": r"\b(compare|comparison|versus|vs\.?|difference between|differ)\b",
    "why": r"\b(why|explain how|explain why|reason)\b",
    "compute": r"\b(calculate|compute|estimate|how many times|ratio|percent(age)?)\b",
    "trade-off": r"\b(trade-?offs?|pros and cons|advantages|best option|should we)\b",
}

# One topic = roughly one tool of the agent; a question touching two needs two tools and must combine them.
# Scenario names (SSP2-4.5) are not a topic of their own: every flood-table lookup has one.
TOPICS = {
    "flood numbers": r"(\b\d+-year (storm|event)|flooded area|flood depth|how deep|volume of water)",
    "ipcc science": r"\b(ipcc|ar6|srocc|global (mean )?sea[- ]level|ice sheets?|global warming)\b",
    "papers": r"\b(papers?|stud(y|ies)|literature)\b",
    "method": r"\b(equations?|formula|bathtub|friction|attenuation|alpha|connectivity|sensitivity test)\b",
    "news": r"\b(news|recent(ly)?|this year|last year|today)\b",
}


def route(question: str, mode: str = "agent") -> tuple[str, str]:
    """(model, reason) for this question; reason names the rule that fired, or "easy"."""
    q = question.lower()
    reasons = []
    words = len(q.split())
    if words > LONG_QUESTION_WORDS:
        reasons.append(f"long ({words} words)")
    if q.count("?") >= MULTI_QUESTION_MARKS:
        reasons.append(f"{q.count('?')} sub-questions")
    reasons += [name for name, pattern in HARD_PATTERNS.items() if re.search(pattern, q)]
    topics = [name for name, pattern in TOPICS.items() if re.search(pattern, q)]
    if len(topics) >= MULTI_TOPIC:
        reasons.append("topics: " + " + ".join(topics))
    if reasons:
        return HARD_MODEL, "hard: " + ", ".join(reasons)
    return EASY_MODEL, "easy"


def _report(path: str) -> None:
    """Share of questions routed to the strong model, per group of an eval CSV (columns: group, question)."""
    import csv
    from collections import Counter
    total, hard = Counter(), Counter()
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            total[row["group"]] += 1
            hard[row["group"]] += route(row["question"])[0] == HARD_MODEL
    for group in sorted(total):
        print(f"{group:10s} {hard[group]:4d} / {total[group]:4d} routed to {HARD_MODEL}")
    print(f"{'all':10s} {sum(hard.values()):4d} / {sum(total.values()):4d}")


if __name__ == "__main__":
    _report(sys.argv[1] if len(sys.argv) > 1 else "data/eval/agent_eval_set.csv")
