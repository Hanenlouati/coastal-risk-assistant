"""Service level objectives (SLOs) of the /ask API, measured from its logs.

SLI = what we measure, SLO = the target. Measured from LOG_DIR (default data/logs/):
requests.jsonl (answered requests) and errors.jsonl (requests that failed after retries and fallback).

    PYTHONPATH=src uv run python -m coastal.slo                 # last 7 days
    PYTHONPATH=src uv run python -m coastal.slo --days 1 --strict   # exit 1 on a breach (cron / alert)

Why these targets: chat users wait for the answer, so latency is a user SLO (median today ~4 s; an agent
answer that takes 3 tool rounds is still under 10 s). Cost per answer protects the daily budget. A rising
fallback rate means the main model is failing even if users don't see errors yet. Answer quality is not in
the logs: it is the offline SLO of the go/no-go rule (README, "Service level objectives").
"""
import argparse
import json
import math
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

LOG_DIR = Path(os.getenv("LOG_DIR", Path(__file__).resolve().parents[2] / "data" / "logs"))

# name, comparison, target, meaning
SLOS = [
    ("availability", ">=", 0.99, "answered / all /ask requests (errors after retries + fallback count as failures)"),
    ("latency_p95_s", "<=", 10.0, "95% of answers in at most 10 s"),
    ("cost_p95_usd", "<=", 0.005, "95% of answers cost at most $0.005"),
    ("fallback_rate", "<=", 0.05, "at most 5% of answers need the fallback model"),
]


def _read(path: Path, since: datetime) -> list[dict]:
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r for r in rows if datetime.fromisoformat(r["time"]) >= since]


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0-100)."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(math.ceil(q / 100 * len(ordered)) - 1, 0)]


def measure(log_dir: Path = LOG_DIR, days: float = 7, now: datetime | None = None) -> dict:
    since = (now or datetime.now(UTC)) - timedelta(days=days)
    answered, errors = _read(log_dir / "requests.jsonl", since), _read(log_dir / "errors.jsonl", since)
    total = len(answered) + len(errors)
    latency = percentile([r["latency_ms"] / 1000 for r in answered], 95)
    cost = percentile([r["cost_usd"] for r in answered if r.get("cost_usd") is not None], 95)
    return {
        "requests": total,
        "availability": len(answered) / total if total else None,
        "latency_p95_s": latency,
        "cost_p95_usd": cost,
        "fallback_rate": sum(1 for r in answered if r.get("fallbacks")) / len(answered) if answered else None,
        "retry_rate": sum(1 for r in answered if r.get("retries")) / len(answered) if answered else None,
    }


def check(measured: dict) -> list[dict]:
    """One row per SLO; value None (no traffic) counts as met."""
    rows = []
    for name, op, target, meaning in SLOS:
        value = measured[name]
        ok = value is None or (value >= target if op == ">=" else value <= target)
        rows.append({"slo": name, "value": value, "target": f"{op} {target}", "ok": ok, "meaning": meaning})
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=float, default=7)
    parser.add_argument("--strict", action="store_true", help="exit 1 if an SLO is breached")
    args = parser.parse_args(argv)
    measured = measure(days=args.days)
    print(f"{measured['requests']} /ask requests in the last {args.days:g} days "
          f"(retry rate {measured['retry_rate'] if measured['retry_rate'] is not None else '-'})")
    rows = check(measured)
    for r in rows:
        value = "no data" if r["value"] is None else f"{r['value']:.4g}"
        print(f"{'OK    ' if r['ok'] else 'BREACH'} {r['slo']:<14} {value:>10}  target {r['target']:<9} {r['meaning']}")
    return 1 if args.strict and not all(r["ok"] for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
