"""SLO report: SLIs measured from the request and error logs, compared with the targets."""
import json
from datetime import UTC, datetime, timedelta

from coastal import slo

NOW = datetime(2026, 12, 15, 12, tzinfo=UTC)


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def answered(latency_ms, cost=0.001, fallbacks=0, age_days=0):
    return {"time": (NOW - timedelta(days=age_days)).isoformat(), "latency_ms": latency_ms, "cost_usd": cost,
            "fallbacks": fallbacks, "retries": 0}


def test_slos_met(tmp_path):
    write(tmp_path / "requests.jsonl", [answered(3000 + i * 10) for i in range(100)])
    m = slo.measure(tmp_path, days=7, now=NOW)
    assert m["requests"] == 100 and m["availability"] == 1.0 and m["latency_p95_s"] == 3.94
    assert all(r["ok"] for r in slo.check(m))


def test_breaches_are_reported_and_old_rows_ignored(tmp_path):
    write(tmp_path / "requests.jsonl", [answered(12_000, fallbacks=1)] * 10 + [answered(1000, age_days=30)] * 50)
    write(tmp_path / "errors.jsonl", [{"time": NOW.isoformat(), "status": 502}])
    rows = {r["slo"]: r for r in slo.check(slo.measure(tmp_path, days=7, now=NOW))}
    assert not rows["availability"]["ok"] and abs(rows["availability"]["value"] - 10 / 11) < 1e-9
    assert not rows["latency_p95_s"]["ok"] and not rows["fallback_rate"]["ok"]
    assert rows["cost_p95_usd"]["ok"]


def test_no_traffic_is_not_a_breach(tmp_path):
    assert all(r["ok"] and r["value"] is None for r in slo.check(slo.measure(tmp_path, now=NOW)))


def test_percentile_nearest_rank():
    assert slo.percentile([1, 2, 3, 4], 50) == 2 and slo.percentile([5], 95) == 5 and slo.percentile([], 95) is None
