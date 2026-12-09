"""CI evaluation gate: run the real agent on a small fixed set and fail the build if quality drops.

12 questions with checks that need no LLM judge: 10 flood numbers (exact value from the flood table must be in
the answer) and 2 off-topic questions (no tool may be called). Cost about $0.01 per run with Claude Haiku.
Skips (exit 0) when ANTHROPIC_API_KEY is not set, e.g. in forks.

    PYTHONPATH=src uv run python scripts/eval_gate.py      # exit 1 if pass rate < THRESHOLD
"""
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

THRESHOLD = 0.9


def main() -> int:
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("eval gate skipped: no ANTHROPIC_API_KEY")
        return 0
    from evaluate_agent import has_number

    from coastal import agent, llm
    rows = list(csv.DictReader((ROOT / "data" / "eval" / "agent_eval_set.csv").open()))
    flood_qs = [r for r in rows if r["group"] == "flood"][::4][:10]       # every 4th: all 4 question types
    off_topic = [r for r in rows if r["group"] == "off_topic"][:2]
    passed, cost = 0, 0.0
    for r in flood_qs + off_topic:
        out = agent.run(r["question"])
        tools = [s["tool"] for s in out["steps"]]
        ok = (has_number(out["answer"], float(r["expected"])) and "flood_metrics" in tools) if r["group"] == "flood" \
            else not tools
        passed += ok
        cost += llm.cost_usd(agent.MODEL, out["usage"]) or 0
        print(f"{'PASS' if ok else 'FAIL'} [{r['group']}] {r['question']}")
    rate = passed / len(flood_qs + off_topic)
    print(f"pass rate {rate:.2f} (threshold {THRESHOLD}), cost ${cost:.4f}")
    return 0 if rate >= THRESHOLD else 1


if __name__ == "__main__":
    sys.exit(main())
