"""Run only the method questions of the evaluation set (group "method"): no judge, about $0.005 with Claude Haiku.

Pass = explain_method used and the exact expected value in the answer (same grade() as scripts/evaluate_agent.py).

    PYTHONPATH=src uv run python scripts/evaluate_method.py      # writes data/eval/method_runs.json
"""
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_agent import grade  # noqa: E402

from coastal import agent, llm  # noqa: E402

OUT = ROOT / "data" / "eval" / "method_runs.json"


def main():
    rows = [r for r in csv.DictReader((ROOT / "data" / "eval" / "agent_eval_set.csv").open()) if r["group"] == "method"]
    out, cost = [], 0.0
    for r in rows:
        t = time.perf_counter()
        run = agent.run(r["question"])
        latency = round(time.perf_counter() - t, 2)
        c = llm.cost_usd(agent.MODEL, run["usage"]) or 0
        cost += c
        tools = [s["tool"] for s in run["steps"]]
        ok = grade(r, run)["pass"]
        out.append({**r, "pass": ok, "tools": tools, "answer": run["answer"], "cost": c, "latency_s": latency})
        print(f"{'PASS' if ok else 'FAIL'} [{r['split']}] {r['question']}\n  tools={tools} ${c:.4f} {latency}s")
    test = [o for o in out if o["split"] == "test"]
    print(f"passed {sum(o['pass'] for o in out)}/{len(out)} (test {sum(o['pass'] for o in test)}/{len(test)}), "
          f"cost ${cost:.4f}")
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
