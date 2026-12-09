"""Model and design selection for the agent, on the frozen evaluation set (data/eval/agent_eval_set.csv).

Variants (the baseline is the hand-written agent, Claude Haiku, top-k 5 = scripts/evaluate_agent.py):
1. framework: the same agent built with LangChain (coastal/agent_langchain.py), all 150 questions
2. top-k:     3 and 8 passages per search call, on the 100 questions that need search (ipcc, papers, mixed)
3. model (opt-in, --with-model, ~$2.30): Claude Sonnet as the agent on a stratified 60-question subset, judged
Checks without a judge come from evaluate_agent.grade; costs and latencies are measured per answer.

    PYTHONPATH=src uv run python scripts/compare_agents.py      # about $0.45 (framework + top-k)
"""
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_agent import RUNS, grade, judge, wilson  # noqa: E402

from coastal import agent, agent_langchain, llm, tracing  # noqa: E402

CACHE = ROOT / "data" / "eval" / "variant_runs"
OUT = ROOT / "results" / "agent_comparison.json"
SUBSET = {"flood": 16, "ipcc": 22, "papers": 10, "mixed": 6, "off_topic": 6}   # 60, stratified by group


MAX_USD = 4.0   # hard stop for one variant (agent + judge spend in this run)


def run_variant(name, questions, runner, top_k=5, judged=False, model=None):
    path = CACHE / f"{name}.json"
    runs = json.loads(path.read_text()) if path.exists() else {}
    agent.TOP_K = top_k
    spent = [0.0]

    def one(q):
        if spent[0] >= MAX_USD:
            print(f"cost guard: {name} stopped at ${spent[0]:.2f}")
            return
        out = runs.get(q["question"])
        if out is None:
            t = time.perf_counter()
            out = runner(q["question"])
            out["latency_s"] = round(time.perf_counter() - t, 2)
            spent[0] += llm.cost_usd(model or agent.MODEL, out["usage"]) or 0
        if judged and q["group"] != "off_topic" and "judge" not in out:
            out["judge"] = judge(q, out)
            spent[0] += llm.cost_usd(llm.STRONG_MODEL, out["judge"]["usage"]) or 0
        runs[q["question"]] = out

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(one, questions))
    path.write_text(json.dumps(runs, indent=1, ensure_ascii=False))
    agent.TOP_K = 5
    return runs


def summarise(questions, runs, model):
    rows = [{**q, **grade(q, runs[q["question"]])} for q in questions]
    by = {}
    for r in rows:
        by.setdefault(r["group"], []).append(r["pass"])
    judged = [runs[q["question"]]["judge"] for q in questions if runs[q["question"]].get("judge")]
    lat = sorted(runs[q["question"]]["latency_s"] for q in questions)
    cost = sum(llm.cost_usd(model, runs[q["question"]]["usage"]) or 0 for q in questions)
    out = {"n": len(rows), "pass_rate": round(sum(r["pass"] for r in rows) / len(rows), 3),
           "ci95": wilson(sum(r["pass"] for r in rows), len(rows)),
           "by_group": {g: round(sum(v) / len(v), 3) for g, v in by.items()},
           "cost_per_answer_usd": round(cost / len(rows), 5), "median_latency_s": lat[len(lat) // 2]}
    if judged:
        out["judge_faithful"] = round(sum(j["faithful"] for j in judged) / len(judged), 3)
        out["judge_relevant"] = round(sum(j["relevance"] == "RELEVANT" for j in judged) / len(judged), 3)
    return out


def main():
    CACHE.mkdir(exist_ok=True)
    qs = list(csv.DictReader((ROOT / "data" / "eval" / "agent_eval_set.csv").open()))
    base = json.loads(RUNS.read_text())
    search_qs = [q for q in qs if q["group"] in ("ipcc", "papers", "mixed")]
    subset = [q for g, n in SUBSET.items() for q in [x for x in qs if x["group"] == g][:n]]
    agent.warm_up()

    lc = run_variant("langchain_haiku_k5", qs, lambda q: agent_langchain.run(q))
    k3 = run_variant("handwritten_haiku_k3", search_qs, agent.run, top_k=3)
    k8 = run_variant("handwritten_haiku_k8", search_qs, agent.run, top_k=8)
    with_model = "--with-model" in sys.argv
    if with_model:
        sonnet = run_variant("handwritten_sonnet_k5", subset, lambda q: agent.run(q, model=llm.STRONG_MODEL),
                             judged=True, model=llm.STRONG_MODEL)
        subset = [q for q in subset if q["question"] in sonnet]       # compare on what ran if the guard stopped it
    tracing.flush()

    haiku = agent.MODEL
    out = {
        "framework (150 questions, Haiku, k=5)": {
            "hand-written loop": summarise(qs, base, haiku), "LangChain create_agent": summarise(qs, lc, haiku)},
        "top-k (100 search questions, Haiku)": {
            "k=3": summarise(search_qs, k3, haiku), "k=5": summarise(search_qs, base, haiku),
            "k=8": summarise(search_qs, k8, haiku)},
    }
    if with_model:
        out["model (60-question stratified subset, k=5)"] = {
            "Claude Haiku 5.5": summarise(subset, base, haiku),
            "Claude Sonnet 5.5": summarise(subset, sonnet, llm.STRONG_MODEL)}
    OUT.write_text(json.dumps(out, indent=1))
    for exp, variants in out.items():
        print(exp)
        for name, m in variants.items():
            extra = f" faithful={m['judge_faithful']}" if "judge_faithful" in m else ""
            print(f"  {name:24s} pass={m['pass_rate']:.3f} {m['ci95']} ${m['cost_per_answer_usd']:.5f}/answer "
                  f"{m['median_latency_s']}s{extra} {m['by_group']}")


if __name__ == "__main__":
    main()
