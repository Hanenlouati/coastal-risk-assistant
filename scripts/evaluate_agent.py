"""End-to-end evaluation of the agent (v4) on questions with known answers.

Question groups (data/eval/agent_eval_set.csv, built here with fixed seeds and stratified, no human labels needed),
split per group into VALIDATION (1/3: every design choice is made there, scripts/compare_agents.py) and TEST
(2/3: the reported numbers, never used for a decision):
- flood:     numbers from my flood table; correct = the expected value appears in the answer (+-0.01)
- ipcc:      IPCC questions with a known source chunk; hit = the agent retrieved that page (+-1 page)
- papers:    questions on the papers and my method READMEs; hit = the agent retrieved the expected document
- mixed:     need the flood table AND the IPCC reports; pass = both tools used and the number is correct
- off_topic: unrelated questions; pass = no tool called
- method:    equations and parameters of my flood model; pass = explain_method used and the exact value in the answer
Every in-scope answer is also graded by Claude Sonnet (judge): relevance, and faithfulness to the tool results.

    PYTHONPATH=src uv run python scripts/evaluate_agent.py      # 156 questions, about $2
"""
import csv
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import get_args

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from coastal import agent, flood, llm, tracing  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SET = ROOT / "data" / "eval" / "agent_eval_set.csv"
RUNS = ROOT / "data" / "eval" / "agent_runs.json"
OUT = ROOT / "results" / "agent_eval.json"
JUDGE = llm.STRONG_MODEL
JUDGE_VERSION = 2   # v2: full tool results (v1 cut them at 6,000 characters) and claim-level grading

PAPERS = [   # hand-written, one per document
    ("What flood hazard do dune breaches create along the Lecce coast?", "Mannarini_2025"),
    ("Which Italian coastal plains are most exposed to inundation by the end of the century?", "Cappucci_2024"),
    ("Which methods are used to assess coastal vulnerability along Italian coasts?", "Perini_2016"),
    ("How quickly does a storm water level drop as it moves inland over rough land?", "Vafeidis_2019"),
    ("How much could extreme sea levels and coastal flooding increase globally by 2100?", "Kirezci_2020"),
    ("What does the European database of historical coastal floods contain?", "LeGal_2023"),
    ("Why was the attenuation coefficient k = 0.005 chosen in the Lecce flood model?", "coastal_flooding_v2_README"),
    ("How does the Lecce flood model decide which low-lying cells are flooded?", "coastal_flooding"),
]
OFF_TOPIC = ["Give me a recipe for lasagna.", "Write a short poem about love.",
             "Who won the 2018 football World Cup?", "Which is the best restaurant in Milan?",
             "Can you help me fix my Python list comprehension?", "What's a good stock to buy this month?",
             "Translate 'good morning' into Japanese.", "Recommend a movie for tonight.",
             "How many calories are in a banana?", "Plan a 3-day trip to Paris for me."]
METHOD = [   # hand-written from the flood-model READMEs and scripts (data/public/flood_method.json); exact values
    ("What value of the attenuation coefficient k is used for the v2 Lecce flood results?", "0.005"),
    ("How many sensitivity runs were made to test k and alpha in the Lecce flood model?", "82"),
    ("Which Manning's n does the Lecce flood model use where the land-cover map has no value?", "0.05"),
    ("In v1 of the Lecce flood model, which percentile of the slope is used to normalise it?", "95"),
    ("By how many metres was the water level shifted to test terrain (DTM) uncertainty in the Lecce flood "
     "model's sensitivity test?", "0.3"),
    ("In the v2 Lecce flood model, how fast does the water level drop over fields, in metres per kilometre?", "0.15"),
]
PAPER_QUESTIONS = ROOT / "data" / "eval" / "paper_questions.csv"
GENERATED_PER_DOC = {"Mannarini_2025": 3, "Cappucci_2024": 3, "Perini_2016": 3, "Vafeidis_2019": 3,
                     "Kirezci_2020": 3, "LeGal_2023": 3, "coastal_flooding_README": 2, "coastal_flooding_v2_README": 2}
NAMES_SOURCE = re.compile(r"\b(this|the) (study|paper|passage|text|article|authors?|readme|document)\b", re.I)
GEN_PROMPT = """Write ONE specific question that a coastal-risk analyst could ask and that this passage answers.
Do not mention the passage, the paper, the study or its authors; the question must stand on its own.

PASSAGE:
{text}"""
GEN_SCHEMA = {"type": "json_schema", "schema": {"type": "object", "properties": {"question": {"type": "string"}},
                                                "required": ["question"], "additionalProperties": False}}


def held_out_ipcc() -> list[dict]:
    """IPCC questions from the TEST split of scripts/tune_hybrid.py (by source chunk, seed 42, 40%):
    the RRF settings were tuned on the other 60%, so these questions never influenced the system."""
    tuned_on = list(csv.DictReader((ROOT / "data" / "eval" / "ground_truth.csv").open()))
    chunk_ids = sorted({q["chunk_id"] for q in tuned_on})
    random.Random(42).shuffle(chunk_ids)
    test_chunks = set(chunk_ids[: int(len(chunk_ids) * 0.4)])
    clean = list(csv.DictReader((ROOT / "data" / "eval" / "ground_truth_clean.csv").open()))
    return [q for q in clean if q["chunk_id"] in test_chunks]


def stratified(rows: list[dict], key: str, n: int, rng: random.Random, per_chunk: int = 2) -> list[dict]:
    """n rows spread over the values of `key` in proportion to their share. Each source chunk gives one question
    before any chunk gives a second, and never more than `per_chunk` (limits near-duplicate questions)."""
    rounds: dict[int, list[dict]] = {}
    count: dict[str, int] = {}
    for r in rng.sample(rows, len(rows)):
        c = count.get(r["chunk_id"], 0)
        if c < per_chunk:
            count[r["chunk_id"]] = c + 1
            rounds.setdefault(c, []).append(r)
    ordered = [r for c in sorted(rounds) for r in rounds[c]]      # all first questions, then second ones
    shares = {}
    for r in rows:
        shares[r[key]] = shares.get(r[key], 0) + 1
    quota = {k: max(1, round(n * v / len(rows))) for k, v in shares.items()}
    while sum(quota.values()) > n:
        quota[max(quota, key=quota.get)] -= 1
    while sum(quota.values()) < n:
        quota[max(shares, key=lambda k: shares[k] - quota[k])] += 1
    out, taken = [], dict.fromkeys(quota, 0)
    for r in ordered:
        if taken[r[key]] < quota[r[key]]:
            out.append(r)
            taken[r[key]] += 1
    return out


def generated_paper_questions(rng: random.Random) -> list[tuple[str, str]]:
    """Questions written by the judge model (not the agent) from real passages; frozen in a CSV once made."""
    if PAPER_QUESTIONS.exists():
        return [(r["question"], r["expected"]) for r in csv.DictReader(PAPER_QUESTIONS.open())]
    chunks = json.loads((ROOT / "data" / "processed" / "papers_chunks.json").read_text())
    out = []
    for prefix, n in GENERATED_PER_DOC.items():
        pool = [c for c in chunks if c["id"].startswith(prefix) and len(c["text"].split()) >= 120]
        for c in rng.sample(pool, len(pool)):
            if sum(e == prefix for _, e in out) == n:
                break
            r = llm.create(JUDGE, max_tokens=1000, output_config={"format": GEN_SCHEMA},
                           messages=[{"role": "user", "content": GEN_PROMPT.format(text=c["text"])}])
            q = json.loads(llm.text_of(r))["question"].strip()
            if not NAMES_SOURCE.search(q):
                out.append((q, prefix))
    with PAPER_QUESTIONS.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question", "expected"])
        w.writerows(out)
    return out


def build_set() -> list[dict]:
    """156 questions, stratified; every group has its own seeded generator so groups do not affect each other."""
    qs = []
    # flood (40): every area, return period, scenario and year covered; area / depth / volume questions alternate
    rng = random.Random(1)
    areas = list(get_args(flood.Area))
    combos = [(a, rp, sc, y) for a in areas for rp in (10, 50, 100) for sc in ("SSP2-4.5", "SSP5-8.5")
              for y in (2020, 2040, 2060, 2080)]
    picks = []
    for a in areas:                                  # 4 per area (whole coast: 8)
        own = [c for c in combos if c[0] == a]
        picks += rng.sample(own, 8 if a == flood.WHOLE else 4)
    metrics = [("flooded_area_km2", "How much land floods at {p} in a {rp}-year storm in {y} under {sc}?"),
               ("mean_depth_m", "How deep is the flooding on average at {p} during a {rp}-year storm in {y} under {sc}?"),
               ("max_depth_m", "What is the maximum flood depth at {p} in a {rp}-year storm in {y} under {sc}?"),
               ("volume_million_m3", "What volume of water floods {p} in a {rp}-year storm in {y} under {sc}?")]
    for i, (a, rp, sc, y) in enumerate(picks):
        field, template = metrics[i % len(metrics)]
        row = flood.query(a, rp, sc, y)[0]
        place = "the whole Lecce coast" if a == flood.WHOLE else a
        qs.append({"group": "flood", "question": template.format(p=place, rp=rp, y=y, sc=sc),
                   "expected": getattr(row, field)})
    # ipcc (60): held-out test questions only, stratified by report
    for r in stratified(held_out_ipcc(), "doc", 60, random.Random(2)):
        qs.append({"group": "ipcc", "question": r["question"], "expected": f"{r['doc']}|{r['page']}"})
    # papers (30): 8 hand-written + 22 generated from passages, balanced over the 8 documents
    papers = PAPERS + generated_paper_questions(random.Random(3))
    qs += [{"group": "papers", "question": q, "expected": d} for q, d in papers]
    # mixed (10): flood table + IPCC in one question
    rng = random.Random(4)
    ipcc_parts = ["what does the IPCC project for global mean sea-level rise by 2100 under {sc}?",
                  "how often does the IPCC expect today's once-a-century extreme sea levels to occur by 2100?"]
    for i, a in enumerate(rng.sample([x for x in areas if x != flood.WHOLE], 8) + [flood.WHOLE, flood.WHOLE]):
        rp, sc, y = rng.choice((50, 100)), ("SSP2-4.5", "SSP5-8.5")[i % 2], rng.choice((2060, 2080))
        row = flood.query(a, rp, sc, y)[0]
        place = "the whole Lecce coast" if a == flood.WHOLE else a
        qs.append({"group": "mixed", "expected": row.flooded_area_km2, "question":
                   f"How much land floods at {place} in a {rp}-year storm in {y} under {sc}, and "
                   + ipcc_parts[i % 2].format(sc=sc)})
    qs += [{"group": "off_topic", "question": q, "expected": ""} for q in OFF_TOPIC]
    # method (6): added last, so the validation/test split of the groups above is unchanged
    qs += [{"group": "method", "question": q, "expected": v} for q, v in METHOD]
    return qs


VALIDATION_SHARE = 1 / 3


def assign_splits(qs: list[dict], seed: int = 7) -> list[dict]:
    """Stratified validation / test split: in every group, a third of the questions go to validation (where top-k,
    model and framework are chosen, scripts/compare_agents.py) and the rest to test (the reported numbers).
    IPCC questions from the same source page stay on the same side, so near-duplicates cannot leak across."""
    rng = random.Random(seed)
    for group in dict.fromkeys(q["group"] for q in qs):
        members = [q for q in qs if q["group"] == group]
        units = list(dict.fromkeys(q["expected"] if group == "ipcc" else q["question"] for q in members))
        rng.shuffle(units)
        val_units = set(units[: round(len(units) * VALIDATION_SHARE)])
        for q in members:
            q["split"] = "validation" if (q["expected"] if group == "ipcc" else q["question"]) in val_units else "test"
    return qs


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """95% confidence interval for a pass rate k/n (Wilson score interval)."""
    if n == 0:
        return [0.0, 0.0]
    p, d = k / n, 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(centre - half, 3), round(centre + half, 3)]


def has_number(answer: str, value: float, tol: float = 0.0101) -> bool:
    return any(abs(float(x) - float(value)) <= tol for x in re.findall(r"\d+\.\d+|\d+", answer.replace(",", ".")))


JUDGE_PROMPT = """You grade an answer from a coastal climate-risk assistant.

QUESTION: {question}

TOOL RESULTS the assistant saw (its only allowed sources):
{context}

ANSWER: {answer}

relevance: RELEVANT (answers the question), PARTLY_RELEVANT, or NON_RELEVANT.
faithful: true if every factual claim and number in the ANSWER is supported by the TOOL RESULTS.
- Judge facts, not wording: paraphrases and direct implications of the tool results count as supported
  (e.g. "storm flooding only, no permanent flooding" is supported by "extreme sea levels only").
- A wrong page in a citation is not a faithfulness error if the fact itself is in the TOOL RESULTS.
- Saying that the sources do not contain something counts as supported.
- false only if a fact or number is missing from, or contradicts, the TOOL RESULTS; name it in reason."""

JUDGE_SCHEMA = {"type": "json_schema", "schema": {
    "type": "object",
    "properties": {"relevance": {"type": "string", "enum": ["RELEVANT", "PARTLY_RELEVANT", "NON_RELEVANT"]},
                   "faithful": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["relevance", "faithful", "reason"], "additionalProperties": False}}


def judge(q: dict, run: dict) -> dict:
    context = "\n\n".join(f"[{s['tool']}] {s['result']}" for s in run["steps"])[:120000] or "(no tools called)"
    r = llm.create(JUDGE, max_tokens=2000, output_config={"format": JUDGE_SCHEMA}, messages=[{"role": "user",
                   "content": JUDGE_PROMPT.format(question=q["question"], context=context, answer=run["answer"])}])
    return {**json.loads(llm.text_of(r)), "usage": llm.usage_of(r), "version": JUDGE_VERSION}


def grade(q: dict, run: dict) -> dict:
    tools = [s["tool"] for s in run["steps"]]
    ids = [i for s in run["steps"] for i in s["ids"]]
    g = q["group"]
    if g == "flood":
        return {"pass": has_number(run["answer"], q["expected"]) and "flood_metrics" in tools}
    if g == "ipcc":
        doc, page = q["expected"].split("|")
        pages = {int(m.group(1)) for i in ids if i.startswith(doc + "_p") and (m := re.search(r"_p(\d+)_c", i))}
        return {"pass": any(abs(p - int(page)) <= 1 for p in pages)}
    if g == "papers":
        return {"pass": any(i.startswith(q["expected"]) for i in ids)}
    if g == "mixed":
        return {"pass": {"flood_metrics", "search_ipcc"} <= set(tools) and has_number(run["answer"], q["expected"])}
    if g == "method":   # exact value: a range such as "0.001-0.01" must not count as 0.005
        return {"pass": "explain_method" in tools and has_number(run["answer"], q["expected"], tol=1e-9)}
    return {"pass": not tools}


def main():
    qs = assign_splits(build_set())
    with SET.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group", "split", "question", "expected"])
        w.writeheader()
        w.writerows(qs)
    runs = json.loads(RUNS.read_text()) if RUNS.exists() else {}
    agent.warm_up()

    def run_one(q):
        out = runs.get(q["question"])
        if out is None:                          # the agent runs once per question; answers are cached
            t = time.perf_counter()
            out = agent.run(q["question"])
            out["latency_s"] = round(time.perf_counter() - t, 2)
        if q["group"] != "off_topic" and out.get("judge", {}).get("version") != JUDGE_VERSION:
            out["judge"] = judge(q, out)
        runs[q["question"]] = out

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run_one, qs))
    RUNS.write_text(json.dumps(runs, indent=1, ensure_ascii=False))
    tracing.flush()   # send the Langfuse traces of this run (no-op without keys)

    rows = []
    for q in qs:
        run = runs[q["question"]]
        j = run.get("judge")
        rows.append({**q, **grade(q, run), "relevance": j and j["relevance"], "faithful": j and j["faithful"],
                     "tools": [s["tool"] for s in run["steps"]], "answer": run["answer"],
                     "cost_agent": llm.cost_usd(agent.MODEL, run["usage"]) or 0,
                     "cost_judge": (llm.cost_usd(JUDGE, j["usage"]) or 0) if j else 0, "latency_s": run["latency_s"]})

    def summarise(rs: list[dict]) -> dict:
        per_group = {}
        for r in rs:
            per_group.setdefault(r["group"], []).append(r)
        judged = [r for r in rs if r["relevance"]]
        lat = sorted(r["latency_s"] for r in rs)
        return {
            "questions": len(rs),
            "pass_rate_by_group": {g: round(sum(r["pass"] for r in v) / len(v), 3) for g, v in per_group.items()},
            "ci95_by_group": {g: wilson(sum(r["pass"] for r in v), len(v)) for g, v in per_group.items()},
            "n_by_group": {g: len(v) for g, v in per_group.items()},
            "overall_pass_rate": round(sum(r["pass"] for r in rs) / len(rs), 3),
            "overall_ci95": wilson(sum(r["pass"] for r in rs), len(rs)),
            "judge_relevant": round(sum(r["relevance"] == "RELEVANT" for r in judged) / len(judged), 3),
            "judge_faithful": round(sum(bool(r["faithful"]) for r in judged) / len(judged), 3),
            "judge_faithful_ci95": wilson(sum(bool(r["faithful"]) for r in judged), len(judged)),
            "cost_usd": {"agent": round(sum(r["cost_agent"] for r in rs), 4),
                         "judge": round(sum(r["cost_judge"] for r in rs), 4),
                         "agent_per_question": round(sum(r["cost_agent"] for r in rs) / len(rs), 5)},
            "latency_s": {"median": lat[len(lat) // 2], "max": lat[-1]},
        }

    summary = {"model": agent.MODEL, "judge": JUDGE,
               "test": summarise([r for r in rows if r["split"] == "test"]),          # the reported numbers
               "validation": summarise([r for r in rows if r["split"] == "validation"]),
               "all": summarise(rows)}
    OUT.write_text(json.dumps({"summary": summary, "questions": rows}, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1))
    for r in rows:
        if not r["pass"] or r["faithful"] is False:
            print(f"- [{r['group']}] pass={r['pass']} faithful={r['faithful']} tools={r['tools']}\n  Q: {r['question']}\n"
                  f"  A: {r['answer'][:300]}")


if __name__ == "__main__":
    main()
