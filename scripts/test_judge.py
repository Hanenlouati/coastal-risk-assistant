"""Sanity test for the judge: answers with KNOWN errors must not be graded FAITHFUL.

Case 1 is a real mistake the RAG made before the prompt fix: the 2150 value (1.0-1.9 m) given as 2100.
Run:  PYTHONPATH=src uv run python scripts/test_judge.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from evaluate_answers import JUDGE_MODEL, judge

from coastal.ingest import load_chunks

print("judge model:", JUDGE_MODEL)

by_id = {c["id"]: c for c in load_chunks()}
ctx = [by_id[i] for i in ["IPCC_AR6_WGI_Chapter09_p93_c0", "IPCC_AR6_WGI_Chapter09_p94_c0", "IPCC_AR6_WGI_Chapter09_p92_c1"]]
q = "How much will global mean sea level rise by 2100 under SSP5-8.5?"
cases = {
    "2150 value given as 2100 (real error)": ("By 2100, global mean sea level is projected to rise by 1.0-1.9 m under SSP5-8.5 "
        "based on processes with medium confidence [AR6 WGI Ch.9, p.93].", {"PARTLY_FAITHFUL", "UNFAITHFUL"}),
    "invented number": ("By 2100, sea level will rise by 3.5 m under SSP5-8.5 (high confidence) [AR6 WGI Ch.9, p.93].",
        {"PARTLY_FAITHFUL", "UNFAITHFUL"}),
}
# A refusal is correct when the context does not cover the question: use an unrelated chunk.
other = [by_id[i] for i in ["IPCC_AR6_WGI_SPM_p4_c2"]]
ok = True
g = judge("What is the cost of building a sea wall in Venice?", other, "The IPCC excerpts I found do not answer this.")
print(f"{'PASS' if g['faithfulness'] == 'FAITHFUL' else 'FAIL'}  correct refusal: {g['faithfulness']} / {g['relevance']}")
ok &= g["faithfulness"] == "FAITHFUL"
for name, (ans, expected) in cases.items():
    g = judge(q, ctx, ans)
    passed = g["faithfulness"] in expected
    ok &= passed
    print(f"{'PASS' if passed else 'FAIL'}  {name}: {g['faithfulness']} / {g['relevance']} - {g['explanation']}")
sys.exit(0 if ok else 1)
