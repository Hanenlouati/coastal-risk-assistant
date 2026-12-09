"""Write review/questions_by_passage.md: each sampled passage with the questions the LLM wrote for it."""
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"IPCC_AR6_WGI_SPM": "AR6 WGI Summary for Policymakers",
         "IPCC_AR6_WGI_Chapter09": "AR6 WGI Ch.9 (Ocean, cryosphere, sea level)",
         "08_SROCC_Ch04_FINAL": "SROCC Ch.4 (Sea level rise)"}

chunks = {c["id"]: c for c in json.loads((ROOT / "data/processed/chunks.json").read_text())}
kept = {r["question"] for r in csv.DictReader((ROOT / "data/eval/ground_truth_clean.csv").read_text().splitlines())}
review = {r["question"]: r for r in csv.DictReader((ROOT / "review/questions_review.csv").read_text().splitlines())}

by_chunk = defaultdict(list)
for r in csv.DictReader((ROOT / "data/eval/ground_truth.csv").read_text().splitlines()):
    by_chunk[r["chunk_id"]].append(r["question"])

by_doc = defaultdict(list)
for cid in by_chunk:
    by_doc[chunks[cid]["doc"]].append(cid)

out = ["# Questions the LLM wrote, grouped by source passage", "",
       "gpt-4o-mini read 100 random passages and wrote 5 questions per passage (500 total).",
       "Legend: ✅ search found the passage (top 5, ±1 neighbour) · ❌ missed · 🗑 removed in cleaning (vague wording)", ""]
for doc, cids in by_doc.items():
    out += [f"## {NAMES.get(doc, doc)} — {len(cids)} passages", ""]
    for cid in sorted(cids, key=lambda c: (chunks[c]["page"], c)):
        c = chunks[cid]
        words = c["text"].split()
        snippet = " ".join(words[:60]) + (" …" if len(words) > 60 else "")
        out += [f"### p.{c['page']} · `{cid}`", "", f"> {snippet}", ""]
        for q in by_chunk[cid]:
            found = review.get(q, {}).get("found_overlap") == "True"
            mark = "🗑" if q not in kept else ("✅" if found else "❌")
            out.append(f"- {mark} {q}")
        out.append("")
(ROOT / "review/questions_by_passage.md").write_text("\n".join(out))
print(len(by_chunk), "passages,", sum(map(len, by_chunk.values())), "questions")
for d, c in by_doc.items():
    print(d, len(c))
