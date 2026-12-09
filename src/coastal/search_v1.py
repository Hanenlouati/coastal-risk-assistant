"""v1 baseline: keyword (lexical) search with minsearch, TF-IDF scoring.

Fields searched: the chunk text, the document name and, optionally, `questions`: 3 questions per chunk written
by an LLM (doc2query, scripts/generate_doc_questions.py), the same idea as the question / answer fields of the
LLM Zoomcamp FAQ index. Boost = per-field weight, tuned with Hyperopt (scripts/tune_boost.py, tune_qa_boost.py).
"""
import json
from pathlib import Path

from minsearch import Index

ROOT = Path(__file__).resolve().parents[2]
DOC_QUESTIONS = ROOT / "data" / "processed" / "doc_questions.json"

# title boost tuned with Hyperopt: best ~0 (results/boost_tuning.json)
DEFAULT_BOOST = {"text": 1.0, "doc_title": 0.0}

DOC_TITLES = {
    "IPCC_AR6_WGI_SPM": "IPCC AR6 Working Group I Summary for Policymakers",
    "IPCC_AR6_WGI_Chapter09": "IPCC AR6 Chapter 9 Ocean, Cryosphere and Sea Level Change",
    "08_SROCC_Ch04_FINAL": "IPCC SROCC Chapter 4 Sea Level Rise and Implications for Low-Lying Islands, Coasts and Communities",
}


def load_doc_questions() -> dict[str, list[str]]:
    return json.loads(DOC_QUESTIONS.read_text()) if DOC_QUESTIONS.exists() else {}


class KeywordSearch:
    def __init__(self, chunks: list[dict], questions: dict[str, list[str]] | None = None,
                 boost: dict | None = None):
        fields = ["text", "doc_title"] + (["questions"] if questions else [])
        docs = [{**c, "doc_title": DOC_TITLES.get(c["doc"], c["doc"]),
                 **({"questions": " ".join(questions.get(c["id"], []))} if questions else {})} for c in chunks]
        self.index = Index(text_fields=fields, keyword_fields=["doc", "id"])
        self.index.fit(docs)
        self.boost = boost or DEFAULT_BOOST

    def search(self, query: str, k: int = 5, boost: dict | None = None, doc: str | None = None) -> list[dict]:
        filters = {"doc": doc} if doc else {}
        return self.index.search(query, filter_dict=filters, boost_dict=boost or self.boost, num_results=k)
