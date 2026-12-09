"""v1 baseline: keyword (lexical) search with minsearch, TF-IDF scoring.

Fields searched: the chunk text and the document name.
Boost = per-field weight; a match in a boosted field raises the score more.
"""
from minsearch import Index

DEFAULT_BOOST = {"text": 1.0, "doc_title": 0.0}  # title boost hurt Hit Rate (0.586 vs 0.630), see results/retrieval_eval.json

DOC_TITLES = {
    "IPCC_AR6_WGI_SPM": "IPCC AR6 Working Group I Summary for Policymakers",
    "IPCC_AR6_WGI_Chapter09": "IPCC AR6 Chapter 9 Ocean, Cryosphere and Sea Level Change",
    "08_SROCC_Ch04_FINAL": "IPCC SROCC Chapter 4 Sea Level Rise and Implications for Low-Lying Islands, Coasts and Communities",
}


class KeywordSearch:
    def __init__(self, chunks: list[dict]):
        docs = [{**c, "doc_title": DOC_TITLES.get(c["doc"], c["doc"])} for c in chunks]
        self.index = Index(text_fields=["text", "doc_title"], keyword_fields=["doc", "id"])
        self.index.fit(docs)

    def search(self, query: str, k: int = 5, boost: dict | None = None, doc: str | None = None) -> list[dict]:
        filters = {"doc": doc} if doc else {}
        return self.index.search(query, filter_dict=filters,
                                 boost_dict=boost or DEFAULT_BOOST, num_results=k)
