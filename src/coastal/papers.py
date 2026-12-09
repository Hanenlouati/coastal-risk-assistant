"""Second corpus: research papers on coastal flooding in Italy (Lecce, Puglia, Italian coasts).

Kept apart from the IPCC corpus (own chunk file, own Qdrant collection) so the v1-v3 evaluation,
which is built on IPCC questions, stays unchanged. The agent reaches it through the search_papers tool.

The corpus (data/raw/papers/) is 6 open-access (CC BY) papers; list and licences in data/raw/papers/SOURCES.md.

Build once (needs Qdrant running; local embedder, no API key):
    PYTHONPATH=src uv run python -m coastal.papers
"""
import json
import logging
import re
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient

from coastal.embeddings import SUFFIX, embed, vectors_path
from coastal.ingest import RAW, chunk_words, clean, read_pages
from coastal.search_qdrant import URL, QdrantSearch, build_collection
from coastal.search_v1 import KeywordSearch

ROOT = Path(__file__).resolve().parents[2]
CHUNKS = ROOT / "data" / "processed" / "papers_chunks.json"
EMB = vectors_path("papers_embeddings")
COLLECTION = f"paper_chunks_{SUFFIX}"

# file in data/raw/papers/ -> short citation (list and licences: data/raw/papers/SOURCES.md).
PAPER_DIR = RAW / "papers"
PAPERS = {
    "Mannarini_2025_Lecce_dune_breaches": "Mannarini et al. 2025 (Lecce)",
    "Cappucci_2024_inundation_scenarios": "Cappucci et al. 2024",
    "Perini_2016_coastal_vulnerability_methods": "Perini et al. 2016",
    "LeGal_2023_European_coastal_flood_database_preprint": "Le Gal et al. 2023",
    "Kirezci_2020_extreme_sea_levels": "Kirezci et al. 2020",
    "Vafeidis_2019_water_level_attenuation": "Vafeidis et al. 2019",
}
# My own public method write-ups (github.com/Hanenlouati/coastal-flooding, commit 50f8d78), Markdown.
# Only the method sections are indexed: the main README's "Key results" are v1 numbers, while the flood tool
# serves v2, so including them would give two different answers to one question.
DOCS_MD = {
    "coastal_flooding_README": ("Lecce flood model, README", ["", "Method", "Data sources"]),
    "coastal_flooding_v2_README": ("Lecce flood model v2, README",
                                   ["", "What changes from v1", "Equations", "Sensitivity test (k and α)",
                                    "Results for Lecce (extreme sea level)"]),
}
REFS = re.compile(r"^\s*(References|Bibliography|Riferimenti)\s*\d*\s*$", re.M | re.I)


def cite_paper(chunk: dict) -> str:
    """PDF pages are numbers, Markdown sections are titles: [Kirezci et al. 2020, p.4], [... README, § Method]."""
    page = chunk["page"]
    return f"{chunk['source']}, p.{page}" if isinstance(page, int) else f"{chunk['source']}, § {page}"


def markdown_sections(text: str) -> list[tuple[str, str]]:
    """(title, plain text) per level-2 section; level-3 sections stay inside their parent. "" = the intro."""
    sections, title, lines = [], "", []
    for line in text.splitlines():
        if line.startswith("## "):
            sections.append((title, lines))
            title, lines = line[3:].strip(), []
        elif not line.startswith("# "):
            lines.append(line)
    sections.append((title, lines))
    out = []
    for title, body in sections:
        plain = "\n".join(body)
        plain = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", plain)          # images and badges
        plain = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", plain)      # links -> their text
        plain = re.sub(r"[*`]", "", plain)
        out.append((title, " ".join(plain.split())))
    return out


def build_markdown_chunks() -> list[dict]:
    chunks = []
    for doc, (source, keep) in DOCS_MD.items():
        for i, (title, text) in enumerate(markdown_sections((PAPER_DIR / f"{doc}.md").read_text())):
            if title not in keep or len(text.split()) <= 30:
                continue
            for j, piece in enumerate(chunk_words(text)):
                chunks.append({"id": f"{doc}_s{i}_c{j}", "doc": doc, "source": source,
                               "page": title or "Overview", "text": piece})
    return chunks


def build_chunks() -> list[dict]:
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    chunks = []
    for rel, source in PAPERS.items():
        pages = read_pages(PAPER_DIR / f"{rel}.pdf")
        doc = Path(rel).name
        for p in pages:
            text = p["text"]
            ref = REFS.search(text)
            if ref:                     # stop at the bibliography
                text = text[:ref.start()]
            text = clean(text)
            if len(text.split()) > 30:
                for j, piece in enumerate(chunk_words(text)):
                    chunks.append({"id": f"{doc}_p{p['page']}_c{j}", "doc": doc, "source": source,
                                   "page": p["page"], "text": piece})
            if ref:
                break
    return chunks + build_markdown_chunks()


class PaperSearch:
    """Hybrid search (keyword + vector, weighted RRF with the settings tuned on IPCC questions)."""

    def __init__(self):
        from coastal.hybrid import TUNED, weighted_rrf
        self._fuse, self._tuned = weighted_rrf, TUNED
        self.keyword = KeywordSearch(json.loads(CHUNKS.read_text()))
        self.vector = QdrantSearch(collection=COLLECTION)

    def search(self, query: str, k: int = 5) -> list[dict]:
        kw = self.keyword.search(query, k=self._tuned["pool"])
        vec = self.vector.search(query, k=self._tuned["pool"])
        return self._fuse(kw, vec, **self._tuned, k=k)


if __name__ == "__main__":
    chunks = build_chunks()
    vectors = embed([c["text"] for c in chunks], kind="passage")   # first, so a failed API call leaves the old index intact
    CHUNKS.write_text(json.dumps(chunks, ensure_ascii=False))
    np.save(EMB, vectors)
    build_collection(QdrantClient(url=URL), chunks, vectors, collection=COLLECTION)
    by_doc = {}
    for c in chunks:
        by_doc[c["source"]] = by_doc.get(c["source"], 0) + 1
    for s, n in by_doc.items():
        print(f"{n:5}  {s}")
    print(f"{len(chunks)} chunks -> Qdrant collection '{COLLECTION}'")
