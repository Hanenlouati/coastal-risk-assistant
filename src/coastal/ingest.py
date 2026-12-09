"""Ingestion: IPCC PDFs -> clean page text -> overlapping chunks with page numbers.

Same steps as notebooks/01_ingest.ipynb, packaged as a reusable module.
Run:  uv run python -m coastal.ingest
"""
import json
import re
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
IPCC_DIR = RAW / "ipcc"
CHUNKS = ROOT / "data" / "processed" / "chunks.json"

# Only the public IPCC reports are indexed.
DOCS = ["IPCC_AR6_WGI_SPM", "IPCC_AR6_WGI_Chapter09", "08_SROCC_Ch04_FINAL"]

HEADER = re.compile(r"^(Chapter \d+ .*|.* Chapter \d+|Summary for Policymakers)$")


def clean(text: str) -> str:
    """Drop running headers and page numbers, re-join hyphenated words and lines."""
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if line.isdigit() or len(line) <= 3 or HEADER.match(line):
            continue
        lines.append(line)
    text = "\n".join(lines)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_words(text: str, size: int = 300, overlap: int = 100) -> list[str]:
    """Fixed-size word windows with overlap, so a sentence on a border stays whole in one chunk."""
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def read_pages(pdf: Path) -> list[dict]:
    reader = PdfReader(pdf)
    return [{"doc": pdf.stem, "page": i + 1, "text": p.extract_text() or ""}
            for i, p in enumerate(reader.pages)]


def drop_references(pages: list[dict]) -> list[dict]:
    """Remove the bibliography: the page where a 'References' heading appears and all pages after it."""
    first_ref = {}
    for p in pages:
        if p["doc"] not in first_ref and re.search(r"^\s*References\s*$", p["text"], re.M):
            first_ref[p["doc"]] = p["page"]
    return [p for p in pages if p["page"] < first_ref.get(p["doc"], 10**6)]


def build_chunks(size: int = 300, overlap: int = 100) -> list[dict]:
    pages = []
    for name in DOCS:
        pages += read_pages(IPCC_DIR / f"{name}.pdf")
    pages = drop_references(pages)
    chunks = []
    for p in pages:
        text = clean(p["text"])
        if len(text.split()) <= 30:          # covers, figure-only pages
            continue
        for j, piece in enumerate(chunk_words(text, size, overlap)):
            chunks.append({"id": f'{p["doc"]}_p{p["page"]}_c{j}',
                           "doc": p["doc"], "page": p["page"], "text": piece})
    return chunks


def load_chunks() -> list[dict]:
    return json.loads(CHUNKS.read_text())


if __name__ == "__main__":
    chunks = build_chunks()
    CHUNKS.parent.mkdir(parents=True, exist_ok=True)
    CHUNKS.write_text(json.dumps(chunks, ensure_ascii=False, indent=1))
    print(f"{len(chunks)} chunks -> {CHUNKS.relative_to(ROOT)}")
