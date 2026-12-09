"""v2: vector (semantic) search.

Each chunk and each query becomes an embedding (see coastal/embeddings.py: local bge-small by default,
OpenAI text-embedding-3-small for the original experiments). Score = dot product = cosine similarity.
Brute-force search in NumPy; coastal/search_qdrant.py does the same with an HNSW index.
Run once to build the embeddings:  PYTHONPATH=src uv run python -m coastal.search_v2
"""

import numpy as np

from coastal.embeddings import ROOT, embed, vectors_path
from coastal.ingest import load_chunks

EMB = vectors_path("embeddings")


class VectorSearch:
    def __init__(self, chunks: list[dict], vectors: np.ndarray):
        self.chunks = chunks
        self.vectors = vectors

    def search(self, query: str, k: int = 5, **_) -> list[dict]:
        q = embed([query], kind="query")[0]
        scores = self.vectors @ q
        top = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in top]

    def search_many(self, queries: list[str], k: int = 5) -> list[list[dict]]:
        """Embed all queries in one batch."""
        q = embed(queries, kind="query")
        scores = q @ self.vectors.T
        tops = np.argsort(-scores, axis=1)[:, :k]
        return [[{**self.chunks[i], "score": float(scores[r, i])} for i in row] for r, row in enumerate(tops)]


def load_vector_search() -> VectorSearch:
    return VectorSearch(load_chunks(), np.load(EMB))


if __name__ == "__main__":
    chunks = load_chunks()
    vectors = embed([c["text"] for c in chunks], kind="passage")
    np.save(EMB, vectors)
    print(f"{vectors.shape} embeddings -> {EMB.relative_to(ROOT)}")
