"""v2 in a real vector database: Qdrant (runs in Docker, see docker-compose.yml).

Same embeddings as search_v2 (coastal/embeddings.py), but stored in Qdrant with an HNSW index
(approximate nearest-neighbour search) instead of brute force in NumPy.

Load the vectors once (reuses the saved vectors, e.g. data/processed/embeddings_bge_small.npy):
    docker compose up -d
    PYTHONPATH=src uv run python -m coastal.search_qdrant
"""
import os

import numpy as np
from qdrant_client import QdrantClient, models

from coastal import tracing
from coastal.embeddings import SUFFIX, embed
from coastal.ingest import load_chunks
from coastal.search_v2 import EMB

URL = os.getenv("QDRANT_URL", "http://localhost:6333")   # http://qdrant:6333 inside Docker Compose
COLLECTION = f"ipcc_chunks_{SUFFIX}"   # one collection per embedder (vector sizes differ)


def build_collection(client: QdrantClient, chunks: list[dict], vectors: np.ndarray,
                     collection: str = COLLECTION) -> None:
    if client.collection_exists(collection):
        client.delete_collection(collection)
    client.create_collection(
        collection,
        vectors_config=models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE),
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100),  # Qdrant defaults, written out
        # Qdrant only builds HNSW once a segment is bigger than indexing_threshold (10,000 KB by
        # default); our 957 OpenAI vectors are ~5,900 KB, so it would search exactly. Set 1 KB to force
        # the index and really test HNSW. (0 means "never index".)
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=1),
    )
    client.upload_points(
        collection,
        points=[models.PointStruct(id=i, vector=v.tolist(), payload=c)
                for i, (c, v) in enumerate(zip(chunks, vectors))],
        batch_size=256,
        wait=True,
    )


class QdrantSearch:
    def __init__(self, url: str = URL, collection: str = COLLECTION):
        self.client = QdrantClient(url=url)
        self.collection = collection

    def search(self, query: str, k: int = 5, doc: str | None = None) -> list[dict]:
        with tracing.step("embed"):   # local CPU: the query embedding
            vectors = embed([query], kind="query")
        return self.search_vectors(vectors, k, doc)[0]

    def search_many(self, queries: list[str], k: int = 5) -> list[list[dict]]:
        return self.search_vectors(embed(queries, kind="query"), k)

    def search_vectors(self, vectors: np.ndarray, k: int = 5, doc: str | None = None,
                       exact: bool = False) -> list[list[dict]]:
        """exact=True does brute force inside Qdrant: used to check the HNSW index loses nothing."""
        flt = None
        if doc:
            flt = models.Filter(must=[models.FieldCondition(key="doc", match=models.MatchValue(value=doc))])
        params = models.SearchParams(exact=exact)
        requests = [models.QueryRequest(query=v.tolist(), limit=k, filter=flt, params=params, with_payload=True)
                    for v in vectors]
        out = []
        with tracing.step("qdrant"):   # time spent waiting on the vector database
            for i in range(0, len(requests), 100):
                for resp in self.client.query_batch_points(self.collection, requests=requests[i:i + 100]):
                    out.append([{**p.payload, "score": p.score} for p in resp.points])
        return out


if __name__ == "__main__":
    chunks = load_chunks()
    vectors = np.load(EMB)
    client = QdrantClient(url=URL)
    build_collection(client, chunks, vectors)
    info = client.get_collection(COLLECTION)
    print(f"{info.points_count} points in '{COLLECTION}', status={info.status}, "
          f"indexed vectors={info.indexed_vectors_count}")
