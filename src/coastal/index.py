"""Load both Qdrant collections from the saved chunks and vectors (no PDFs, no API key needed).

    PYTHONPATH=src uv run python -m coastal.index                   # local Qdrant
    docker compose run --rm api python -m coastal.index             # Qdrant inside Compose
"""
import json

import numpy as np
from qdrant_client import QdrantClient

from coastal import papers
from coastal.ingest import load_chunks
from coastal.search_qdrant import COLLECTION, URL, build_collection
from coastal.search_v2 import EMB

if __name__ == "__main__":
    client = QdrantClient(url=URL)
    sets = [(COLLECTION, load_chunks(), EMB),
            (papers.COLLECTION, json.loads(papers.CHUNKS.read_text()), papers.EMB)]
    for name, chunks, emb in sets:
        build_collection(client, chunks, np.load(emb), collection=name)
        print(f"{client.get_collection(name).points_count:5} points -> '{name}' at {URL}")
