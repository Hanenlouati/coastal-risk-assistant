"""Text embeddings, with a switch between two embedders (env var EMBEDDER):

- "bge-small" (default): BAAI/bge-small-en-v1.5 run locally with fastembed (ONNX runtime, no PyTorch,
  no API key, no cost). 384 numbers per text. The model (~70 MB) is downloaded once to ~/.cache/fastembed.
- "openai": text-embedding-3-small through the OpenAI API (1536 numbers), the embedder of the v2-v3
  experiments; its vectors are kept so those results stay reproducible.

bge models embed questions and passages differently (questions get an instruction prefix), so callers say
which kind they embed. All vectors are L2-normalised: dot product = cosine similarity.
"""
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SPECS = {
    "bge-small": {"model": "BAAI/bge-small-en-v1.5", "suffix": "bge_small"},
    "openai": {"model": "text-embedding-3-small", "suffix": "te3small"},
}
EMBEDDER = os.getenv("EMBEDDER", "bge-small")
if EMBEDDER not in SPECS:
    raise ValueError(f"EMBEDDER must be one of {sorted(SPECS)}, got {EMBEDDER!r}")
SUFFIX = SPECS[EMBEDDER]["suffix"]
CACHE_DIR = Path(os.getenv("FASTEMBED_CACHE", Path.home() / ".cache" / "fastembed"))

_local = None


def vectors_path(stem: str, folder: Path = ROOT / "data" / "processed", embedder: str = EMBEDDER) -> Path:
    """Where the vectors of a text set are saved, e.g. data/processed/embeddings_bge_small.npy."""
    return folder / f"{stem}_{SPECS[embedder]['suffix']}.npy"


def _normalise(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _embed_local(texts: list[str], kind: str) -> np.ndarray:
    global _local
    if _local is None:
        from fastembed import TextEmbedding
        _local = TextEmbedding(SPECS["bge-small"]["model"], cache_dir=str(CACHE_DIR))
    gen = _local.query_embed(texts) if kind == "query" else _local.passage_embed(texts)
    return np.array(list(gen))


def _embed_openai(texts: list[str], batch: int = 256) -> np.ndarray:
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv()
    client, out = OpenAI(), []
    for i in range(0, len(texts), batch):
        resp = client.embeddings.create(model=SPECS["openai"]["model"], input=texts[i:i + batch])
        out += [d.embedding for d in resp.data]
    return np.array(out)


def embed(texts: list[str], kind: str = "passage") -> np.ndarray:
    """kind: "query" for questions, "passage" for document chunks."""
    if kind not in ("query", "passage"):
        raise ValueError("kind must be 'query' or 'passage'")
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    raw = _embed_local(texts, kind) if EMBEDDER == "bge-small" else _embed_openai(texts)
    return _normalise(raw)
