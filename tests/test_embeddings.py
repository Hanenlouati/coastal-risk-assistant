from pathlib import Path

import numpy as np
import pytest

from coastal import embeddings


def test_vectors_path_has_embedder_suffix():
    assert embeddings.vectors_path("x", Path("/d"), "bge-small") == Path("/d/x_bge_small.npy")
    assert embeddings.vectors_path("x", Path("/d"), "openai") == Path("/d/x_te3small.npy")


def test_normalise_gives_unit_vectors():
    v = embeddings._normalise(np.array([[3.0, 4.0], [1.0, 0.0]]))
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0)


def test_embed_rejects_unknown_kind():
    with pytest.raises(ValueError):
        embeddings.embed(["text"], kind="document")


def test_embed_empty_list_needs_no_model():
    assert embeddings.embed([]).shape == (0, 0)


def test_embed_uses_query_or_passage_mode(monkeypatch):
    seen = []
    monkeypatch.setattr(embeddings, "EMBEDDER", "bge-small")
    monkeypatch.setattr(embeddings, "_embed_local",
                        lambda texts, kind: seen.append(kind) or np.ones((len(texts), 4)))
    out = embeddings.embed(["a", "b"], kind="query")
    assert seen == ["query"] and out.shape == (2, 4)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0)
