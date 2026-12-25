"""Implicit-feedback classifier: data, the numpy model, training, and the flag-guarded /ask integration.
No embedding model is loaded: a tiny keyword "embedder" stands in for bge-small."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from coastal import api, embeddings, limits, tracing
from coastal import feedback_classifier as fc

KEYWORDS = ["thanks", "wrong", "meant", "vague", "answer", "what"]


def keyword_features(texts):
    """One dimension per keyword (plus a bias-ish constant): enough to make the classes separable."""
    return np.array([[float(k in t.lower()) for k in KEYWORDS] + [1.0] for t in texts])


TOY = {"text": ["thanks a lot", "great, thanks", "that's wrong", "wrong number", "I meant Lecce", "I meant 2080",
                "too vague", "vague answer", "you did not answer", "no answer at all", "what about 2060?",
                "what is SSP5?"] * 5,   # 12 messages, repeated so 5-fold cross-validation has enough per class
       "feedback_type": (["thanks_or_praise"] * 2 + ["wrong_or_ungrounded"] * 2 + ["rephrase"] * 2
                        + ["not_specific"] * 2 + ["irrelevant_or_no_answer"] * 2 + ["new_question"] * 2) * 5,
       "sentiment": (["positive"] * 2 + ["negative"] * 8 + ["neutral"] * 2) * 5}


@pytest.mark.parametrize("split", ["train", "test"])
def test_dataset_uses_only_documented_labels(split):
    data = fc.load_split(split)
    assert set(data["feedback_type"]) == set(fc.FEEDBACK_TYPES)
    assert set(data["sentiment"]) == set(fc.SENTIMENTS)
    assert all(t.strip() for t in data["text"])


def test_train_and_test_do_not_overlap():
    assert not set(fc.load_split("train")["text"]) & set(fc.load_split("test")["text"])


def test_softmax_rows_sum_to_one():
    p = fc.softmax(np.array([[1.0, 2.0, 3.0], [1000.0, 0.0, -1000.0]]))
    assert np.allclose(p.sum(axis=1), 1) and p[1, 0] == pytest.approx(1)


def test_trained_model_predicts_and_survives_save_load(tmp_path):
    model = fc.train(TOY, features=lambda d: keyword_features(d["text"]))
    path = tmp_path / "m.npz"
    model.save(path)
    loaded = fc.FeedbackClassifier.load(path)
    preds = loaded.predict_features(keyword_features(["that is wrong", "thanks!", "I meant the 100-year storm"]))
    assert [p["feedback_type"] for p in preds] == ["wrong_or_ungrounded", "thanks_or_praise", "rephrase"]
    assert [p["sentiment"] for p in preds] == ["negative", "positive", "negative"]
    assert all(0 < p["feedback_type_confidence"] <= 1 for p in preds)


def test_committed_model_matches_label_set():
    model = fc.FeedbackClassifier.load()
    assert set(model.heads["feedback_type"]["classes"]) == set(fc.FEEDBACK_TYPES)
    assert model.heads["sentiment"]["classes"] == sorted(fc.SENTIMENTS)
    assert model.context and model.heads["feedback_type"]["W"].shape == (384 + 2, len(fc.FEEDBACK_TYPES))


def test_context_features_measure_closeness_to_the_previous_question(monkeypatch):
    vectors = {"how deep is idume": [1.0, 0.0], "how deep, in metres?": [0.8, 0.6], "thanks": [0.0, 1.0]}
    monkeypatch.setattr(fc, "sentence_features", lambda texts: np.array([vectors[t] for t in texts]))
    msgs = ["how deep, in metres?", "thanks", "thanks"]
    X = fc.context_features(msgs, ["how deep is idume", "how deep is idume", ""], fc.sentence_features(msgs))
    assert np.allclose(X, [[0.8, 1.0], [0.0, 1.0], [0.0, 0.0]])   # [similarity, has previous]


def test_predict_refuses_vectors_of_another_embedder(monkeypatch):
    model = fc.train(TOY, features=lambda d: keyword_features(d["text"]))
    monkeypatch.setattr(embeddings, "EMBEDDER", "openai")
    with pytest.raises(RuntimeError):
        model.predict(["thanks"])


# ---------- /ask integration ----------

PREV = "a" * 32
PRED = {"feedback_type": "wrong_or_ungrounded", "feedback_type_confidence": 0.9,
        "sentiment": "negative", "sentiment_confidence": 0.8}


@pytest.fixture
def client(monkeypatch, tmp_path, fake_claude):
    from conftest import reply, text
    monkeypatch.setenv("WARM_UP", "0")
    monkeypatch.setattr(api, "LOG_DIR", tmp_path)
    seen = []
    monkeypatch.setattr(fc, "classify", lambda message, previous=None: seen.append(previous) or PRED)
    scores = []
    monkeypatch.setattr(tracing, "score", lambda *a, **kw: scores.append((a, kw)))
    limits.reset()
    api._ask_keys.clear()
    fake_claude.replies = [reply([text("About 0.85 km2.")])]
    with TestClient(api.app) as c:
        c.scores, c.previous_seen = scores, seen
        yield c


def test_flag_off_ignores_previous_request_id(client, monkeypatch):
    monkeypatch.setattr(api, "FEEDBACK_CLASSIFIER", False)
    body = client.post("/ask", json={"question": "That's wrong, check again", "previous_request_id": PREV}).json()
    assert body["implicit_feedback"] is None and client.scores == []


def test_flag_on_scores_the_previous_answer(client, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "FEEDBACK_CLASSIFIER", True)
    body = client.post("/ask", json={"question": "That's wrong, check again", "previous_request_id": PREV,
                                     "previous_question": "How deep is Idume?"}).json()
    assert body["implicit_feedback"] == {"request_id": PREV, **PRED}
    assert client.previous_seen == ["How deep is Idume?"]
    assert body["request_id"] != PREV
    names = {(a[0], a[1], a[2]) for a, _ in client.scores}
    assert names == {(PREV, "implicit_feedback_type", "wrong_or_ungrounded"), (PREV, "implicit_sentiment", -1)}
    assert '"source": "implicit"' in (tmp_path / "feedback.jsonl").read_text()


def test_first_message_of_a_chat_is_not_feedback(client, monkeypatch):
    monkeypatch.setattr(api, "FEEDBACK_CLASSIFIER", True)
    assert client.post("/ask", json={"question": "How much of Lecce floods?"}).json()["implicit_feedback"] is None


def test_classifier_error_does_not_fail_the_question(client, monkeypatch):
    monkeypatch.setattr(api, "FEEDBACK_CLASSIFIER", True)
    monkeypatch.setattr(fc, "classify", lambda m, p=None: (_ for _ in ()).throw(FileNotFoundError("no model")))
    r = client.post("/ask", json={"question": "thanks, and for 2060?", "previous_request_id": PREV})
    assert r.status_code == 200 and r.json()["implicit_feedback"] is None


# ---------- LSTM (comparison only; skipped where PyTorch is not installed, e.g. CI) ----------

def test_lstm_trains_on_toy_data_and_augments(monkeypatch):
    pytest.importorskip("torch")
    import random

    from coastal import feedback_lstm as fl
    rng = np.random.default_rng(0)
    monkeypatch.setattr(fc, "sentence_features", lambda words: fc.embeddings._normalise(rng.normal(size=(len(words), 8))))
    vocab = fl.Vocab(TOY["text"])
    assert vocab.encode(["thanks a lot", ""]).shape == (2, 3) and vocab.encode([""])[0, 0] == 0
    copy = fl.augment("wrong number thanks a lot", vocab, random.Random(0))   # words of the vocabulary
    assert copy and set(copy.split()) <= set(vocab.words)
    classes = sorted(set(TOY["feedback_type"]))
    cfg = fl.BASE | {"hidden": 8, "layers": 1, "epochs": 30, "augment": 1, "early_stopping": True, "patience": 30}
    model = fl.fit(TOY["text"], TOY["feedback_type"], classes, vocab, cfg, seed=0)
    acc = (fl.predict(model, vocab, TOY["text"], classes) == np.array(TOY["feedback_type"])).mean()
    assert acc > 0.5   # learns the toy classes (6 classes: chance is 0.17)
