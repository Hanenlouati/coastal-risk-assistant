import json

from conftest import reply, text

from coastal import rag, rerank

CHUNKS = [{"id": f"c{i}", "doc": "IPCC_AR6_WGI_SPM", "page": i, "text": f"passage {i}"} for i in range(4)]


def test_cite_uses_short_report_names():
    assert rag.cite({"doc": "08_SROCC_Ch04_FINAL", "page": 12}) == "SROCC Ch.4, p.12"
    assert rag.cite({"doc": "unknown_doc", "page": 3}) == "unknown_doc, p.3"


def test_answer_sends_context_and_returns_text(fake_claude):
    fake_claude.replies = [reply([text("0.63-1.01 m [AR6 WGI SPM, p.1]")])]
    assert rag.answer("How much by 2100?", CHUNKS) == "0.63-1.01 m [AR6 WGI SPM, p.1]"
    prompt = fake_claude.requests[0]["messages"][0]["content"]
    assert "[AR6 WGI SPM, p.2]\npassage 2" in prompt and "How much by 2100?" in prompt
    assert "temperature" not in fake_claude.requests[0]


def test_answer_handles_refusal(fake_claude):
    fake_claude.replies = [reply([], stop_reason="refusal")]
    assert rag.answer("q", CHUNKS) == "I can't answer this request."


def test_rerank_follows_model_order_and_fills_the_rest(fake_claude):
    fake_claude.replies = [reply([text(json.dumps({"ranking": [2, 0]}))])]
    ranked = rerank.rerank("q", CHUNKS, k=4)
    assert [c["id"] for c in ranked] == ["c2", "c0", "c1", "c3"]
    assert fake_claude.requests[0]["output_config"]["format"]["type"] == "json_schema"


def test_rerank_ignores_bad_indices_and_duplicates(fake_claude):
    fake_claude.replies = [reply([text(json.dumps({"ranking": [9, -1, 3, 3]}))])]
    assert [c["id"] for c in rerank.rerank("q", CHUNKS, k=2)] == ["c3", "c0"]


def test_rerank_falls_back_to_original_order_on_bad_json(fake_claude):
    fake_claude.replies = [reply([text("not json")])]
    assert [c["id"] for c in rerank.rerank("q", CHUNKS, k=3)] == ["c0", "c1", "c2"]
