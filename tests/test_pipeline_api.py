"""Status rules and API contract, using a fake retriever and a fake LLM."""

import pytest
from fastapi.testclient import TestClient

from app.api import app, get_retriever
from app.config import settings
from app.pipeline import NOT_FOUND_MESSAGE, answer_question
from app.retrieval import Retriever
from app.schemas import Chunk, Hit, LLMAnswer, QueryRequest


class FakeRetriever:
    def __init__(self, score: float):
        self.score = score

    def __len__(self):
        return 1

    def search(self, query, mode="hybrid", k=None):
        chunk = Chunk(chunk_id="policy::0000", doc="policy.txt", location="1. Leave", text="Staff get 20 days.")
        return [Hit(chunk=chunk, rerank_score=self.score)]


def fake_llm(citations, answerable=True):
    def _llm(question, label_map):
        return LLMAnswer(answerable=answerable, answer="20 days.", citations=citations), {
            "prompt_tokens": 10, "completion_tokens": 3}
    return _llm


def broken_llm(question, label_map):
    raise TimeoutError("LLM did not answer")


@pytest.fixture(autouse=True)
def temp_event_db(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "events_db", tmp_path / "events.sqlite")
    monkeypatch.setattr(settings, "llm_mode", "llm")


REQ = QueryRequest(question="How many leave days?")


def test_valid_citation_is_answered():
    assert answer_question(REQ, FakeRetriever(5.0), llm=fake_llm(["S1"])).status == "ANSWERED"


def test_invented_citation_is_partial():
    res = answer_question(REQ, FakeRetriever(5.0), llm=fake_llm(["S7"]))
    assert res.status == "PARTIAL" and "invented" in res.reason


def test_low_score_is_not_found_and_llm_is_not_called():
    res = answer_question(REQ, FakeRetriever(-9.0), llm=broken_llm)
    assert res.status == "NOT_FOUND"


def test_llm_saying_no_support_is_not_found():
    res = answer_question(REQ, FakeRetriever(5.0), llm=fake_llm([], answerable=False))
    assert res.status == "NOT_FOUND" and res.answer == NOT_FOUND_MESSAGE


def test_llm_failure_falls_back_to_quoting_evidence():
    res = answer_question(REQ, FakeRetriever(5.0), llm=broken_llm)
    assert res.status == "PARTIAL" and res.citations[0].chunk_id == "policy::0000"


def test_api_health_and_empty_index():
    app.dependency_overrides[get_retriever] = Retriever.empty
    try:
        client = TestClient(app)
        assert client.get("/health").json()["chunks"] == 0
        res = client.post("/query", json={"question": "anything at all?"})
        assert res.status_code == 200 and res.json()["status"] == "ERROR"
        assert client.post("/query", json={"question": "x"}).status_code == 422  # too short
        assert client.get("/metrics").json()["total_queries"] == 1
    finally:
        app.dependency_overrides.clear()
