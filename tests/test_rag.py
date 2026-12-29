"""RAG answer logic with a fake search and a fake LLM (DECISIONS.md #11)."""
import pytest

import rag

HIT = {"score": 0.75, "stem": "show__ep1", "title": "Ep 1", "chunk": 0,
       "text": "Ron Johnson built the Apple Store with Steve Jobs."}


@pytest.mark.parametrize("answer, valid, invalid", [
    ("A [S1]. B [S3][S1]. C [S9].", [1, 3], [9]),
    ("[Source S1, S2, S3] Ron Johnson ...", [1, 2, 3], []),  # Ollama's format, 2026-12-18
    ("See S2 without brackets", [], []),
    ("[S1, S7]", [1], [7]),
])
def test_check_citations(answer, valid, invalid):
    assert rag.check_citations(answer, n_sources=5) == (valid, invalid)


@pytest.fixture
def one_hit(monkeypatch):
    monkeypatch.setattr(rag, "search", lambda question, k, show: [HIT])
    monkeypatch.setattr(rag, "sponsors_for", lambda stems, provider="gemini": {"show__ep1": ["Shopify"]})


def test_low_score_answers_without_calling_the_llm(monkeypatch, make_llm):
    monkeypatch.setattr(rag, "search", lambda question, k, show: [dict(HIT, score=0.52)])
    llm, factory = make_llm("should never be used")
    result = rag.answer("best pizza dough recipe", client_factory=factory)
    assert result["answer"] == rag.NO_ANSWER
    assert llm.calls == 0          # guard 1: no LLM call, no cost


def test_cited_answer_gets_sponsors_from_sql(one_hit, make_llm):
    llm, factory = make_llm("Ron Johnson built it with Steve Jobs [S1].")
    result = rag.answer("Who built the Apple Store?", client_factory=factory)
    assert result["grounded"] is True
    assert [(c["id"], c["sponsors"]) for c in result["citations"]] == [("S1", ["Shopify"])]


def test_invented_citation_is_flagged(one_hit, make_llm):
    llm, factory = make_llm("Ron Johnson built it [S1], as source [S4] says.")
    result = rag.answer("Who built the Apple Store?", client_factory=factory)
    assert result["invalid_citations"] == [4]
    assert result["grounded"] is False


def test_claim_without_citation_is_not_grounded(one_hit, make_llm):
    llm, factory = make_llm("Ron Johnson built it.")
    result = rag.answer("Who built the Apple Store?", client_factory=factory)
    assert result["grounded"] is False


def test_i_dont_know_counts_as_grounded(one_hit, make_llm):
    llm, factory = make_llm(rag.NO_ANSWER)
    assert rag.answer("Who won the cricket world cup?", client_factory=factory)["grounded"] is True
