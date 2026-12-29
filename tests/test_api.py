"""API endpoints with the DB, LLM and queue swapped for fakes (DECISIONS.md #9, #10).

dependency_overrides replaces Depends(get_db) / Depends(get_llm_factory);
monkeypatch replaces module-level names (Celery's group, rag.search).
"""
from types import SimpleNamespace as NS

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import APIConnectionError

import api
import rag


class FakeDB:
    """psycopg stand-in: each execute() serves the next scripted result."""

    def __init__(self, *results):
        self.results = list(results)
        self.params = []            # what each query was called with

    def execute(self, sql, params=None):
        self.params.append(params)
        self.current = self.results.pop(0)
        return self

    def fetchall(self):
        return self.current

    def fetchone(self):
        return self.current


@pytest.fixture
def client():
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()    # never leak fakes into other tests


def use_db(*results) -> FakeDB:
    db = FakeDB(*results)
    api.app.dependency_overrides[api.get_db] = lambda: db
    return db


def use_llm(factory) -> None:
    api.app.dependency_overrides[api.get_llm_factory] = lambda: factory


def failing_factory(provider, model=None):
    """An LLM client whose every call fails like an unreachable server."""
    def create(**kwargs):
        raise APIConnectionError(request=httpx.Request("POST", "http://llm.invalid"))
    return NS(chat=NS(completions=NS(create=create))), "fake-model"


# ---------- read endpoints ----------

def test_top_sponsors(client):
    db = use_db([{"name": "WorkOS", "episodes": 5}])
    r = client.get("/sponsors/top?limit=5")
    assert r.status_code == 200
    assert r.json() == [{"name": "WorkOS", "episodes": 5}]
    assert db.params == [("gemini", 5)]      # values go in as %s parameters


@pytest.mark.parametrize("query", ["limit=0", "limit=101", "limit=abc", "provider=gpt"])
def test_bad_input_is_422_and_no_sql_runs(client, query):
    db = use_db()
    r = client.get(f"/sponsors/top?{query}")
    assert r.status_code == 422
    assert db.params == []


def test_unknown_show_is_404(client):
    use_db(None)                             # SELECT id FROM shows -> no row
    assert client.get("/shows/nope/sponsors").status_code == 404


def test_known_show_reports_coverage_with_sponsors(client):
    db = use_db({"id": 7}, {"episodes": 2, "processed": 2}, [])
    r = client.get("/shows/hard-fork/sponsors")
    assert r.status_code == 200
    assert r.json() == {"episodes": 2, "processed": 2, "sponsors": []}  # processed, none found
    # %s values follow their place in the SQL: the coverage query's ON comes before WHERE
    assert db.params[1:] == [("gemini", 7), (7, "gemini")]


# ---------- /extract ----------

def test_extract_keeps_real_and_drops_invented(client, make_llm, sponsor_json):
    llm, factory = make_llm(sponsor_json(
        ("BetterHelp", "This episode is sponsored by BetterHelp"),
        ("Efani", "Efani keeps your number safe"),            # not in the text
    ))
    use_llm(factory)
    r = client.post("/extract", json={"text": "This episode is sponsored by BetterHelp. Visit betterhelp.com/x"})
    assert r.status_code == 200
    assert [s["name"] for s in r.json()["sponsors"]] == ["BetterHelp"]
    assert [d["name"] for d in r.json()["dropped"]] == ["Efani"]


def test_extract_rejects_tiny_text(client):
    assert client.post("/extract", json={"text": "hi"}).status_code == 422


def test_extract_llm_failure_is_502(client):
    use_llm(failing_factory)
    r = client.post("/extract", json={"text": "This episode is sponsored by BetterHelp."})
    assert r.status_code == 502
    assert "APIConnectionError" in r.json()["detail"]


# ---------- /jobs ----------

def test_create_job_queues_one_task_per_episode(client, monkeypatch):
    queued = []

    class FakeGroup:                         # instead of celery.group: no Redis needed
        def __init__(self, signatures):
            queued.extend(signatures)

        def apply_async(self):
            return NS(id="job-1", save=lambda: None)

    monkeypatch.setattr(api, "group", FakeGroup)
    r = client.post("/jobs", json={"provider": "ollama", "skip_existing": False, "max_episodes": 2})
    assert r.status_code == 202              # accepted, not finished
    assert r.json() == {"job_id": "job-1", "total": 2}
    first_two = [f.stem for f in sorted(api.DATA_DIR.glob("*.txt"))][:2]
    assert [sig.args for sig in queued] == [(stem, "ollama") for stem in first_two]


def test_unknown_job_is_404(client, monkeypatch):
    monkeypatch.setattr(api, "GroupResult", NS(restore=lambda job_id, app=None: None))
    assert client.get("/jobs/nope").status_code == 404


def test_job_status_counts(client, monkeypatch):
    task = lambda ready, failed: NS(ready=lambda: ready, failed=lambda: failed)
    job = NS(results=[task(True, False), task(True, True), task(False, False)], ready=lambda: False)
    monkeypatch.setattr(api, "GroupResult", NS(restore=lambda job_id, app=None: job))
    r = client.get("/jobs/job-1")
    assert r.json() == {"job_id": "job-1", "total": 3, "done": 2, "failed": 1, "finished": False}


# ---------- /ask ----------

@pytest.fixture
def one_hit(monkeypatch):
    hit = {"score": 0.75, "stem": "show__ep1", "title": "Ep 1", "chunk": 0, "text": "Ron Johnson ..."}
    monkeypatch.setattr(rag, "search", lambda question, k, show: [hit])
    monkeypatch.setattr(rag, "sponsors_for", lambda stems, provider="gemini": {"show__ep1": []})


def test_ask_returns_checked_citations(client, one_hit, make_llm):
    llm, factory = make_llm("Ron Johnson built the Apple Store [S1].")
    use_llm(factory)
    r = client.post("/ask", json={"question": "Who built the Apple Store?"})
    assert r.status_code == 200
    assert r.json()["grounded"] is True
    assert r.json()["citations"][0]["stem"] == "show__ep1"


def test_ask_unprocessed_episode_has_null_sponsors(client, one_hit, monkeypatch, make_llm):
    monkeypatch.setattr(rag, "sponsors_for", lambda stems, provider="gemini": {"show__ep1": None})
    llm, factory = make_llm("Ron Johnson built the Apple Store [S1].")
    use_llm(factory)
    r = client.post("/ask", json={"question": "Who built the Apple Store?"})
    assert r.status_code == 200
    assert r.json()["citations"][0]["sponsors"] is None     # unknown, not "no sponsors"


def test_ask_llm_failure_is_502(client, one_hit):
    use_llm(failing_factory)
    assert client.post("/ask", json={"question": "Who built the Apple Store?"}).status_code == 502
