"""Against a REAL Postgres: proves the claims in DECISIONS.md #7, #8 and #14.

Runs only when TEST_DATABASE_URL is set (CI starts a throwaway Postgres).
It empties the tables, so it refuses any database whose name doesn't end in _test.
Locally:  TEST_DATABASE_URL=postgresql://postgres:devpass@localhost:5433/podcasts_test pytest
"""
import json
import os

import pytest
from fastapi.testclient import TestClient

import api
import db
import rag

URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")

TEXT_1 = "Title: Episode 1\nThis episode is sponsored by AG1. Try AG1 today."
TEXT_2 = "Title: Episode 2\nGo to drinkAG1.com/tim for a free gift."
AG1 = ("AG1", "This episode is sponsored by AG1")


def payload(*sponsors: tuple[str, str]) -> dict:
    """A saved extraction JSON with these raw (name, quote) sponsors."""
    return {"file": "x.txt", "sponsors": [], "diag": {}, "raw_sponsors": [
        {"name": n, "evidence_quote": q, "promo_code": None, "url": None, "ad_type": "unknown"}
        for n, q in sponsors
    ]}


@pytest.fixture
def conn(monkeypatch):
    assert URL.rsplit("/", 1)[-1].endswith("_test"), "refusing to empty a non-test database"
    monkeypatch.setenv("DATABASE_URL", URL)
    db.init()
    with db.connect() as c:
        c.execute("TRUNCATE extractions, mentions, brands, episodes, shows RESTART IDENTITY")
    with db.connect() as c:
        yield c


def load(stem: str, text: str, data: dict, provider: str = "ollama") -> int:
    with db.connect() as c, c.cursor() as cur:
        return db.load_one(cur, provider, stem, text, data)


def count(c, table: str) -> int:
    return c.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def test_loading_twice_gives_the_same_rows(conn):
    load("show__ep1", TEXT_1, payload(AG1))
    load("show__ep1", TEXT_1, payload(AG1))
    assert (count(conn, "episodes"), count(conn, "mentions"), count(conn, "extractions")) == (1, 1, 1)


def test_rerun_with_fewer_sponsors_removes_old_rows(conn):
    load("show__ep1", TEXT_1, payload(AG1))
    load("show__ep1", TEXT_1, payload())          # a re-run finds nothing
    assert count(conn, "mentions") == 0
    assert count(conn, "extractions") == 1        # still "processed": the answer is zero


def test_spellings_of_one_brand_share_one_row(conn):
    load("show__ep1", TEXT_1, payload(AG1))
    load("show__ep2", TEXT_2, payload(("DrinkAG1.com/Tim", "Go to drinkAG1.com/tim")))
    assert (count(conn, "brands"), count(conn, "mentions")) == (1, 2)
    assert conn.execute("SELECT name FROM brands").fetchone()[0] == "AG1"   # the clean display name wins


# ---------- missing ≠ zero (DECISIONS.md #14) ----------

def test_not_processed_is_none_and_no_sponsors_is_empty_list(conn):
    load("show__ep1", TEXT_1, payload(AG1))       # processed, 1 sponsor
    load("show__ep2", TEXT_2, payload())          # processed, 0 sponsors
    stems = ["show__ep1", "show__ep2", "show__ep3"]   # ep3: never processed
    assert rag.sponsors_for(stems, provider="ollama") == {
        "show__ep1": ["AG1"], "show__ep2": [], "show__ep3": None}
    # gemini processed none of them: unknown for all, not "no sponsors" for all
    assert rag.sponsors_for(stems, provider="gemini") == {
        "show__ep1": None, "show__ep2": None, "show__ep3": None}


def test_bulk_load_registers_episodes_without_output(conn, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                   # db.load reads outputs/ from the cwd
    data = tmp_path / "data"
    data.mkdir()
    (data / "show__ep1.txt").write_text(TEXT_1, encoding="utf-8")
    (data / "show__ep2.txt").write_text(TEXT_2, encoding="utf-8")   # no output yet
    out = tmp_path / "outputs" / "ollama"
    out.mkdir(parents=True)
    (out / "show__ep1.json").write_text(json.dumps(payload(AG1)), encoding="utf-8")

    db.load("ollama", str(data))
    assert (count(conn, "episodes"), count(conn, "extractions")) == (2, 1)


def test_show_endpoint_counts_processed_episodes(conn):
    load("show__ep1", TEXT_1, payload(AG1))       # ollama processed ep1 only
    with db.connect() as c, c.cursor() as cur:
        db.register_episode(cur, "show__ep2", TEXT_2)   # known episode, not processed

    client = TestClient(api.app)                  # real get_db -> the test database
    assert client.get("/shows/show/sponsors?provider=ollama").json() == {
        "episodes": 2, "processed": 1, "sponsors": [{"name": "AG1", "episodes": 1}]}
    assert client.get("/shows/show/sponsors?provider=gemini").json() == {
        "episodes": 2, "processed": 0, "sponsors": []}
