"""The Celery task, called directly (no worker, no Redis) with the LLM and DB faked.
Transient errors must retry, permanent ones must fail fast (DECISIONS.md #10)."""
import json
from contextlib import nullcontext

import pytest
from celery.exceptions import Retry

import tasks
from schemas import Sponsor, SponsorList

STEM = "show__ep1"
TEXT = "Title: Ep 1\nThis episode is sponsored by BetterHelp. Visit betterhelp.com/x"


@pytest.fixture
def episode(tmp_path, monkeypatch):
    """One episode file in a temp folder; outputs/ is written there too."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / f"{STEM}.txt").write_text(TEXT, encoding="utf-8")
    monkeypatch.setattr(tasks, "DATA_DIR", data_dir)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def fake_extract(result=None, error=None):
    """Replaces extract(): returns a fixed result, or None + an error like the real one."""
    def _extract(client, model, text):
        diag = {"latency_s": 0.1, "finish_reason": None, "prompt_tokens": None, "output_tokens": None}
        if result is None:
            return None, {**diag, "error": error}
        return result, {**diag, "finish_reason": "stop"}
    return _extract


@pytest.mark.parametrize("error", [
    "RateLimitError: Error code: 429",
    "APITimeoutError: Request timed out.",
    "APIConnectionError: Connection error.",
    "InternalServerError: Error code: 503",
])
def test_transient_errors_are_retried(episode, monkeypatch, error):
    monkeypatch.setattr(tasks, "extract", fake_extract(error=error))
    with pytest.raises(Retry):
        tasks.extract_episode(STEM, "ollama")


@pytest.mark.parametrize("error", [
    "validation failed: [{'type': 'missing'}]",
    "truncated (finish_reason=length)",
])
def test_permanent_errors_fail_fast(episode, monkeypatch, error):
    monkeypatch.setattr(tasks, "extract", fake_extract(error=error))
    with pytest.raises(tasks.ExtractionFailed):
        tasks.extract_episode(STEM, "ollama")


def test_success_saves_json_and_loads_db(episode, monkeypatch):
    result = SponsorList(sponsors=[
        Sponsor(name="BetterHelp", evidence_quote="sponsored by BetterHelp", ad_type="unknown"),
        Sponsor(name="Efani", evidence_quote="Efani protects your SIM", ad_type="unknown"),
    ])
    monkeypatch.setattr(tasks, "extract", fake_extract(result=result))

    class FakeConn:                          # `with connect() as conn, conn.cursor() as cur:`
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def cursor(self):
            return nullcontext("cursor")

    loaded = []
    monkeypatch.setattr(tasks, "connect", FakeConn)
    monkeypatch.setattr(tasks, "load_one",
                        lambda cur, provider, stem, text, data: loaded.append(stem) or 1)

    assert tasks.extract_episode(STEM, "ollama") == {"stem": STEM, "mentions": 1, "dropped": 1}
    assert loaded == [STEM]

    saved = json.loads((episode / "outputs" / "ollama" / f"{STEM}.json").read_text(encoding="utf-8"))
    assert [s["name"] for s in saved["sponsors"]] == ["BetterHelp"]                 # grounded
    assert [s["name"] for s in saved["raw_sponsors"]] == ["BetterHelp", "Efani"]   # kept for re-grounding
