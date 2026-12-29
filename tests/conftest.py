"""Shared test setup.

Everything external is faked: no Postgres, Redis, Qdrant or LLM is needed.
The one exception is test_db_integration.py, which runs only when
TEST_DATABASE_URL points at a throwaway database (CI starts one).
"""
import json
import os
from types import SimpleNamespace as NS

import pytest

# tasks.py reads REDIS_URL when it is imported. Creating the Celery app does
# not connect to Redis, so any URL works for tests.
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")


class FakeLLM:
    """Stands in for the OpenAI-compatible client: returns one fixed reply and
    counts how many times it was called."""

    def __init__(self, reply: str):
        self.reply = reply
        self.calls = 0
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        return NS(
            choices=[NS(finish_reason="stop", message=NS(content=self.reply))],
            usage=NS(prompt_tokens=50, completion_tokens=20),
        )


@pytest.fixture
def make_llm():
    """make_llm(reply) -> (llm, factory). The factory has get_client's shape:
    factory(provider) -> (client, model), so it can replace get_client."""
    def _make(reply: str):
        llm = FakeLLM(reply)
        return llm, (lambda provider, model=None: (llm, "fake-model"))
    return _make


@pytest.fixture
def sponsor_json():
    """sponsor_json(("BetterHelp", "quote"), ...) -> a reply in SponsorList JSON."""
    def _json(*sponsors: tuple[str, str]) -> str:
        return json.dumps({"sponsors": [
            {"evidence_quote": quote, "name": name, "promo_code": None,
             "url": None, "ad_type": "unknown"}
            for name, quote in sponsors
        ]})
    return _json
