"""Shared LLM client setup.

Every provider here speaks the OpenAI-compatible chat API, so one client class
works for all of them; only base_url, key and model change. Pick one with
--provider on the command line. Keys live in .env (never committed).
"""
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

PROVIDERS = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY",
        # gemini-flash-latest returned 503 (overloaded) on 2026-11-30; 2.5-flash is 404 (retired).
        # gemini-3-flash-preview: 20 requests/day free, and on 2026-12-30 it timed out
        # even on short episodes -> default is 3.5 Flash-Lite (500/day). DECISIONS #15.
        # Free-tier model availability changes often -- override with --model.
        "model": "gemini-3.5-flash-lite",
    },
    # Same API, older/stronger model, kept as its OWN provider name so its outputs
    # (outputs/gemini3flash/) never mix with Flash-Lite's in the eval. Eval only:
    # the API and DB keep "gemini" (Flash-Lite) and "ollama".
    "gemini3flash": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY",
        "model": "gemini-3-flash-preview",
        # 2026-12-30: two short episodes timed out at 120 s in every attempt. Streaming
        # one showed why: ~63,000 hidden thinking tokens (normal: ~800) and the first
        # output token at 183 s, then a correct answer. Waiting longer changes nothing
        # about the model's answers; capping its thinking would (and would mix setups).
        "timeout": 300,
    },
    "ollama": {
        # Inside Docker, "localhost" is the container itself; compose sets this
        # to http://host.docker.internal:11434/v1 (Ollama running on the laptop).
        "base_url": os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        "key_env": None,  # local server, no key needed
        "model": "qwen2.5:3b",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "model": "openai/gpt-oss-20b",
    },
}

# Paid-tier price in USD per 1M tokens: (input, output).
# We run on free tiers, but logging "what this WOULD cost" is how you reason
# about production cost. Fill from the provider's pricing page; None = unknown.
PRICES_PER_1M_USD = {
    "gemini": None,  # e.g. (0.30, 2.50) -- look up current Flash pricing
    "ollama": (0.0, 0.0),  # local: you pay in electricity and time, not tokens
    "groq": None,
}
USD_TO_INR = None  # fill with today's rate, e.g. 88.0


def get_client(provider: str, model: str | None = None) -> tuple[OpenAI, str]:
    """Return (client, model) for a provider name. `model` overrides the default.

    SDK defaults are a 600s timeout with retries -- a 503 from an overloaded
    model then looks like a silent hang. Use a bounded timeout instead. Local
    Ollama on CPU can be slow on long inputs, so it gets more time.

    max_retries=0: every SDK retry is a real request, and the Gemini free tier
    allows only 20 requests/day. On 2026-12-29 hidden retries (3 tries per
    timeout/503) burned the whole day's quota on ~8 episodes. Retrying is the
    caller's job, done ONCE: `--skip-existing` re-runs for the CLI, Celery
    backoff for the worker, the HTTP client for the API (DECISIONS.md #10, #13).
    """
    cfg = PROVIDERS[provider]
    key = os.environ[cfg["key_env"]] if cfg["key_env"] else "ollama"
    # Gemini answers took up to 65 s on 2026-12-29; a 60 s cut-off turned slow
    # successes into wasted requests.
    timeout = cfg.get("timeout", 300 if provider == "ollama" else 120)
    client = OpenAI(base_url=cfg["base_url"], api_key=key, timeout=timeout, max_retries=0)
    return client, model or cfg["model"]


def cost_inr(provider: str, prompt_tokens: int, completion_tokens: int) -> float | None:
    """Hypothetical paid-tier cost of one call in rupees, or None if prices unknown."""
    price = PRICES_PER_1M_USD.get(provider)
    if price is None or USD_TO_INR is None:
        return None
    usd = (prompt_tokens * price[0] + completion_tokens * price[1]) / 1_000_000
    return usd * USD_TO_INR
