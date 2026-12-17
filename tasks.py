"""Step 7: background jobs. One Celery task = one episode: extract -> ground -> save.

Run the worker (Redis + Postgres containers must be up):
    celery -A tasks worker --loglevel=info --pool=solo
(--pool=solo: Celery's default process pool does not work on Windows.)

Jobs are created by the API (POST /jobs) and checked with GET /jobs/{id}.
"""
import json
import os
import random
from pathlib import Path

from celery import Celery
from dotenv import load_dotenv

from db import connect, load_one
from extract import extract
from grounding import ground
from llm import get_client

load_dotenv()

DATA_DIR = Path("data/gold")
REDIS_URL = os.environ["REDIS_URL"]

# Redis plays two roles: the queue of waiting tasks (broker) and the place
# where finished tasks leave their status/result (backend).
celery_app = Celery("podcast_ad_intel", broker=REDIS_URL, backend=REDIS_URL)
celery_app.conf.update(
    task_acks_late=True,           # remove a task from the queue only AFTER it finishes:
                                   # if the worker dies mid-task, the task is redelivered
                                   # (so the task must be idempotent: see load_one)
    worker_prefetch_multiplier=1,  # take one task at a time, don't hoard the queue
    broker_connection_retry_on_startup=True,
)

# Provider problems that may go away if we wait. Anything else (bad output,
# truncated JSON) would fail the same way again, so retrying is pointless.
RETRYABLE = ("RateLimitError", "APITimeoutError", "APIConnectionError", "InternalServerError")


class ExtractionFailed(Exception):
    """Permanent failure: retrying won't help."""


@celery_app.task(bind=True, max_retries=5, rate_limit="8/m")
def extract_episode(self, stem: str, provider: str) -> dict:
    text = (DATA_DIR / f"{stem}.txt").read_text(encoding="utf-8")

    client, model = get_client(provider)
    # One retry layer only: Celery's (slow, with backoff). The SDK's own quick
    # retries are switched off so the two don't stack up.
    client = client.with_options(max_retries=0)
    result, diag = extract(client, model, text)

    if result is None:
        if diag["error"].startswith(RETRYABLE):
            # Exponential backoff + jitter: 10s, 20s, 40s, 80s, 160s (+0-3s random,
            # so many waiting tasks don't all retry at the same second).
            wait = 10 * 2 ** self.request.retries + random.uniform(0, 3)
            raise self.retry(countdown=wait)  # after max_retries: the task FAILS
        raise ExtractionFailed(f"{stem}: {diag['error']}")

    # Same JSON format as extract.py writes, so eval.py and db.py load still work.
    raw_sponsors = result.model_dump()["sponsors"]
    kept, dropped = ground(result, text)
    diag["dropped"] = dropped
    data = {"file": f"{stem}.txt", **kept.model_dump(),
            "raw_sponsors": raw_sponsors, "diag": diag}
    out_path = Path("outputs") / provider / f"{stem}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    # Save to Postgres in one transaction. Idempotent: if this task runs twice,
    # load_one deletes this episode's old rows first, then upserts.
    with connect() as conn, conn.cursor() as cur:
        n = load_one(cur, provider, stem, text, data)

    return {"stem": stem, "mentions": n, "dropped": len(dropped)}
