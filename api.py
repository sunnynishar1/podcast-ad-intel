"""Step 6: HTTP API over the sponsor database.

Run (Postgres container must be up):
    uvicorn api:app --reload
Then open http://127.0.0.1:8000/docs  (interactive docs, generated for free)

Every endpoint is a plain `def`, not `async def`: psycopg and the OpenAI client
here are BLOCKING. FastAPI runs plain `def` endpoints in a thread pool, so one
slow query or LLM call blocks one thread, not the whole server.
"""
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import psycopg
from celery import group
from celery.result import GroupResult
from fastapi import Depends, FastAPI, HTTPException, Query
from openai import APIError
from psycopg.rows import dict_row
from pydantic import BaseModel, Field

import rag
from db import connect
from extract import extract
from grounding import ground
from llm import get_client
from schemas import Sponsor
from tasks import DATA_DIR, celery_app, extract_episode

app = FastAPI(title="podcast-ad-intel")

Provider = Literal["gemini", "ollama"]  # anything else -> 422 before our code runs


# ---------- Response / request models: the API's contract ----------

class SponsorCount(BaseModel):
    name: str
    episodes: int


class ShowSponsors(BaseModel):
    episodes: int                  # this show's episodes in the DB
    processed: int                 # of those, how many this model has processed
    sponsors: list[SponsorCount]   # found in the processed episodes


class ExtractRequest(BaseModel):
    text: str = Field(min_length=20, max_length=50_000)  # reject empty / huge input
    # Default is local Ollama: users may send private text, and free-tier
    # Gemini may train on prompts. Gemini only when the caller asks for it.
    provider: Provider = "ollama"


class JobRequest(BaseModel):
    provider: Provider = "ollama"
    skip_existing: bool = True                        # only episodes with no saved output
    max_episodes: int | None = Field(None, ge=1)      # small test runs


class JobCreated(BaseModel):
    job_id: str | None   # None when there was nothing to do
    total: int


class JobStatus(BaseModel):
    job_id: str
    total: int
    done: int            # finished, success or failure
    failed: int
    finished: bool


class Dropped(BaseModel):
    name: str
    quote: str
    reason: str


class ExtractResponse(BaseModel):
    sponsors: list[Sponsor]   # passed the grounding check
    dropped: list[Dropped]    # failed it, with the reason (transparency)
    latency_s: float


# ---------- Dependency: one DB connection per request ----------

def get_db() -> Iterator[psycopg.Connection]:
    conn = connect()
    conn.row_factory = dict_row  # rows come back as dicts: {"name": ..., "episodes": ...}
    try:
        yield conn               # the endpoint runs here
    finally:
        conn.close()             # always runs: after the response, or after an error


# ---------- Dependency: the LLM client factory ----------
# Returned (not called) so the endpoint picks the provider from the request.
# Being a dependency means tests can swap in a fake LLM via dependency_overrides.

def get_llm_factory():
    return get_client


# ---------- Endpoints ----------

@app.get("/sponsors/top", response_model=list[SponsorCount])
def top_sponsors(
    provider: Provider = "gemini",
    limit: int = Query(10, ge=1, le=100),  # ?limit=abc or ?limit=5000 -> 422
    conn: psycopg.Connection = Depends(get_db),
):
    """Brands that sponsor the most episodes."""
    return conn.execute(
        """SELECT b.name, count(*) AS episodes
           FROM mentions m
           JOIN brands b ON b.id = m.brand_id
           WHERE m.provider = %s
           GROUP BY b.id, b.name
           ORDER BY episodes DESC, b.name
           LIMIT %s""",
        (provider, limit),
    ).fetchall()


@app.get("/shows/{slug}/sponsors", response_model=ShowSponsors)
def show_sponsors(
    slug: str,
    provider: Provider = "gemini",
    conn: psycopg.Connection = Depends(get_db),
):
    """Sponsors of one show. Unknown show -> 404. `processed` says how much of
    the show this model has covered: sponsors [] with processed == episodes means
    "no sponsors"; processed == 0 means "not processed yet" (unknown, not zero)."""
    show = conn.execute("SELECT id FROM shows WHERE slug = %s", (slug,)).fetchone()
    if show is None:
        raise HTTPException(status_code=404, detail=f"unknown show: {slug}")
    # count(*) counts every episode row. count(x.episode_id) skips NULLs, and the
    # LEFT JOIN leaves NULL exactly where this model has no extractions row.
    coverage = conn.execute(
        """SELECT count(*) AS episodes, count(x.episode_id) AS processed
           FROM episodes e
           LEFT JOIN extractions x ON x.episode_id = e.id AND x.provider = %s
           WHERE e.show_id = %s""",
        (provider, show["id"]),
    ).fetchone()
    sponsors = conn.execute(
        """SELECT b.name, count(*) AS episodes
           FROM mentions m
           JOIN episodes e ON e.id = m.episode_id
           JOIN brands b   ON b.id = m.brand_id
           WHERE e.show_id = %s AND m.provider = %s
           GROUP BY b.id, b.name
           ORDER BY episodes DESC, b.name""",
        (show["id"], provider),
    ).fetchall()
    return ShowSponsors(episodes=coverage["episodes"], processed=coverage["processed"],
                        sponsors=sponsors)


@app.post("/extract", response_model=ExtractResponse)
def extract_text(req: ExtractRequest, make_client=Depends(get_llm_factory)):
    """Extract + ground sponsors from posted text. Not saved to the DB (that's
    the batch job's work). Slow: one LLM call, seconds to a minute."""
    client, model = make_client(req.provider)
    result, diag = extract(client, model, req.text)
    if result is None:
        # The LLM provider failed (timeout, 429, Ollama not running...).
        # 502 Bad Gateway = "a server behind me failed", not the caller's fault.
        raise HTTPException(status_code=502, detail=f"LLM call failed: {diag['error']}")
    kept, dropped = ground(result, req.text)
    return ExtractResponse(sponsors=kept.sponsors, dropped=dropped,
                           latency_s=diag["latency_s"])


# ---------- Batch jobs (Celery) ----------

@app.post("/jobs", response_model=JobCreated, status_code=202)
def create_job(req: JobRequest):
    """Queue one task per episode and return at once. 202 Accepted = "taken,
    not done yet". The worker (tasks.py) does the slow LLM work."""
    stems = [f.stem for f in sorted(DATA_DIR.glob("*.txt"))
             if not (req.skip_existing
                     and (Path("outputs") / req.provider / f"{f.stem}.json").exists())]
    stems = stems[:req.max_episodes]  # [:None] keeps everything
    if not stems:
        return JobCreated(job_id=None, total=0)

    # group = many tasks tracked under ONE id. save() stores the group in
    # Redis so GET /jobs/{id} can find it later (even after an API restart).
    job = group(extract_episode.s(stem, req.provider) for stem in stems).apply_async()
    job.save()
    return JobCreated(job_id=job.id, total=len(stems))


@app.get("/jobs/{job_id}", response_model=JobStatus)
def job_status(job_id: str):
    job = GroupResult.restore(job_id, app=celery_app)
    if job is None:
        raise HTTPException(status_code=404, detail=f"unknown job: {job_id}")
    results = job.results
    return JobStatus(
        job_id=job_id,
        total=len(results),
        done=sum(r.ready() for r in results),    # True counts as 1
        failed=sum(r.failed() for r in results),
        finished=job.ready(),
    )


# ---------- RAG: questions answered from the episode text, with citations ----------

class AskRequest(BaseModel):
    question: str = Field(min_length=5, max_length=500)
    provider: Provider = "ollama"          # same privacy-safe default as /extract
    k: int = Field(5, ge=1, le=10)         # how many chunks to retrieve
    show: str | None = None                # optional: search one show only


class Citation(BaseModel):
    id: str
    stem: str
    title: str
    chunk: int
    score: float
    sponsors: list[str] | None             # from Postgres (exact), not from the LLM;
                                           # None = episode not processed yet (unknown, not [])


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    invalid_citations: list[int]           # [S#] numbers the model made up
    grounded: bool
    best_score: float | None


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, make_client=Depends(get_llm_factory)):
    """Retrieve the closest chunks, answer only from them, check citations."""
    try:
        return rag.answer(req.question, req.provider, req.k, req.show,
                          client_factory=make_client)
    except APIError as e:
        raise HTTPException(status_code=502, detail=f"LLM call failed: {type(e).__name__}: {e}")
