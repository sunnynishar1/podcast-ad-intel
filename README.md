# podcast-ad-intel

[![CI](https://github.com/sunnynishar1/podcast-ad-intel/actions/workflows/ci.yml/badge.svg)](https://github.com/sunnynishar1/podcast-ad-intel/actions/workflows/ci.yml)

Extracts **paid sponsors** (brand, promo code, URL, evidence quote) from podcast
episode text with an LLM, **fact-checks every answer against the source text**,
measures accuracy on a hand-labeled gold set, stores results in Postgres, runs
batch jobs through a retrying queue, and answers free-text questions over the
episodes with **checked citations** (RAG).

Built as a production-style pipeline, not a notebook: every stage is measured,
and every design choice is written down with its alternatives in
[DECISIONS.md](DECISIONS.md).

## Architecture

```mermaid
flowchart LR
    RSS[RSS show notes] --> X[extract.py<br/>LLM + JSON schema]
    X --> G[grounding.py<br/>quote must be in text]
    G --> E[eval.py<br/>P / R / F1 vs gold set]
    G --> PG[(Postgres<br/>shows · episodes · brands<br/>mentions · extractions)]
    API[FastAPI] -->|POST /jobs| Q[(Redis queue)] --> W[Celery worker<br/>retry + backoff] --> G
    API -->|GET /sponsors, /shows| PG
    TXT[episode text] --> V[vectorstore.py<br/>chunk + embed] --> QD[(Qdrant)]
    API -->|POST /ask| R[rag.py<br/>retrieve → answer → check citations] --> QD
    R --> PG
```

## Results

**Sponsor extraction** on 52 hand-labeled episodes from 26 shows (5 shows with
no sponsors); every model scored on all 52:

| Model | Runs on | Raw P / R / F1 | After grounding P / R / F1 | False alarms on no-sponsor episodes |
|---|---|---|---|---|
| gemini-3-flash-preview | Google free tier (20 requests/day) | 0.95 / 0.99 / 0.97 | 0.95 / 0.98 / **0.97** | 1 / 19 |
| gemini-3.5-flash-lite (provider `gemini`, the default) | Google free tier (500 requests/day) | 0.90 / 0.94 / 0.92 | 0.89 / 0.88 / 0.88 | 2 / 19 |
| qwen2.5:3b | laptop CPU, Ollama | 0.79 / 0.90 / 0.84 | 0.84 / 0.75 / 0.79 | 5 / 19 |

What the grounding check removed:

| Model | Invented sponsors removed | Real sponsors removed |
|---|---|---|
| gemini-3-flash-preview | 0 | 1 |
| gemini-3.5-flash-lite | 0 | 7 |
| qwen2.5:3b | 12 | 18 |

Grounding earns its keep on the small model, which invents sponsors. On the
strong models it only removes real sponsors whose quotes were copied sloppily.
It stays on because for a sponsor database a false "X sponsors Y" claim is worse
than a miss (DECISIONS #16).

Gemini 3 Flash is the most accurate, but it is used for the eval only: 20
requests a day, and its latency has a long tail: most episodes took seconds,
but 5 of its last 14 took ~3.5 minutes (one, streamed, spent ~63,000 hidden
"thinking" tokens before its first word). The API and the worker use
Flash-Lite (DECISIONS #15).

**Retrieval** (RAG) on 16 paraphrased questions + 3 with no answer in the data:
hit@1 **0.94**, hit@5 **1.00**, MRR **0.97**; all 3 unanswerable questions fall
below the "I don't know" cutoff. Optimistic: the corpus is small (165 chunks).

## What's in it

| Stage | File | Key idea |
|---|---|---|
| Extraction | `extract.py`, `schemas.py`, `llm.py` | Structured outputs + Pydantic; one OpenAI-compatible client for Gemini / Ollama / Groq |
| Fact-check | `grounding.py` | Fuzzy match (rapidfuzz) of the evidence quote against the text; drops invented sponsors |
| Evaluation | `eval.py`, `data/gold/` | Hand-labeled gold set with written labeling rules; P / R / F1 before and after grounding |
| Storage | `db.py`, `brands.py` | Normalized schema; brand entity resolution; idempotent UPSERT + delete-then-insert in one transaction; `extractions` table so "not processed yet" never reads as "no sponsors" |
| API | `api.py` | FastAPI, validation at the door (422), dependency injection for DB and LLM (testable with fakes) |
| Batch jobs | `tasks.py` | Celery + Redis; retry transient errors with exponential backoff + jitter, fail fast on permanent ones; `acks_late` + idempotent tasks |
| RAG | `vectorstore.py`, `rag.py`, `eval_rag.py` | Local embeddings (fastembed) + Qdrant; two "I don't know" guards; citation check; sponsors from SQL, not the LLM |

## Run it

Requirements: Docker. For the local model, [Ollama](https://ollama.com) on the host
with `ollama pull qwen2.5:3b`. For Gemini, a free API key.

```bash
cp .env.example .env              # add GEMINI_API_KEY (only needed for provider "gemini")
docker compose up -d --build      # api + worker + postgres + redis + qdrant

# load the saved extraction results and build the vector index (once)
docker compose exec api python db.py load --provider ollama
docker compose exec api python vectorstore.py index
```

Open **http://localhost:8000/docs** for interactive docs, or:

```bash
curl "localhost:8000/sponsors/top?limit=5"
curl  localhost:8000/shows/darknet-diaries/sponsors
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "Which episodes discuss AI safety, and who sponsored them?"}'
curl -X POST localhost:8000/jobs -H "Content-Type: application/json" \
     -d '{"provider": "ollama", "max_episodes": 2}'        # then GET /jobs/{job_id}
```

Without Docker: `pip install -r requirements.txt`, run Postgres / Redis / Qdrant,
then `python extract.py --provider ollama --data data/gold`, `python eval.py --provider ollama`.

## Endpoints

| Method | Path | Returns |
|---|---|---|
| GET | `/sponsors/top?provider=&limit=` | Brands sponsoring the most episodes |
| GET | `/shows/{slug}/sponsors` | `{episodes, processed, sponsors}`: one show's sponsors and how many of its episodes the model has processed (404 if the show is unknown; `processed: 0` = not processed yet, not "no sponsors") |
| POST | `/extract` | Grounded sponsors for posted text (defaults to local Ollama: private text never leaves the machine) |
| POST | `/jobs` → GET `/jobs/{id}` | Queue a batch extraction (202), then poll progress |
| POST | `/ask` | Answer with `[S#]` citations, citation check, and sponsors of cited episodes (`null` = episode not processed yet) |

## Known limitations

- **Show notes only:** RAG can only find what the text says. A sponsor that
  appears only as a link (`hoxhunt.com/securitynow`) can't be found by topic.
  Full transcripts or hybrid keyword search would fix this.
- A **failed** extraction counts as "not processed", same as one never tried;
  the error itself is in the CLI output or the Celery result, not in the DB.
- Brand matching treats a name contained in another (`Shop` / `Shopify`) as one brand.
- One DB connection per request; production would use a pool (`psycopg_pool`).
- 52 episodes is a small eval set: a few sponsors either way move a score by
  about 0.01–0.02.

## How it was built

With an AI coding assistant (Claude Code) as a pair programmer. The gold set,
the eval, the tests and [DECISIONS.md](DECISIONS.md) are there so every number
and design choice in this README can be checked.

## Data

Only public RSS show notes (`fetch_shownotes.py`). No private or employer data.
