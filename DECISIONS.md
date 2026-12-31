# Design decisions

Format: decision → alternatives considered → why. Newest at the bottom.

## 1. Structured outputs + Pydantic for extraction
- **Decision:** send `SponsorList.model_json_schema()` as `response_format`, then
  validate with `model_validate_json`.
- **Alternatives:** free-text answer + regex; "reply in JSON" in the prompt + `json.loads`.
- **Why:** the API constrains decoding to the schema; Pydantic still validates
  types/enums. An empty list is a legal answer, so the model is never forced
  to invent a sponsor. `evidence_quote` is the first field so the model copies
  the evidence before writing the name.

## 2. Grounding check after extraction
- **Decision:** drop any sponsor whose quote is not in the source text, or whose
  quote doesn't mention the sponsor name.
- **Alternatives:** trust the model; ask a second LLM to verify (costs another call).
- **Why:** Pydantic checks shape, not truth. On Day 1 a 3B local model invented
  "Efani". A string check is free, fast and deterministic.
- **Fuzzy, not exact:** rapidfuzz `partial_ratio` ≥ 90, because models drop a
  comma or a word while copying. rapidfuzz over `difflib`: C++ speed, and it
  has partial (substring) matching built in.

## 3. Hand-labeled gold set (52 episodes, 26 shows)
- **Decision:** I labeled the correct sponsors myself, with written rules
  (`data/gold/LABELING.md`), and froze the episode text in git.
- **Alternatives:** use a strong model's answers as truth; no eval.
- **Why:** AI-labeled truth would grade AI against AI. 5 shows have no sponsors
  in their notes, to test that the model returns an empty list. Text is frozen
  because RSS feeds drop old episodes, so reruns must use the same input.
- **Edge cases written into the rules:** owner/network promos (SiriusXM,
  HubSpot) are not sponsors; ads disguised as "host's picks" with listener
  links (`/mfm`) are; the show's own products always lose.

## 4. Grounding v2, decided by the eval (not by guessing)
- **Finding:** first eval on Gemini: raw P/R = 1.00/1.00, after grounding
  recall 0.60. Grounding dropped 17 real sponsors and 0 fakes.
- **Causes:** (a) `fetch_shownotes.py` inserts `[https://...]` link markers that
  the model leaves out of its quotes; (b) the "quote ≥ 3 words" rule rejected
  URL-only sponsor lists.
- **Fix:** strip link markers from both sides; replace the word-count rule with
  "the quote must mention the sponsor name". Recall after grounding: 0.98.
- **v3, same day (Ollama eval):** stripping markers emptied Ollama's quotes,
  which were often ONLY a marker (`[https://drata.com/darknet]`), so v2 dropped
  74 real sponsors. Now both forms are tried: markers dropped (Gemini style)
  and URLs kept (Ollama style). Gemini unchanged at 0.98 recall.
- **Lesson:** a filter can fail in both directions. Measure what it drops, on
  more than one model: a fix for one model's output style broke the other's.

## 5. Eval re-runs grounding; failed calls are excluded, not scored as empty
- **Decision:** `eval.py` rebuilds the raw answer (kept + dropped) from the
  saved JSON and re-applies the current `grounding.py`.
- **Why:** grounding can be tuned and re-measured without new LLM calls
  (free-tier quota). A missing output (429/timeout) is reported separately;
  scoring it as "found nothing" would make an outage look like bad recall.
- **Known limitation:** name matching treats "Shop" and "Shopify" as one brand
  (substring rule).

## 6. Results so far (2026-12-16) — final results in #16
| Model | Episodes | Raw P / R / F1 | After grounding P / R / F1 | False alarms on no-sponsor eps |
|---|---|---|---|---|
| gemini-3-flash-preview | 29/52 (free-tier 429s/timeouts) | 1.00 / 1.00 / 1.00 | 1.00 / 0.98 / 0.99 | 0 |
| qwen2.5:3b (Ollama, local) | 52/52 | 0.79 / 0.90 / 0.84 | 0.84 / 0.75 / 0.79 | 5 / 19 |

- Grounding is nearly free for the strong model and trades recall for
  precision on the weak one. Remaining Ollama drops are mostly the model's
  fault: empty quotes, or names that don't match their own quote
  ("Helix Sleep premium mattresses", "Sondra" for Sondera).
- For a sponsor database sold to brands, a false "X sponsors Y" claim is worse
  than a miss → precision matters more → keep grounding on.
- Ollama numbers rose ~0.01 after brand cleanup (entry 7): some "misses"
  were the same brand spelled differently (DrinkAG1.com vs AG1).

## 7. Brand cleanup (entity resolution) in one shared function
- **Problem:** one company, many spellings: `AG1` / `DrinkAG1.com/Tim`,
  `Our Place` / `FromOurPlace.com`, `Function` / `Function Health`, names with
  a `[https://...]` marker stuck on. Each became its own brand row.
- **Decision:** `brands.canonical_key(name)` → a match key: strip markers,
  lowercase, keep letters/digits; if the name is a URL, take the domain and
  strip a call-to-action prefix (drink/get/try/join/from/hello) only if ≥3
  chars remain; a small alias table for the rest.
- **Alternatives:** fuzzy-match every new name against all brands (slow, and
  "Shop"/"Shopify" style false merges); ask an LLM (cost, not deterministic).
- **Why one function for eval AND the database:** one source of truth. If eval
  and the DB used different rules, the eval score would not describe the data
  actually stored, and a fix would have to be made twice.
- **Result:** 81 → 74 brands. Prefix stripping only for URLs, so "Gusto" never
  becomes "usto".
- **Known limitation:** some display names stay as URLs (`Shopify.com/Tim`)
  when no clean spelling was ever seen; the key is still correct.

## 8. Postgres schema and idempotent loads
- **Decision:** 4 tables: `shows`, `episodes`, `brands`, `mentions`
  (a 5th, `extractions`, came later: #14).
  `mentions` holds one row per (episode, brand, provider), with
  `UNIQUE(episode_id, brand_id, provider)` and foreign keys to the others.
- **Alternatives:** one wide table with the brand name as text (duplicates
  spellings, "top sponsors" needs string cleanup in every query); a JSON column.
- **Why:**
  - Separate `brands` table: the brand is stored once, by key; every mention
    points to it, so `GROUP BY brand_id` is exact. `raw_name` keeps what the
    model actually wrote, for debugging.
  - `provider` column: Gemini and Ollama results live side by side and can be
    compared in SQL.
  - **Idempotent load:** `INSERT ... ON CONFLICT DO UPDATE ... RETURNING id`
    (DO NOTHING returns no row, so the id would be lost). Re-running a load
    gives the same tables: checked, 101 mentions both times.
  - **Delete-then-insert per episode + provider, in one transaction:** if a
    re-run finds fewer sponsors, the old rows are removed too; if the load
    fails halfway, nothing is half-written.
  - `%s` placeholders, never f-strings in SQL: prevents SQL injection.
- **Seen in practice:** SERIAL ids have gaps (show id 47 with 26 shows):
  every `ON CONFLICT` insert uses up a sequence number even when it only
  updates. Normal; never rely on ids being gap-free.

## 9. FastAPI layer (`api.py`)
- **Decision:** 3 endpoints: `GET /sponsors/top`, `GET /shows/{slug}/sponsors`,
  `POST /extract`. Plain `def` endpoints, Pydantic request/response models,
  DB connection and LLM client injected with `Depends`.
- **Alternatives:** Flask (no built-in validation or docs); `async def`
  endpoints (wrong here: psycopg and the OpenAI client are blocking).
- **Why:**
  - `def`, not `async def`: a blocking call inside `async def` freezes the
    event loop for every request; FastAPI runs `def` in a thread pool.
  - Validation at the door: `limit` 1–100, provider must be gemini/ollama,
    text 20–50,000 chars → bad input is a free 422 before any DB query or
    paid LLM call. The 50k cap protects the context window, quota and time.
  - Response models are a contract: only declared fields leave the server.
  - Status codes say whose fault it is: 404 unknown show vs 200 for a real
    show (with `processed` counts since #14: missing ≠ zero); 502 when the LLM
    behind us fails (not 500, which means our own bug).
  - `/extract` defaults to local Ollama: callers may send private text and
    free-tier Gemini may train on prompts. Safe by default, accuracy opt-in.
  - Everything external comes in through `Depends`, so tests swap it with
    `app.dependency_overrides` (no Postgres, no LLM). First version called
    `get_client()` directly, which an override can't reach → now a dependency.
- **Production next step:** a connection pool (`psycopg_pool`) instead of one
  new connection per request.

## 10. Batch jobs: Celery worker + Redis queue (`tasks.py`)
- **Decision:** `POST /jobs` queues one Celery task per episode (grouped
  under one job id) and returns 202 at once; a worker does extract → ground →
  save JSON → `load_one` into Postgres. `GET /jobs/{id}` reports done/failed.
- **Alternatives:** do the batch inside the request (times out, work lost if
  the client disconnects); FastAPI `BackgroundTasks` (same process, no retry,
  lost on restart); a cron script (no API, no status).
- **Why:**
  - LLM calls are slow (4–60 s) and flaky: on 2026-12-17 free-tier Gemini
    gave 429s and timeouts all morning. The API must never wait on them.
  - **Transient vs permanent errors:** 429 / timeout / 503 / connection
    refused → retry with exponential backoff + jitter (10, 20, 40, 80, 160 s,
    max 5). Schema failure or truncated output → fail at once (same input at
    temperature 0 gives the same bad output; retrying only burns quota).
  - **One retry layer:** the SDK's own retries are off in the worker
    (`max_retries=0`), else 3 × 6 = 18 calls per episode, unpredictable time.
  - **`acks_late=True` = at-least-once:** a task leaves the queue only after it
    finishes, so a worker crash re-runs it instead of losing it. Safe because
    `load_one` is idempotent (delete-then-insert + UPSERT, one transaction).
  - One task per episode: a failure costs one episode, not the batch.
  - `rate_limit="8/m"` replaces the manual `--delay` for free-tier RPM.
  - Redis is both broker (to-do queue) and result backend (done list).
  - The API takes no file paths from callers (only provider + numbers), so
    no path traversal into `.env`.
- **Tested:** Ollama off → retries at 12 s, 20 s, 41 s → Ollama started →
  task succeeded on its own; mention count unchanged (99 → 99) on re-run.
- **Windows:** worker needs `--pool=solo` (no fork). Docker/Linux on Day 6.

## 11. RAG over episode text: `/ask` with checked citations
- **Decision:** `vectorstore.py` chunks each episode (150 words, 30 overlap),
  embeds locally with fastembed `BAAI/bge-small-en-v1.5` (384 dims), stores in
  Qdrant (cosine, payload: show/stem/title/chunk/text). `rag.py`: top-k chunks →
  LLM answers only from them, citing `[S#]` → citation check → sponsors of the
  cited episodes looked up in Postgres. Exposed as `POST /ask`.
- **Alternatives:** keyword search / SQL `LIKE` (misses "alignment" for "AI
  safety"); pgvector (fine too; Qdrant chosen to learn a dedicated vector DB
  with payload filters); hosted embeddings API (cost, quota, privacy).
- **Why:**
  - Chunks, not whole episodes: one vector per episode is an average of all
    its topics, so a single topic gets diluted. Overlap keeps a sentence cut at
    a border whole in one chunk ("He" keeps its "Sunny").
  - Deterministic point ids (`uuid5(stem#chunk)`): re-indexing overwrites,
    never duplicates (checked: 165 points after 2 runs). Same idea as UPSERT.
  - **Two "I don't know" guards:** (1) best score < 0.60 → answer without
    calling the LLM (cost, speed, no forced answer from irrelevant chunks);
    measured unrelated 0.52–0.61 vs related 0.66–0.75. (2) the prompt rule.
    "Football world cup" scored 0.607, passed guard 1, guard 2 caught it.
  - **Citation check:** short ids `[S1]..[Sk]` are easy for a small model to
    copy and to verify; a number we never sent = invented. First version was
    too strict: Ollama wrote `[Source S1, S2, S3]` → correct answer flagged
    ungrounded. Now any `S#` inside brackets counts (numbers still checked).
    Same lesson as grounding v1: a checker fails in both directions.
  - **Hybrid:** meaning from RAG, facts from SQL. The retrieved chunk often
    doesn't contain the sponsor list, and DB sponsors are grounded + evaluated.
- **Retrieval eval (`eval_rag.py`, retrieval only, no LLM):** 16 answerable
  questions + 3 unanswerable, paraphrased (not title words), stems verified.
  hit@1 0.94, hit@5 1.00, MRR 0.97; NONE 3/3 below the cutoff.
  Caveats: tiny corpus (52 episodes, 165 chunks) and questions drafted by the
  same person who built the system → optimistic; real test = more data.
- **Known limitations:** (a) show notes only say what's written: Hoxhunt
  appears only as a link, so "phishing training" can't find it → full
  transcripts or hybrid keyword search; (b) **missing ≠ zero in the DB**:
  `mentions` can't tell "extracted, 0 sponsors" from "never extracted" →
  fixed by the `extractions` table (#14).

## 12. Docker compose for the whole system
- **Decision:** one `Dockerfile` (python:3.11-slim) used by both `api` and
  `worker` (same code, different command) + postgres, redis, qdrant in
  `docker-compose.yml`. Start everything with `docker compose up -d --build`.
- **Alternatives:** separate images per service (duplicate dependencies);
  running each piece by hand (5 terminals, works only on my laptop).
- **Why:**
  - Only the API port (8000) is published. Databases are reachable only inside
    the compose network: smaller attack surface, and no clash with other local
    containers on 5432/6379.
  - Services find each other by name (`postgres`, `redis`, `qdrant`), set in
    `environment:`, which overrides the `localhost` values in `.env`. Secrets
    still come from `.env` via `env_file`, never baked into the image
    (`.dockerignore` excludes `.env`).
  - Healthchecks + `depends_on: service_healthy`: "container started" is not
    "database ready"; the API waits until Postgres accepts queries.
  - `db.py init` runs on every API start: safe because it's idempotent.
  - Dependencies copied before code: editing a `.py` file reuses the cached
    pip layer, rebuilds take seconds.
  - Runs as a non-root user inside the container.
  - Ollama stays on the host (`host.docker.internal`): the model needs the
    laptop's RAM/GPU; `OLLAMA_BASE_URL` makes it configurable.
  - On Linux the worker uses Celery's normal process pool (`--pool=solo` was
    only a Windows workaround).
- **Tested 2026-12-22:** all 5 services up; data loaded inside containers
  (gemini 29 episodes / 52 mentions, ollama 52 / 101, 165 chunks); from the
  laptop: `/sponsors/top`, `/shows/.../sponsors`, `/ask` "I don't know", and
  `/ask` answered by Ollama running on the host.

## 13. No hidden SDK retries; Gemini timeout 120 s
- **Decision:** every LLM client is built with `max_retries=0` (`llm.py`),
  Gemini timeout 60 → 120 s. Retrying happens once, in the caller: re-run with
  `--skip-existing` (CLI), Celery backoff (worker, #10), the HTTP client after a
  502 (API).
- **Alternatives:** keep the SDK's default 2 retries (hidden cost); fewer SDK
  retries (still hidden); paid tier (not needed for 52 episodes).
- **Seen 2026-12-29:** free-tier Gemini allows **20 requests per day per model**
  (429 `GenerateRequestsPerDayPerProjectPerModel-FreeTier`; resets at midnight
  Pacific = 13:30 IST). Run right after the reset: only 5 of 20 episodes
  succeeded. Timeouts took 181 s = 3 × 60 s: the SDK silently tried each failed
  call 3 times, and every try counted against the 20. About 8 episodes used
  the whole day.
- **Why:**
  - Every SDK retry is a real, billed (or counted) request. The "one retry
    layer" rule from #10 was applied only in the worker; the CLI still had
    the SDK's hidden retries.
  - Timeout below real latency wastes requests: some successful answers took
    65 s, so a 60 s cut-off threw them away and asked again.
- **Status (2026-12-29):** 37 / 52 done. The remaining 15 = 15 requests, under
  the daily 20 now that nothing is retried silently. (How it ended: #15.)

## 14. `extractions` table: "not processed" ≠ "no sponsors"
- **Decision:** `extractions(episode_id, provider, loaded_at)`, primary key
  `(episode_id, provider)`: one row per episode per model whose answer is
  saved, **even an answer with 0 sponsors**. `load_one` writes it in the same
  transaction as the mentions. `db.py load` also registers episodes that have
  no output yet.
- **Problem seen:** with Gemini at 37 / 52, `/ask` cited the Ron Johnson
  episode (4 real sponsors, not processed by Gemini yet) with `sponsors: []`:
  a false "no sponsors" claim. In `mentions`, 33 episodes had no Gemini rows:
  18 really had no sponsors, 15 were never processed. No way to tell them apart.
- **Alternatives:** a status column per model on `episodes` (one new column per
  provider); a fake "no sponsor" brand row in `mentions` (pollutes every count);
  checking `outputs/` files (the API would read the filesystem; DB and files
  can disagree); an append-only history of runs (every re-load adds rows, so
  loads stop being idempotent, and history isn't needed for "processed or not").
- **Why:**
  - Three states per episode: a sponsor list; `[]` = processed, none found;
    `null` = not processed yet. Per show: `episodes` + `processed` counts,
    because partial coverage is normal while a batch is still running.
  - Same transaction as the mentions: the "processed" mark can never be saved
    without them (a crash in between would otherwise claim "0 sponsors").
  - Every episode is registered, processed or not: you can only count what's
    missing if you have the full list (the denominator).
  - `LEFT JOIN mentions ... ON ... AND m.provider = x.provider`: the provider
    check must sit in `ON`. In `WHERE` it drops the NULL rows of processed
    episodes with no sponsors, and the LEFT JOIN becomes an inner join. Checked
    by breaking the query on purpose: the integration test failed
    (`{'show__ep2': None} != {'show__ep2': []}`).
  - Existing data: re-run `db.py load` per provider. Loads are idempotent, so
    the backfill is just a normal load.
- **API change:** `/shows/{slug}/sponsors` returns `{episodes, processed,
  sponsors}` instead of a bare list; `/ask` citations have `sponsors: null`
  when the episode isn't processed.
- **Known limitation:** a failed extraction also counts as "not processed"
  (same as never tried). The error itself is in the CLI output or the Celery
  result, not in the DB.

## 15. Default Gemini model: 3.5 Flash-Lite; Gemini 3 Flash for the eval only
- **Decision:** provider `gemini` = `gemini-3.5-flash-lite`; the API, the worker
  and the DB use it. The stronger `gemini-3-flash-preview` is its own provider,
  `gemini3flash`, used only in the eval, with its own `outputs/gemini3flash/`
  and a 300 s timeout.
- **Alternatives:** Gemini 3 Flash for everything; a paid tier; cap Gemini 3
  Flash's thinking budget so it answers faster.
- **Seen 2026-12-30:**
  - Free-tier limits (AI Studio rate-limit page): Gemini 3 Flash 20 requests
    per day; 3.5 Flash-Lite 500 per day, 15 per minute.
  - Gemini 3 Flash timed out at 120 s on the same 2 short episodes in every
    attempt, while same-size episodes took ~5 s. Streaming one showed why:
    ~63,000 hidden thinking tokens (normal: ~800), first visible token at
    183 s, then a correct answer. With a 300 s timeout, 5 of the last 14
    episodes took ~210 s each; all succeeded.
  - Flash-Lite: 12 of 52 got 503 (server busy) on the first pass; re-run with
    `--skip-existing` until 52 / 52.
- **Why:**
  - 20 requests a day can't serve an API or a batch queue; 500 can.
  - Reasoning models have heavy-tailed latency: the typical answer takes
    seconds, the tail takes minutes, and the hidden thinking tokens are billed
    as output on paid tiers. Set timeouts from the tail, not the average, and
    keep a faster fallback model for the live path.
  - A separate provider name keeps the eval honest: one score never mixes two
    models (`--skip-existing` would otherwise mix them silently).
  - Thinking was not capped: the first 37 episodes ran without a cap, so a cap
    for the rest would mix two setups in one score.

## 16. Final results (2026-12-31): what grounding is worth
| Model | Episodes | Raw P / R / F1 | After grounding P / R / F1 | False alarms on no-sponsor eps | Grounding removed (invented / real) |
|---|---|---|---|---|---|
| gemini-3-flash-preview | 52/52 | 0.95 / 0.99 / 0.97 | 0.95 / 0.98 / 0.97 | 1 / 19 | 0 / 1 |
| gemini-3.5-flash-lite | 52/52 | 0.90 / 0.94 / 0.92 | 0.89 / 0.88 / 0.88 | 2 / 19 | 0 / 7 |
| qwen2.5:3b (local) | 52/52 | 0.79 / 0.90 / 0.84 | 0.84 / 0.75 / 0.79 | 5 / 19 | 12 / 18 |

- **Finding:** grounding only catches inventions on the small model. On the
  strong models it removed 0 invented sponsors, only real ones.
- **Flash-Lite's 7 lost sponsors:** the model found the sponsor but copied the
  quote sloppily: stitched from two places ("Support for this show comes from
  drata.com/darknetdiaries Drata.", fuzzy score 85–89, under the 90 cutoff),
  or cut off before the brand name.
- **Decision:** keep grounding on: a false "X sponsors Y" claim is worse than
  a miss. Not built yet: for strong models, keep low-score sponsors with a
  "needs review" flag instead of dropping them.
- **Remaining false alarms** are mostly labeling-rule cases: the show's own
  products (Talk Python on Python Bytes, HubSpot on My First Million, which
  is in the HubSpot network) and one spelling mismatch (x.ai vs xAI counts as
  a miss plus a false alarm). Not fixed by tuning the prompt on these 52
  episodes: that would overfit the eval set.
- **Saved outputs are committed** (`outputs/<provider>/`, gold episodes only),
  so the eval and `db.py load` work on a fresh clone without new API calls.
