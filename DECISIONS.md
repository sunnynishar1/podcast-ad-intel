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

## 6. Results so far (2026-12-16)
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
- **Decision:** 4 tables: `shows`, `episodes`, `brands`, `mentions`.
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
  - Status codes say whose fault it is: 404 unknown show vs 200 `[]` for a
    real show with no sponsors (missing ≠ zero); 502 when the LLM behind us
    fails (not 500, which means our own bug).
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
