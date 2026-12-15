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

## 6. Results so far (2026-12-15)
| Model | Episodes | Raw P / R / F1 | After grounding P / R / F1 | False alarms on no-sponsor eps |
|---|---|---|---|---|
| gemini-3-flash-preview | 24/52 (free-tier 429s) | 1.00 / 1.00 / 1.00 | 1.00 / 0.98 / 0.99 | 0 |
| qwen2.5:3b (Ollama, local) | 52/52 | 0.78 / 0.89 / 0.83 | 0.83 / 0.74 / 0.78 | 5 / 19 |

- Grounding is nearly free for the strong model and trades recall for
  precision on the weak one. Remaining Ollama drops are mostly the model's
  fault: empty quotes, or names that don't match their own quote
  ("Helix Sleep premium mattresses", "Sondra" for Sondera).
- For a sponsor database sold to brands, a false "X sponsors Y" claim is worse
  than a miss → precision matters more → keep grounding on.

## 5. Eval re-runs grounding; failed calls are excluded, not scored as empty
- **Decision:** `eval.py` rebuilds the raw answer (kept + dropped) from the
  saved JSON and re-applies the current `grounding.py`.
- **Why:** grounding can be tuned and re-measured without new LLM calls
  (free-tier quota). A missing output (429/timeout) is reported separately;
  scoring it as "found nothing" would make an outage look like bad recall.
- **Known limitation:** name matching treats "Shop" and "Shopify" as one brand
  (substring rule).
