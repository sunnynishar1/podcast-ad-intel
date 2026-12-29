"""Step 5: store extraction results in Postgres.

    python db.py init                                     # create the tables (safe to re-run)
    python db.py load --provider gemini --data data/gold  # load outputs/<provider>/*.json
    python db.py reset                                    # LOCAL DEV: empty all tables

Postgres runs in Docker (port 5433). Connection string: DATABASE_URL in .env.
Loading is idempotent: run it once or ten times, the tables end up the same.
"""
import argparse
import json
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

from brands import canonical_key, display_name
from grounding import ground, raw_from_output

load_dotenv()

SCHEMA = """
CREATE TABLE IF NOT EXISTS shows (
    id   SERIAL PRIMARY KEY,
    slug TEXT NOT NULL UNIQUE                  -- 'huberman-lab'
);

CREATE TABLE IF NOT EXISTS episodes (
    id      SERIAL PRIMARY KEY,
    show_id INT  NOT NULL REFERENCES shows(id),
    stem    TEXT NOT NULL UNIQUE,              -- the .txt filename without extension
    title   TEXT
);

CREATE TABLE IF NOT EXISTS brands (
    id   SERIAL PRIMARY KEY,
    key  TEXT NOT NULL UNIQUE,                 -- normalized, for matching: 'eightsleep'
    name TEXT NOT NULL                         -- for display:              'Eight Sleep'
);

CREATE TABLE IF NOT EXISTS mentions (
    id             SERIAL PRIMARY KEY,
    episode_id     INT  NOT NULL REFERENCES episodes(id),
    brand_id       INT  NOT NULL REFERENCES brands(id),
    provider       TEXT NOT NULL,              -- 'gemini' / 'ollama'
    raw_name       TEXT NOT NULL,              -- exactly what the model wrote
    promo_code     TEXT,
    url            TEXT,
    evidence_quote TEXT NOT NULL,
    ad_type        TEXT NOT NULL,
    loaded_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (episode_id, brand_id, provider)    -- one row per brand per episode per model
);

-- One row per episode per model whose answer is saved, even an answer with 0
-- sponsors. No row = that model hasn't processed the episode: unknown, NOT zero.
CREATE TABLE IF NOT EXISTS extractions (
    episode_id INT  NOT NULL REFERENCES episodes(id),
    provider   TEXT NOT NULL,
    loaded_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (episode_id, provider)         -- re-loading updates the row, never adds one
);
"""


def connect() -> psycopg.Connection:
    return psycopg.connect(os.environ["DATABASE_URL"])


def init() -> None:
    with connect() as conn:
        conn.execute(SCHEMA)
    print("tables ready: shows, episodes, brands, mentions, extractions")


def reset() -> None:
    """LOCAL DEV ONLY: empty all tables (e.g. after changing brand cleanup rules).
    Safe here because every row can be rebuilt from outputs/ with `load`."""
    with connect() as conn:
        conn.execute("TRUNCATE extractions, mentions, brands, episodes, shows RESTART IDENTITY")
    print("all tables emptied")


# Each upsert returns the row's id, whether the row is new or already existed.
# ON CONFLICT ... DO NOTHING would return NO row on a conflict, so we use a
# "do-nothing update" (SET x = EXCLUDED.x) to make RETURNING id always work.

def upsert_show(cur: psycopg.Cursor, slug: str) -> int:
    cur.execute(
        """INSERT INTO shows (slug) VALUES (%s)
           ON CONFLICT (slug) DO UPDATE SET slug = EXCLUDED.slug
           RETURNING id""",
        (slug,),
    )
    return cur.fetchone()[0]


def upsert_episode(cur: psycopg.Cursor, show_id: int, stem: str, title: str) -> int:
    cur.execute(
        """INSERT INTO episodes (show_id, stem, title) VALUES (%s, %s, %s)
           ON CONFLICT (stem) DO UPDATE SET title = EXCLUDED.title
           RETURNING id""",
        (show_id, stem, title),
    )
    return cur.fetchone()[0]


def upsert_brand(cur: psycopg.Cursor, name: str) -> int | None:
    key = canonical_key(name)  # 'DrinkAG1.com/Tim' and 'AG1' -> same key 'ag1'
    if not key:
        return None  # nothing usable left after cleaning (e.g. name was only punctuation)
    cur.execute(
        """INSERT INTO brands (key, name) VALUES (%s, %s)
           ON CONFLICT (key) DO UPDATE SET name =
               -- keep the nicer display name: replace a URL-looking one ('x.com/tim')
               CASE WHEN brands.name LIKE '%%/%%' AND EXCLUDED.name NOT LIKE '%%/%%'
                    THEN EXCLUDED.name ELSE brands.name END
           RETURNING id""",
        (key, display_name(name)),
    )
    return cur.fetchone()[0]


def upsert_mention(cur: psycopg.Cursor, episode_id: int, brand_id: int,
                   provider: str, s) -> None:
    cur.execute(
        """INSERT INTO mentions (episode_id, brand_id, provider, raw_name,
                                 promo_code, url, evidence_quote, ad_type)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
           ON CONFLICT (episode_id, brand_id, provider) DO UPDATE SET
               raw_name = EXCLUDED.raw_name,
               promo_code = EXCLUDED.promo_code,
               url = EXCLUDED.url,
               evidence_quote = EXCLUDED.evidence_quote,
               ad_type = EXCLUDED.ad_type,
               loaded_at = now()""",
        (episode_id, brand_id, provider, s.name,
         s.promo_code, s.url, s.evidence_quote, s.ad_type),
    )


def register_episode(cur: psycopg.Cursor, stem: str, text: str) -> int:
    """Make sure the show and episode rows exist; return the episode id.
    Every episode gets registered, processed or not: you can only see what's
    MISSING if you have the full list."""
    show_id = upsert_show(cur, stem.split("__")[0])
    title = text.splitlines()[0].removeprefix("Title:").strip()
    return upsert_episode(cur, show_id, stem, title)


def load_one(cur: psycopg.Cursor, provider: str, stem: str, text: str, data: dict) -> int:
    """Save one episode's result. Returns the number of mentions written.
    Used by `load` (all episodes) and by the Celery worker (one episode)."""
    kept, _ = ground(raw_from_output(data), text)  # current grounding rules
    episode_id = register_episode(cur, stem, text)

    # Replace this episode's old answer from this model: if a re-run
    # finds FEWER sponsors, the extra old rows must not linger.
    cur.execute("DELETE FROM mentions WHERE episode_id = %s AND provider = %s",
                (episode_id, provider))
    n = 0
    for s in kept.sponsors:
        brand_id = upsert_brand(cur, s.name)
        if brand_id is None:
            continue
        upsert_mention(cur, episode_id, brand_id, provider, s)
        n += 1

    # Mark "this model has processed this episode", even when n == 0.
    # Same transaction as the mentions above: the mark is never saved without them.
    cur.execute(
        """INSERT INTO extractions (episode_id, provider) VALUES (%s, %s)
           ON CONFLICT (episode_id, provider) DO UPDATE SET loaded_at = now()""",
        (episode_id, provider),
    )
    return n


def load(provider: str, data_dir: str) -> None:
    out_dir = Path("outputs") / provider
    n_episodes = n_mentions = n_missing = 0

    # One transaction for the whole load: if anything fails, NOTHING is saved
    # (no half-loaded state). `with connect()` commits at the end, or rolls back.
    with connect() as conn, conn.cursor() as cur:
        for f in sorted(Path(data_dir).glob("*.txt")):
            text = f.read_text(encoding="utf-8")
            out = out_dir / f"{f.stem}.json"
            if not out.exists():
                # Not extracted by this model yet (or extraction failed).
                # Register the episode anyway, so it counts as "not processed".
                register_episode(cur, f.stem, text)
                n_missing += 1
                continue
            data = json.loads(out.read_text(encoding="utf-8"))
            n_mentions += load_one(cur, provider, f.stem, text, data)
            n_episodes += 1

    print(f"loaded {n_episodes} episodes, {n_mentions} mentions from {provider}; "
          f"{n_missing} episodes not processed by {provider} yet")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["init", "load", "reset"])
    ap.add_argument("--provider", default="gemini")
    ap.add_argument("--data", default="data/gold")
    args = ap.parse_args()

    if args.command == "init":
        init()
    elif args.command == "reset":
        reset()
    else:
        load(args.provider, args.data)


if __name__ == "__main__":
    main()
