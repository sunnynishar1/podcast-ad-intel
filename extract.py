"""Step 4: extract sponsors from every text file with a schema-constrained call.

Run:
    python extract.py --provider gemini
    python extract.py --provider gemini --data data/gold --skip-existing --delay 7
    python extract.py --provider ollama --data data/public

Writes one JSON per input file to outputs/<provider>/ (gitignored).
"""
import argparse
import json
import time
from pathlib import Path

from openai import APIError
from pydantic import ValidationError

from grounding import ground
from llm import PROVIDERS, get_client
from schemas import SponsorList

SYSTEM = (
    "You extract paid podcast sponsors from episode text. "
    "Only include brands that are advertised or thanked as sponsors. "
    "Do not include guests, the podcast itself, or brands merely discussed. "
    "If there are no sponsors, return an empty list. "
    # Day 1 bug: Gemini guessed host_read from written show notes. Written text
    # cannot show who read an ad aloud, so ban the guess unless the text says it.
    "The text is written show notes, not audio: set ad_type to \"unknown\" "
    "unless the text explicitly says how the ad is delivered."
)


def build_messages(text: str) -> list[dict]:
    # Long content first, instruction repeated AFTER it: if the start of a long
    # prompt ever gets truncated, the task is still present at the end.
    user = (
        f"<episode_text>\n{text}\n</episode_text>\n\n"
        "Extract every paid sponsor from the episode text above."
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def extract(client, model: str, text: str) -> tuple[SponsorList | None, dict]:
    """Return (parsed result or None, diagnostics)."""
    start = time.perf_counter()
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=build_messages(text),
            temperature=0,
            # Structured outputs: the provider constrains decoding to this schema.
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "sponsor_list", "schema": SponsorList.model_json_schema()},
            },
        )
    except APIError as e:
        # Timeout, no connection, 429 rate limit, 503 overloaded... The SDK has
        # already retried (max_retries in llm.py). Record it and let main() move
        # on to the next file instead of crashing the whole run.
        return None, {
            "finish_reason": None,
            "prompt_tokens": None,
            "output_tokens": None,
            "latency_s": round(time.perf_counter() - start, 2),
            "error": f"{type(e).__name__}: {e}",
        }
    choice = resp.choices[0]
    diag = {
        "finish_reason": choice.finish_reason,
        "prompt_tokens": resp.usage.prompt_tokens,
        "output_tokens": resp.usage.completion_tokens,
        "latency_s": round(time.perf_counter() - start, 2),
    }

    # Truncated output = incomplete JSON. Do not try to parse it.
    if choice.finish_reason == "length":
        diag["error"] = "truncated (finish_reason=length)"
        return None, diag

    raw = choice.message.content or ""
    try:
        # Pydantic job #3: validate shape + types; raises on anything off-schema.
        return SponsorList.model_validate_json(raw), diag
    except ValidationError as e:
        diag["error"] = f"validation failed: {e.errors()[:2]}"
        diag["raw_head"] = raw[:200]
        return None, diag


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=PROVIDERS, default="gemini")
    ap.add_argument("--model", help="override the provider's default model")
    ap.add_argument("--data", default="data/public")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip files that already have an output JSON (resume after 429s)")
    ap.add_argument("--delay", type=float, default=0.0,
                    help="seconds to wait between calls (free-tier rate limits)")
    args = ap.parse_args()

    client, model = get_client(args.provider, args.model)
    out_dir = Path("outputs") / args.provider
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(Path(args.data).glob("*.txt"))
    if not files:
        raise SystemExit(f"No .txt files in {args.data}")

    print(f"provider: {args.provider} ({model}), files: {len(files)}\n")
    total_found = 0    # sponsors the model returned, across all files
    total_dropped = 0  # of those, how many failed the grounding check

    for f in files:
        out_path = out_dir / f"{f.stem}.json"
        if args.skip_existing and out_path.exists():
            continue  # already done in an earlier run
        time.sleep(args.delay)  # stay under the provider's requests-per-minute limit
        text = f.read_text(encoding="utf-8")  # kept in a variable: extract AND ground need it
        result, diag = extract(client, model, text)
        print(f"== {f.name}")
        print(f"   tokens in/out: {diag['prompt_tokens']}/{diag['output_tokens']}, "
              f"{diag['latency_s']}s, finish={diag['finish_reason']}")
        if result is None:
            print(f"   ERROR: {diag['error']}")
            if "raw_head" in diag:
                print(f"   raw: {diag['raw_head']!r}")
            continue

        # Fact-check: keep only sponsors whose quote and name are really in the text.
        total_found += len(result.sponsors)
        raw_sponsors = result.model_dump()["sponsors"]  # saved too: grounding can be re-run later
        result, dropped = ground(result, text)
        total_dropped += len(dropped)
        diag["dropped"] = dropped  # saved in the JSON so we can review what was removed
        for d in dropped:
            print(f"   DROPPED {d['name']}: {d['reason']}")

        if not result.sponsors:
            print("   (no sponsors)")
        for s in result.sponsors:
            print(f"   - {s.name} | code={s.promo_code} | url={s.url} | {s.ad_type}")
            print(f"     \"{s.evidence_quote}\"")
        out_path.write_text(
            json.dumps({"file": f.name, **result.model_dump(),
                        "raw_sponsors": raw_sponsors, "diag": diag}, indent=2),
            encoding="utf-8",
        )
        print()

    print(f"grounding: dropped {total_dropped} of {total_found} sponsors the model returned")


if __name__ == "__main__":
    main()
