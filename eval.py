"""Score extraction outputs against the hand-labeled gold set.

First extract, then score:
    python extract.py --provider gemini --data data/gold
    python eval.py --provider gemini

Compares outputs/<provider>/<episode>.json with data/gold/labels.csv and
prints precision / recall / F1, before and after the grounding check.

Grounding is RE-RUN here with the current grounding.py, so a grounding change
can be measured without calling the LLM again (saves free-tier quota).
"""
import argparse
import csv
import json
import re
from pathlib import Path

from rapidfuzz import fuzz

from grounding import ground
from schemas import Sponsor, SponsorList

LABELS = Path("data/gold/labels.csv")
GOLD_TEXT = Path("data/gold")
NAME_MATCH_SCORE = 85  # fuzzy score for "same brand, written a bit differently"


def norm_name(name: str) -> str:
    """'Coder.com' -> 'coder', 'Eight Sleep' -> 'eightsleep', 'Fly.io' -> 'fly'."""
    name = name.strip().lower()
    name = re.sub(r"^(https?://)?(www\.)?", "", name)               # drop http:// and www.
    name = re.sub(r"\.(com|ai|io|md|org|co|fm)(/.*)?$", "", name)   # drop .com, .ai ... and any /path
    return re.sub(r"[^a-z0-9]", "", name)                            # keep only letters and digits


def same_brand(a: str, b: str) -> bool:
    """True if two NORMALIZED names are the same brand."""
    if a == b:
        return True
    # 'clickhouse' vs 'clickhouseobservability': one name inside the other.
    # Min length 4 so tiny names don't match by accident.
    if min(len(a), len(b)) >= 4 and (a in b or b in a):
        return True
    return fuzz.ratio(a, b) >= NAME_MATCH_SCORE  # small spelling differences


def match(gold: list[str], pred: list[str]) -> tuple[int, list[str], list[str]]:
    """Pair each predicted name with at most one gold name.

    Returns (hits, false_alarms, misses).
    """
    unmatched_gold = list(gold)  # copy: we remove names from it as they get matched
    false_alarms = []
    hits = 0
    for p in pred:
        found = None
        for g in unmatched_gold:
            if same_brand(norm_name(p), norm_name(g)):
                found = g
                break
        if found is None:
            false_alarms.append(p)     # the model said it, the key doesn't have it
        else:
            unmatched_gold.remove(found)
            hits += 1
    return hits, false_alarms, unmatched_gold  # whatever is left in gold = misses


def prf(hits: int, n_pred: int, n_gold: int) -> tuple[float, float, float]:
    """Precision, recall, F1. Guards stop division by zero."""
    precision = hits / n_pred if n_pred else 0.0
    recall = hits / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def load_gold() -> dict[str, list[str]]:
    """labels.csv -> {episode_stem: [sponsor names]}. NONE -> empty list."""
    gold = {}
    # utf-8-sig: also reads the file correctly if Excel saved it with a BOM
    with LABELS.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            raw = row["sponsors"].strip()
            names = [] if raw.upper() == "NONE" else [n.strip() for n in raw.split(";") if n.strip()]
            gold[Path(row["file"]).stem] = names
    return gold


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="gemini")
    args = ap.parse_args()

    gold = load_gold()
    out_dir = Path("outputs") / args.provider

    # Running totals, for BEFORE and AFTER grounding.
    totals = {"before": [0, 0, 0], "after": [0, 0, 0]}  # [hits, n_pred, n_gold]
    missing, noisy_empty, worst = [], [], []
    n_empty = 0  # scored episodes whose correct answer is "no sponsors"

    for stem, gold_names in gold.items():
        path = out_dir / f"{stem}.json"
        if not path.exists():
            missing.append(stem)  # extract failed or was not run: don't count it as "found nothing"
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        # Rebuild the model's RAW answer: what extract.py kept + what it dropped.
        raw = [Sponsor(name=s["name"], evidence_quote=s["evidence_quote"], ad_type="unknown")
               for s in data["sponsors"]]
        raw += [Sponsor(name=d["name"], evidence_quote=d["quote"], ad_type="unknown")
                for d in data["diag"].get("dropped", [])]
        text = (GOLD_TEXT / f"{stem}.txt").read_text(encoding="utf-8")
        kept, _ = ground(SponsorList(sponsors=raw), text)  # current grounding rules

        before = [s.name for s in raw]
        after = [s.name for s in kept.sponsors]
        if not gold_names:
            n_empty += 1

        for stage, pred in (("before", before), ("after", after)):
            hits, _, _ = match(gold_names, pred)
            totals[stage][0] += hits
            totals[stage][1] += len(pred)
            totals[stage][2] += len(gold_names)

        hits, false_alarms, misses = match(gold_names, after)
        if not gold_names and after:
            noisy_empty.append(stem)
        if false_alarms or misses:
            worst.append((len(false_alarms) + len(misses), stem, misses, false_alarms))

    scored = len(gold) - len(missing)
    print(f"provider: {args.provider}   scored {scored}/{len(gold)} episodes")
    if missing:
        print(f"  {len(missing)} missing outputs (extract failed or not run) - not counted")
    print()
    print(f"{'':18}{'precision':>10}{'recall':>8}{'F1':>7}")
    for stage in ("before", "after"):
        p, r, f = prf(*totals[stage])
        print(f"{stage + ' grounding':18}{p:>10.2f}{r:>8.2f}{f:>7.2f}")

    removed_real = totals["before"][0] - totals["after"][0]
    removed_total = totals["before"][1] - totals["after"][1]
    print(f"\ngrounding removed {removed_total}: {removed_total - removed_real} fake (good), "
          f"{removed_real} real (bad)")
    print(f"no-sponsor episodes with a false alarm: {len(noisy_empty)}/{n_empty}")

    print("\nworst episodes (after grounding):")
    for _, stem, misses, false_alarms in sorted(worst, reverse=True)[:8]:
        print(f"  {stem[:55]}")
        if misses:
            print(f"      missed:       {misses}")
        if false_alarms:
            print(f"      false alarms: {false_alarms}")


if __name__ == "__main__":
    main()
