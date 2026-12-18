"""Step 10: measure RETRIEVAL quality on a small question gold set.

    python eval_rag.py

Retrieval only (no LLM): free, fast, deterministic. If the right chunk is not
retrieved, no prompt can fix the answer, so this is measured first.

  hit@1  = right episode is the FIRST result
  hit@k  = right episode is somewhere in the top k
  MRR    = mean of 1/rank (rank 1 -> 1.0, rank 2 -> 0.5, missing -> 0)
  NONE questions (answer not in any episode) pass if the best score is below
  rag.MIN_SCORE, i.e. /ask would say "I don't know" without calling the LLM.
"""
import csv

from rag import MIN_SCORE
from vectorstore import search

K = 5
QUESTIONS = "data/gold/rag_questions.csv"


def rank_of(stem: str, hits: list[dict]) -> int | None:
    """1-based rank of the episode among the hits, counting each episode once
    (several chunks of one episode must not push others down the ranking)."""
    seen: list[str] = []
    for h in hits:
        if h["stem"] not in seen:
            seen.append(h["stem"])
    return seen.index(stem) + 1 if stem in seen else None


def main() -> None:
    with open(QUESTIONS, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    answerable = [r for r in rows if r["stem"] != "NONE"]
    unanswerable = [r for r in rows if r["stem"] == "NONE"]

    hit1 = hitk = 0
    rr_sum = 0.0
    misses = []
    for r in answerable:
        hits = search(r["question"], k=K * 3)   # extra chunks, so K unique episodes remain
        rank = rank_of(r["stem"], hits)
        if rank == 1:
            hit1 += 1
        if rank is not None and rank <= K:
            hitk += 1
            rr_sum += 1 / rank
        else:
            misses.append((r["question"], r["stem"], hits[0]["stem"], hits[0]["score"]))

    none_ok = 0
    none_fail = []
    for r in unanswerable:
        best = search(r["question"], k=1)[0]
        if best["score"] < MIN_SCORE:
            none_ok += 1
        else:
            none_fail.append((r["question"], best["stem"], best["score"]))

    n = len(answerable)
    print(f"answerable questions: {n}")
    print(f"  hit@1 = {hit1}/{n} = {hit1 / n:.2f}")
    print(f"  hit@{K} = {hitk}/{n} = {hitk / n:.2f}")
    print(f"  MRR   = {rr_sum / n:.2f}")
    print(f"unanswerable (NONE): {none_ok}/{len(unanswerable)} correctly below {MIN_SCORE}")

    for q, want, got, score in misses:
        print(f"\nMISS: {q}\n  wanted {want}\n  top    {got} ({score})")
    for q, got, score in none_fail:
        print(f"\nNONE ABOVE CUTOFF: {q}\n  top {got} ({score})")


if __name__ == "__main__":
    main()
