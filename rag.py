"""Step 9: answer questions about the episodes, with citations (RAG).

    python rag.py "Which episodes discuss AI safety, and who sponsored them?"
    python rag.py "..." --provider gemini

question -> top-k chunks (vectorstore.search) -> LLM answers ONLY from them,
citing [S1], [S2]... -> citation check -> sponsors of cited episodes from Postgres.
"""
import argparse
import re

from db import connect
from llm import get_client
from vectorstore import search

# Best chunk scoring below this = nothing relevant is indexed: answer
# "I don't know" WITHOUT calling the LLM. Measured on 2026-12-18: unrelated
# questions (pizza, tomatoes, football) scored 0.52-0.61, real ones 0.66-0.75.
# Rough (7 questions) -> the prompt's "I don't know" rule is the second guard.
MIN_SCORE = 0.60
NO_ANSWER = "I don't know based on the indexed episodes."

SYSTEM = (
    "You answer questions about podcast episodes using ONLY the numbered sources "
    "provided. After every claim, cite its source in square brackets, e.g. [S2]. "
    "Do not use outside knowledge. If the sources do not contain the answer, "
    f"reply exactly: {NO_ANSWER}"
)

# Models don't always copy the format: Ollama wrote "[Source S1, S2, S3]"
# instead of "[S1][S2][S3]" (2026-12-18). Accept any S# INSIDE square brackets;
# the numbers are still checked against what we actually retrieved.
_BRACKETS = re.compile(r"\[([^\]]*)\]")
_SOURCE_NUM = re.compile(r"\bS(\d+)\b")


def build_messages(question: str, hits: list[dict]) -> list[dict]:
    # Short ids (S1..S5) instead of long episode names: easier for a small
    # model to copy exactly, and trivial to check afterwards.
    sources = "\n\n".join(
        f"<source id=\"S{i}\" episode=\"{h['title']}\">\n{h['text']}\n</source>"
        for i, h in enumerate(hits, start=1)
    )
    user = f"{sources}\n\nQuestion: {question}\nAnswer with [S#] citations."
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def check_citations(answer: str, n_sources: int) -> tuple[list[int], list[int]]:
    """Split cited source numbers into valid (1..n) and invalid (made up)."""
    cited = sorted({int(n) for inside in _BRACKETS.findall(answer)
                    for n in _SOURCE_NUM.findall(inside)})
    valid = [n for n in cited if 1 <= n <= n_sources]
    invalid = [n for n in cited if not 1 <= n <= n_sources]
    return valid, invalid


def sponsors_for(stems: list[str], provider: str = "gemini") -> dict[str, list[str] | None]:
    """Hybrid step: exact sponsor facts come from SQL, not from the LLM.
    Per episode: its sponsors ([] = processed, none found), or None = this
    model hasn't processed it yet (unknown, NOT "no sponsors")."""
    if not stems:
        return {}
    with connect() as conn:
        # FROM extractions = only episodes this model processed. LEFT JOIN keeps
        # a processed episode that has no mentions (its name comes back NULL).
        # The provider match is in ON, not WHERE: in WHERE it would drop those
        # NULL rows and quietly turn the LEFT JOIN into an inner join.
        rows = conn.execute(
            """SELECT e.stem, b.name
               FROM extractions x
               JOIN episodes e      ON e.id = x.episode_id
               LEFT JOIN mentions m ON m.episode_id = x.episode_id AND m.provider = x.provider
               LEFT JOIN brands b   ON b.id = m.brand_id
               WHERE e.stem = ANY(%s) AND x.provider = %s
               ORDER BY e.stem, b.name""",
            (stems, provider),
        ).fetchall()
    out: dict[str, list[str] | None] = {s: None for s in stems}  # start: not processed
    for stem, name in rows:
        if out[stem] is None:
            out[stem] = []             # a row came back = processed
        if name is not None:           # NULL name = processed, no sponsors
            out[stem].append(name)
    return out


def answer(question: str, provider: str = "ollama", k: int = 5,
           show: str | None = None, client_factory=get_client) -> dict:
    hits = search(question, k=k, show=show)

    # Guard 1: nothing relevant retrieved -> don't even ask the LLM.
    if not hits or hits[0]["score"] < MIN_SCORE:
        return {"answer": NO_ANSWER, "citations": [], "invalid_citations": [],
                "grounded": True, "best_score": hits[0]["score"] if hits else None}

    client, model = client_factory(provider)
    resp = client.chat.completions.create(
        model=model, messages=build_messages(question, hits), temperature=0,
    )
    text = (resp.choices[0].message.content or "").strip()

    # Guard 2: check the citations. A citation to a source we never gave the
    # model is invented. An answer with claims but no citations is unsupported.
    valid, invalid = check_citations(text, len(hits))
    said_no = NO_ANSWER.lower().rstrip(".") in text.lower()
    grounded = not invalid and (bool(valid) or said_no)

    cited_hits = [hits[n - 1] for n in valid]
    stems = list(dict.fromkeys(h["stem"] for h in cited_hits))  # unique, keep order
    sponsors = sponsors_for(stems)
    citations = [
        {"id": f"S{n}", "stem": h["stem"], "title": h["title"], "chunk": h["chunk"],
         "score": h["score"], "sponsors": sponsors.get(h["stem"])}  # None = unknown, not []
        for n, h in zip(valid, cited_hits)
    ]
    return {"answer": text, "citations": citations, "invalid_citations": invalid,
            "grounded": grounded, "best_score": hits[0]["score"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--provider", default="ollama")
    ap.add_argument("-k", type=int, default=5)
    args = ap.parse_args()

    r = answer(args.question, args.provider, args.k)
    print(r["answer"], "\n")
    print(f"grounded={r['grounded']}  best_score={r['best_score']}  "
          f"invalid_citations={r['invalid_citations']}")
    for c in r["citations"]:
        sponsors = "not processed yet" if c["sponsors"] is None else c["sponsors"]
        print(f"  {c['id']} {c['stem']} (chunk {c['chunk']}, {c['score']})  sponsors={sponsors}")


if __name__ == "__main__":
    main()
