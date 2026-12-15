"""Grounding check: keep a sponsor only if its evidence is really in the text.

LLMs can invent a sponsor (Ollama 3b invented "Efani") or invent the quote
that "proves" it. Pydantic cannot catch that: a made-up quote is still a
perfectly valid string. So after extraction, every sponsor is checked
against the source text.

Two checks per sponsor:
  1. evidence_quote must appear in the text (fuzzy match, so small changes
     like curly quotes or a dropped comma don't cause false rejects)
  2. the sponsor name must appear in the text

Run the self-test:
    python grounding.py
"""

import re
import unicodedata

from rapidfuzz import fuzz

from schemas import Sponsor, SponsorList

QUOTE_MIN_SCORE = 90  # 0-100: how closely the quote must match some part of the text
NAME_MIN_SCORE = 85  # names get a bit more slack ("Better Help" vs "BetterHelp")
QUOTE_MIN_WORDS = 3  # "Thanks!" matches almost any text, so it proves nothing

# Curly quotes and long dashes -> plain ASCII, so "it’s" and "it's" compare equal.
_PLAIN_CHARS = str.maketrans(
    {
        "‘": "'",
        "’": "'",  # ‘ ’
        "“": '"',
        "”": '"',  # “ ”
        "–": "-",
        "—": "-",  # – —
    }
)


def normalize(s: str) -> str:
    """Make two texts comparable: same unicode form, plain quotes, single spaces, lowercase."""
    s = unicodedata.normalize("NFKC", s)
    s = s.translate(_PLAIN_CHARS)
    s = re.sub(r"\s+", " ", s)
    return s.strip().casefold()


def check_sponsor(sponsor: Sponsor, text_norm: str) -> tuple[bool, str]:
    """Return (passed, reason). text_norm must already be normalized."""
    quote = normalize(sponsor.evidence_quote)

    n_words = len(quote.split())
    if n_words < QUOTE_MIN_WORDS:
        return False, f"quote too short ({n_words} words)"

    # partial_ratio = best match of the quote against ANY same-length window of the text.
    quote_score = fuzz.partial_ratio(quote, text_norm)
    if quote_score < QUOTE_MIN_SCORE:
        return False, f"quote not in text (score {quote_score:.0f})"

    name_score = fuzz.partial_ratio(normalize(sponsor.name), text_norm)
    if name_score < NAME_MIN_SCORE:
        return False, f"name not in text (score {name_score:.0f})"

    return True, f"ok (quote {quote_score:.0f}, name {name_score:.0f})"


def ground(result: SponsorList, text: str) -> tuple[SponsorList, list[dict]]:
    """Split extracted sponsors into kept (grounded) and dropped (with reasons)."""
    text_norm = normalize(text)  # normalize the long text ONCE, not once per sponsor
    kept: list[Sponsor] = []
    dropped: list[dict] = []
    for s in result.sponsors:
        ok, reason = check_sponsor(s, text_norm)
        if ok:
            kept.append(s)
        else:
            dropped.append(
                {"name": s.name, "quote": s.evidence_quote, "reason": reason}
            )
    return SponsorList(sponsors=kept), dropped


if __name__ == "__main__":
    text = (
        "This episode is sponsored by BetterHelp. Visit betterhelp.com/darknet "
        "to get 10% off your first month."
    )
    fake = SponsorList(
        sponsors=[
            # 1. real: quote and name both in the text
            Sponsor(
                name="BetterHelp",
                evidence_quote="This episode is sponsored by BetterHelp",
                ad_type="unknown",
            ),
            # 2. hallucinated: neither quote nor name exists in the text
            Sponsor(
                name="Efani",
                evidence_quote="Visit betterhelp.com/darknet to get 10% off",
                ad_type="unknown",
            ),
            # 3. junk quote: too short to prove anything
            Sponsor(name="Squarespace", evidence_quote="Thanks!", ad_type="unknown"),
        ]
    )

    kept, dropped = ground(fake, text)
    print("KEPT:")
    for s in kept.sponsors:
        print(f"  {s.name}")
    print("DROPPED:")
    for d in dropped:
        print(f"  {d['name']}: {d['reason']}")
