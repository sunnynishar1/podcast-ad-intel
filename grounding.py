"""Grounding check: keep a sponsor only if its evidence is really in the text.

LLMs can invent a sponsor (Ollama 3b invented "Efani") or invent the quote
that "proves" it. Pydantic cannot catch that: a made-up quote is still a
perfectly valid string. So after extraction, every sponsor is checked
against the source text.

Two checks per sponsor:
  1. evidence_quote must appear in the text (fuzzy match, so small changes
     like curly quotes or a dropped comma don't cause false rejects)
  2. the quote must mention the sponsor name (so a real quote can't be
     attached to an invented brand, and "Thanks!" proves nothing)

v2 (2026-12-15, after the first gold-set eval): v1 dropped 17 of Gemini's
real sponsors and 0 fakes. Two causes, both fixed here:
  - the "[https://...]" link markers that fetch_shownotes.py adds to the text
    were missing from the model's quotes -> now removed from BOTH sides
  - the "at least 3 words" rule rejected URL-only sponsor lists
    ("hoxhunt.com/securitynow") -> replaced by check 2

Run the self-test:
    python grounding.py
"""

import re
import unicodedata

from rapidfuzz import fuzz

from schemas import Sponsor, SponsorList

QUOTE_MIN_SCORE = 90  # 0-100: how closely the quote must match some part of the text
NAME_MIN_SCORE = 85  # names get a bit more slack ("Better Help" vs "BetterHelp")

# "[https://...]" markers written by fetch_shownotes.py for every link.
_LINK_MARKER = re.compile(r"\[https?://[^\]]*\]")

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


def normalize(s: str, links: str = "drop") -> str:
    """Make two texts comparable: same unicode form, plain quotes, single spaces, lowercase.

    links="drop": remove "[https://...]" markers (Gemini leaves them out of quotes)
    links="keep": keep the URL itself, drop only the brackets (Ollama quotes
                  ONLY the marker, and the URL is real evidence: drata.com/darknet)
    """
    s = unicodedata.normalize("NFKC", s)
    if links == "drop":
        s = _LINK_MARKER.sub(" ", s)
    else:
        s = _LINK_MARKER.sub(lambda m: " " + m.group(0)[1:-1] + " ", s)
    s = s.translate(_PLAIN_CHARS)
    s = re.sub(r"\s+", " ", s)
    return s.strip().casefold()


def _compact(s: str) -> str:
    """Letters and digits only: 'Trusted Tech Team' -> 'trustedtechteam'."""
    return re.sub(r"[^a-z0-9]", "", s.casefold())


def check_sponsor(sponsor: Sponsor, text_drop: str, text_keep: str) -> tuple[bool, str]:
    """Return (passed, reason). The two texts are normalize(text, "drop"/"keep")."""
    quote_drop = normalize(sponsor.evidence_quote, "drop")
    quote_keep = normalize(sponsor.evidence_quote, "keep")
    name = normalize(sponsor.name, "drop")
    if not quote_keep:
        return False, "empty quote"

    # Check 1. partial_ratio = best match of the quote against ANY same-length window
    # of the text. Try both link styles and take the better score.
    score_drop = fuzz.partial_ratio(quote_drop, text_drop) if quote_drop else 0
    score_keep = fuzz.partial_ratio(quote_keep, text_keep)
    quote_score = max(score_drop, score_keep)
    if quote_score < QUOTE_MIN_SCORE:
        return False, f"quote not in text (score {quote_score:.0f})"

    # Check 2. The quote must mention the sponsor. Compact form catches
    # 'Trusted Tech Team' inside 'trustedtech.team/twit'.
    name_in_quote = (
        _compact(name) in _compact(quote_keep)
        or fuzz.partial_ratio(name, quote_keep) >= NAME_MIN_SCORE
    )
    if not name_in_quote:
        return False, "name not in quote"

    return True, f"ok (quote {quote_score:.0f})"


def raw_from_output(data: dict) -> SponsorList:
    """Rebuild the model's RAW answer (before grounding) from a saved outputs/*.json.

    New files store it as "raw_sponsors". Older files only have what grounding
    kept ("sponsors") + name/quote of what it dropped, so rebuild from those.
    """
    if "raw_sponsors" in data:
        return SponsorList(sponsors=data["raw_sponsors"])
    raw = [Sponsor(**s) for s in data["sponsors"]]
    raw += [Sponsor(name=d["name"], evidence_quote=d["quote"], ad_type="unknown")
            for d in data["diag"].get("dropped", [])]
    return SponsorList(sponsors=raw)


def ground(result: SponsorList, text: str) -> tuple[SponsorList, list[dict]]:
    """Split extracted sponsors into kept (grounded) and dropped (with reasons)."""
    # normalize the long text ONCE (in both link styles), not once per sponsor
    text_drop = normalize(text, "drop")
    text_keep = normalize(text, "keep")
    kept: list[Sponsor] = []
    dropped: list[dict] = []
    for s in result.sponsors:
        ok, reason = check_sponsor(s, text_drop, text_keep)
        if ok:
            kept.append(s)
        else:
            dropped.append(
                {"name": s.name, "quote": s.evidence_quote, "reason": reason}
            )
    return SponsorList(sponsors=kept), dropped


if __name__ == "__main__":
    text = (
        "This episode is sponsored by [https://betterhelp.com/darknet] BetterHelp. "
        "Visit betterhelp.com/darknet to get 10% off your first month.\n"
        "Sponsors:\n [http://hoxhunt.com/securitynow] hoxhunt.com/securitynow"
    )
    fake = SponsorList(
        sponsors=[
            # 1. real: the model left out the [link] marker - still kept
            Sponsor(name="BetterHelp", evidence_quote="This episode is sponsored by BetterHelp",
                    ad_type="unknown"),
            # 2. real, URL-only sponsor list - kept (v1 wrongly dropped this)
            Sponsor(name="Hoxhunt", evidence_quote="hoxhunt.com/securitynow", ad_type="unknown"),
            # 3. real, quote is ONLY the link marker (Ollama style) - kept
            Sponsor(name="BetterHelp", evidence_quote="[https://betterhelp.com/darknet]",
                    ad_type="unknown"),
            # 4. hallucinated: invented quote
            Sponsor(name="Efani", evidence_quote="Efani keeps your phone number safe from SIM swaps",
                    ad_type="unknown"),
            # 5. hallucinated: REAL quote, but attached to an invented brand
            Sponsor(name="Squarespace", evidence_quote="Visit betterhelp.com/darknet to get 10% off",
                    ad_type="unknown"),
        ]
    )

    kept, dropped = ground(fake, text)
    print("KEPT:")
    for s in kept.sponsors:
        print(f"  {s.name}")
    print("DROPPED:")
    for d in dropped:
        print(f"  {d['name']}: {d['reason']}")
