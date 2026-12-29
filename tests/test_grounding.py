"""The fact-check: real sponsors survive, invented ones are dropped.
Cases come from real bugs (see DECISIONS.md #4)."""
import pytest

from grounding import ground
from schemas import Sponsor, SponsorList

TEXT = (
    "This episode is sponsored by [https://betterhelp.com/darknet] BetterHelp. "
    "Visit betterhelp.com/darknet to get 10% off your first month.\n"
    "Sponsors:\n [http://hoxhunt.com/securitynow] hoxhunt.com/securitynow"
)


def check(name: str, quote: str):
    result = SponsorList(sponsors=[Sponsor(name=name, evidence_quote=quote, ad_type="unknown")])
    kept, dropped = ground(result, TEXT)
    return [s.name for s in kept.sponsors], dropped


@pytest.mark.parametrize("name, quote", [
    ("BetterHelp", "This episode is sponsored by BetterHelp"),  # model left out the [link] marker
    ("Hoxhunt", "hoxhunt.com/securitynow"),                     # URL-only sponsor list (v1 dropped it)
    ("BetterHelp", "[https://betterhelp.com/darknet]"),         # quote is only a marker (v2 dropped it)
])
def test_real_sponsors_are_kept(name, quote):
    kept, dropped = check(name, quote)
    assert kept == [name]
    assert dropped == []


def test_invented_quote_is_dropped():
    kept, dropped = check("Efani", "Efani keeps your phone number safe from SIM swaps")
    assert kept == []
    assert dropped[0]["reason"].startswith("quote not in text")


def test_real_quote_attached_to_invented_brand_is_dropped():
    kept, dropped = check("Squarespace", "Visit betterhelp.com/darknet to get 10% off")
    assert kept == []
    assert dropped[0]["reason"] == "name not in quote"


def test_empty_quote_is_dropped():
    kept, dropped = check("BetterHelp", "")
    assert kept == []
    assert dropped[0]["reason"] == "empty quote"
