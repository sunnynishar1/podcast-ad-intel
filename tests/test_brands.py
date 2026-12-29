"""Brand cleanup: different spellings of one company get one key (DECISIONS.md #7)."""
import pytest

from brands import canonical_key


@pytest.mark.parametrize("name, key", [
    ("DrinkAG1.com/Tim", "ag1"),
    ("[https://drinkag1.com/huberman] AG1", "ag1"),
    ("FromOurPlace.com/Tim", "ourplace"),
    ("Our Place", "ourplace"),
    ("hoxhunt.com/securitynow", "hoxhunt"),
    ("Function", "functionhealth"),
    ("Function Health", "functionhealth"),
    ("trustedtech.team/twit", "trustedtechteam"),
    ("Trusted Tech Team", "trustedtechteam"),
    ("[https://antithesis.com/dwarkesh] Antithesis", "antithesis"),
    ("Fly.io", "fly"),
    ("Coder.com", "coder"),
    ("Eight Sleep", "eightsleep"),
    ("Glean", "glean"),          # not a URL: "get"-style prefixes are never stripped
])
def test_canonical_key(name, key):
    assert canonical_key(name) == key
