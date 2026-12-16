"""Brand name cleanup (entity resolution): decide when two strings are one brand.

The model writes the same brand many ways:
    "AG1", "DrinkAG1.com/Tim", "[https://drinkag1.com/huberman] AG1"
canonical_key() maps all of them to ONE key ("ag1"). The database groups
brands by this key, and eval.py uses it to compare names with the gold set.

This only fixes NAMES. It never decides whether something is a real sponsor:
that is the model's job, and eval.py measures it.

Self-test:
    python brands.py
"""
import re

_LINK_MARKER = re.compile(r"\[https?://[^\]]*\]")  # added by fetch_shownotes.py
# "drinkag1.com/tim" -> group(1) = "drinkag1"
_DOMAIN = re.compile(r"^(?:https?://)?(?:www\.)?([a-z0-9-]+)\.[a-z.]{2,}(?:/.*)?$")

# Sponsor domains often start with a verb: drinkag1.com, joindeleteme.com,
# hellolingo.com, fromourplace.com. Only stripped from names that were URLs.
_DOMAIN_PREFIXES = ("drink", "join", "get", "try", "from", "hello")

# Cases the rules can't work out. Small on purpose: add only what eval or the
# brands table shows is needed.
_ALIASES = {
    "function": "functionhealth",       # "Function" (Huberman) = Function Health
    "trustedtech": "trustedtechteam",   # trustedtech.team/twit
}


def canonical_key(name: str) -> str:
    """'DrinkAG1.com/Tim' -> 'ag1', 'Eight Sleep' -> 'eightsleep', 'Fly.io' -> 'fly'."""
    s = _LINK_MARKER.sub(" ", name).strip().lower()

    m = _DOMAIN.match(s)
    from_domain = m is not None
    if from_domain:
        s = m.group(1)  # keep only the domain's main part

    key = re.sub(r"[^a-z0-9]", "", s)  # letters and digits only

    if from_domain:
        for prefix in _DOMAIN_PREFIXES:
            # keep at least 3 characters, so "getty" doesn't become "ty"
            if key.startswith(prefix) and len(key) - len(prefix) >= 3:
                key = key[len(prefix):]
                break

    return _ALIASES.get(key, key)


def display_name(name: str) -> str:
    """The name without link markers, for showing to people."""
    return re.sub(r"\s+", " ", _LINK_MARKER.sub(" ", name)).strip()


if __name__ == "__main__":
    tests = {
        "DrinkAG1.com/Tim": "ag1",
        "[https://drinkag1.com/huberman] AG1": "ag1",
        "FromOurPlace.com/Tim": "ourplace",
        "Our Place": "ourplace",
        "hoxhunt.com/securitynow": "hoxhunt",
        "Function": "functionhealth",
        "Function Health": "functionhealth",
        "trustedtech.team/twit": "trustedtechteam",
        "Trusted Tech Team": "trustedtechteam",
        "[https://antithesis.com/dwarkesh] Antithesis": "antithesis",
        "Fly.io": "fly",
        "Coder.com": "coder",
        "Eight Sleep": "eightsleep",
        "Glean": "glean",
    }
    bad = 0
    for name, want in tests.items():
        got = canonical_key(name)
        mark = "ok " if got == want else "BAD"
        bad += got != want
        print(f"{mark} {name!r:48} -> {got}")
    print(f"\n{len(tests) - bad}/{len(tests)} passed")
