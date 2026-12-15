# Gold set labeling rules

`labels.csv` = the answer key. One row per episode file in this folder.

| Column | What to write |
|---|---|
| `file` | already filled in, don't change |
| `sponsors` | real sponsors separated by `;` e.g. `AG1;Eight Sleep;LMNT` · write `NONE` if there are none · leave empty = not labeled yet |
| `notes` | optional: anything you were unsure about |

## Counts as a sponsor
A third-party brand presented as paid promotion:
- "sponsored by", "brought to you by", "thanks to our sponsors",
  "support for this show comes from", "our partners"
- a brand offer with a promo code or a vanity link (e.g. `drinkLMNT.com/lex`)

- a third-party brand under "host's stuff / recommendations" that has a
  listener offer or show-specific link (`somewhere.com/mfm`, "$500 off for
  MFM listeners") or an ad-style legal disclaimer → disguised ad, counts
  (added 2026-12-15 after the My First Million file)
- BUT "show's own stuff" always wins: Hampton has a `/mfm` link and is still
  not a sponsor, because it is the host's own company

## Does NOT count
- the show's own stuff: newsletter, Patreon, merch, courses, its own products
- other podcasts being cross-promoted
- the guest's book, company or links
- brands that are just the topic (Acquired's LEGO episode → LEGO is not a sponsor)
- hosting boilerplate: "megaphone.fm/adchoices", "Hosted by Acast", etc.

## How to write names
Short brand name as written: `AG1`, not `AG1 by Athletic Greens`.
Case and spacing don't matter; the eval script normalizes them.

## Unsure?
Make your best call, and explain it in `notes`. Ambiguous cases are useful:
they become the "hard examples" we discuss in interviews.
