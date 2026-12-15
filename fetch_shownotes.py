"""Step 0: pull episode show notes from a public podcast RSS feed into .txt files.

Stdlib only. One file per episode: title + cleaned description.

Run:
    python fetch_shownotes.py <feed_url> --limit 20 --out data/raw
    python fetch_shownotes.py --feeds data/feeds.txt --limit 2 --out data/gold
"""
import argparse
import re
import urllib.request
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path

UA = "podcast-ad-intel/0.1 (learning project)"
CONTENT_NS = "{http://purl.org/rss/1.0/modules/content/}encoded"


class _TextOnly(HTMLParser):
    """Turn HTML show notes into plain text, keeping line breaks for block tags."""

    BLOCK = {"p", "br", "li", "div", "h1", "h2", "h3", "h4", "tr"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self.BLOCK:
            self.parts.append("\n")
        if tag == "a":  # keep link targets: sponsor URLs often live only in href
            href = dict(attrs).get("href")
            if href:
                self.parts.append(f" [{href}] ")

    def handle_data(self, data):
        self.parts.append(data)


def html_to_text(html: str) -> str:
    p = _TextOnly()
    p.feed(html)
    text = "".join(p.parts)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def slug(s: str, n: int = 60) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:n]


def fetch_feed(feed_url: str, limit: int, out: Path) -> int:
    """Save the newest `limit` episodes of one feed. Returns how many were written."""
    req = urllib.request.Request(feed_url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        root = ET.fromstring(r.read())

    channel = root.find("channel")
    show = slug(channel.findtext("title") or "feed", 30)

    written = 0
    for item in channel.findall("item")[:limit]:
        title = (item.findtext("title") or "").strip()
        # Prefer full HTML notes (content:encoded) over the short description.
        body = item.findtext(CONTENT_NS) or item.findtext("description") or ""
        path = out / f"{show}__{slug(title)}.txt"
        path.write_text(f"Title: {title}\n\n{html_to_text(body)}\n", encoding="utf-8")
        print(f"  {path}")
        written += 1
    return written


def read_feed_list(path: str) -> list[str]:
    """One URL per line; skip blank lines and # comments."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("feed_url", nargs="?", help="one feed URL (or use --feeds)")
    ap.add_argument("--feeds", help="text file with one feed URL per line")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--out", default="data/raw")
    args = ap.parse_args()

    urls = read_feed_list(args.feeds) if args.feeds else [args.feed_url]
    if not urls or urls == [None]:
        raise SystemExit("Give a feed URL or --feeds <file>")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    total, failed = 0, []
    for url in urls:
        print(url)
        try:
            total += fetch_feed(url, args.limit, out)
        except Exception as e:  # one dead feed must not stop the other 25
            print(f"  FAILED: {type(e).__name__}: {e}")
            failed.append(url)

    print(f"\nwrote {total} files from {len(urls) - len(failed)}/{len(urls)} feeds")


if __name__ == "__main__":
    main()
