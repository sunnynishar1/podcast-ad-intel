"""Chunking and point ids (no Qdrant, no embedding model needed)."""
from vectorstore import chunk_text, point_id


def test_chunks_overlap_by_30_words():
    words = " ".join(f"w{i}" for i in range(300))
    edges = [(c.split()[0], c.split()[-1]) for c in chunk_text(words)]
    assert edges == [("w0", "w149"), ("w120", "w269"), ("w240", "w299")]


def test_short_text_is_one_chunk():
    assert chunk_text("short text only") == ["short text only"]


def test_link_markers_are_removed():
    assert chunk_text("Visit [https://x.com/a] x.com/a now") == ["Visit x.com/a now"]


def test_point_ids_are_stable_and_distinct():
    # same episode + chunk -> same id on every run, so re-indexing overwrites
    assert point_id("show__ep1", 0) == point_id("show__ep1", 0)
    assert point_id("show__ep1", 0) != point_id("show__ep1", 1)
