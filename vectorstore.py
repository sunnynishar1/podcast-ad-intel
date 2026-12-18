"""Step 8: the vector store for RAG. Chunk episodes -> embed -> store in Qdrant.

    python vectorstore.py index                      # (re)index data/gold, safe to re-run
    python vectorstore.py search "AI safety risks"   # show the closest chunks

Qdrant runs in Docker (port 6333). Embeddings run locally on CPU (fastembed):
free, no quota, and the text never leaves this machine.
"""
import argparse
import os
import re
import uuid
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

load_dotenv()

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
COLLECTION = "episode_chunks"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # small English model, 384 numbers per text
DIM = 384
CHUNK_WORDS = 150    # about 800-1000 characters
OVERLAP_WORDS = 30   # each chunk repeats the last 30 words of the previous one

_LINK_MARKER = re.compile(r"\[https?://[^\]]*\]")  # our scraper's [https://...] markers


def chunk_text(text: str) -> list[str]:
    """Split text into overlapping windows of words.

    Overlap: a sentence cut at a chunk border still appears whole in one of
    the two chunks, so its meaning isn't lost.
    """
    words = _LINK_MARKER.sub("", text).split()
    step = CHUNK_WORDS - OVERLAP_WORDS            # 120: where the next chunk starts
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + CHUNK_WORDS]))
        if start + CHUNK_WORDS >= len(words):     # this chunk reached the end
            break
    return chunks


@lru_cache(maxsize=1)  # load the model once per process, not once per call
def embedder() -> TextEmbedding:
    return TextEmbedding(EMBED_MODEL)


def client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL)


def point_id(stem: str, i: int) -> str:
    # Same episode + same chunk number -> same id, every run. Re-indexing
    # overwrites the old point instead of adding a duplicate (idempotent).
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{stem}#{i}"))


def index(data_dir: str = "data/gold") -> None:
    qc = client()
    if not qc.collection_exists(COLLECTION):
        qc.create_collection(
            COLLECTION,
            vectors_config=VectorParams(size=DIM, distance=Distance.COSINE),
        )

    n_points = 0
    files = sorted(Path(data_dir).glob("*.txt"))
    for f in files:
        text = f.read_text(encoding="utf-8")
        title = text.splitlines()[0].removeprefix("Title:").strip()
        chunks = chunk_text(text)
        # passage_embed vs query_embed: bge models are trained with a short
        # prefix on QUESTIONS only; fastembed adds the right one for each side.
        vectors = list(embedder().passage_embed(chunks))
        points = [
            PointStruct(
                id=point_id(f.stem, i),
                vector=vec.tolist(),
                payload={"show": f.stem.split("__")[0], "stem": f.stem,
                         "title": title, "chunk": i, "text": chunk},
            )
            for i, (chunk, vec) in enumerate(zip(chunks, vectors))
        ]
        qc.upsert(COLLECTION, points=points)
        n_points += len(points)

    print(f"indexed {len(files)} episodes -> {n_points} chunks in '{COLLECTION}'")


def search(question: str, k: int = 5, show: str | None = None) -> list[dict]:
    """Return the k chunks closest in meaning to the question (best first)."""
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    qvec = next(iter(embedder().query_embed(question))).tolist()
    flt = None
    if show:  # optional: only search inside one show (payload filter)
        flt = Filter(must=[FieldCondition(key="show", match=MatchValue(value=show))])
    hits = client().query_points(COLLECTION, query=qvec, limit=k,
                                 query_filter=flt, with_payload=True).points
    return [{"score": round(h.score, 3), **h.payload} for h in hits]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["index", "search"])
    ap.add_argument("question", nargs="?")
    ap.add_argument("--data", default="data/gold")
    ap.add_argument("-k", type=int, default=5)
    args = ap.parse_args()

    if args.command == "index":
        index(args.data)
    else:
        if not args.question:
            raise SystemExit('usage: python vectorstore.py search "your question"')
        for h in search(args.question, args.k):
            print(f"{h['score']}  {h['stem']}  (chunk {h['chunk']})")
            print(f"      {h['text'][:160]}...")


if __name__ == "__main__":
    main()
