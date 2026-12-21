"""
Hybrid store: turns chunks into embeddings and finds the most relevant ones.

- Embeddings are made locally with fastembed (free, no API key, runs on CPU).
- ChromaDB stores them on disk, one collection per repository.
- Search is hybrid: vector similarity (meaning) and BM25 keyword search
  (exact identifiers) are combined with reciprocal rank fusion. The BM25
  corpus is rebuilt from the documents already stored in Chroma, so no
  extra index file has to be kept in sync.
"""

import re
import time
from typing import Callable

from . import config
from .bm25 import BM25Index
from .chunking import Chunk
from .github import RepoSnapshot
from .retrieval import reciprocal_rank_fusion

BATCH_SIZE = 64


class Embedder:
    """Wraps the local embedding model. Downloaded once, then cached in data/models."""

    def __init__(self, model_name: str = config.EMBED_MODEL):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name, cache_dir=config.MODEL_CACHE_DIR)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self.model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self.model.query_embed(text))).tolist()


def collection_name(owner: str, repo: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9_-]", "-", f"{owner}__{repo}")
    return name[:60].strip("-_") or "repo"


class VectorStore:
    def __init__(self, embedder, path: str = config.CHROMA_DIR, client=None):
        self.embedder = embedder
        if client is None:  # imported lazily so tests can inject a fake client
            import chromadb

            client = chromadb.PersistentClient(path=path)
        self.client = client
        # collection name -> (chunk count, [(chroma id, Chunk)], BM25Index)
        self._bm25_cache: dict[str, tuple[int, list, BM25Index]] = {}

    # ---------- indexing ----------
    def index(self, snapshot: RepoSnapshot, chunks: list[Chunk],
              on_progress: Callable[[float], None] | None = None) -> str:
        name = collection_name(snapshot.owner, snapshot.name)
        self._bm25_cache.pop(name, None)  # corpus is about to change
        if name in self.list_names():
            self.client.delete_collection(name)       # re-index from scratch
        collection = self.client.create_collection(
            name=name,
            embedding_function=None,                   # we provide our own embeddings
            metadata={
                "hnsw:space": "cosine",
                "repo": snapshot.full_name,
                "commit": snapshot.commit,
                "files": len(snapshot.files),
                "chunks": len(chunks),
                "indexed_at": time.strftime("%Y-%m-%d %H:%M"),
            },
        )
        for i in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[i:i + BATCH_SIZE]
            collection.add(
                ids=[f"{c.id}#{i + n}" for n, c in enumerate(batch)],
                embeddings=self.embedder.embed_documents([c.embedding_text() for c in batch]),
                documents=[c.text for c in batch],
                metadatas=[{
                    "path": c.path, "language": c.language, "kind": c.kind,
                    "symbol": c.symbol, "start_line": c.start_line, "end_line": c.end_line,
                } for c in batch],
            )
            if on_progress:
                on_progress(min(1.0, (i + len(batch)) / len(chunks)))
        return name

    # ---------- reading ----------
    def list_names(self) -> list[str]:
        return [c.name if hasattr(c, "name") else c for c in self.client.list_collections()]

    def info(self, name: str) -> dict:
        return dict(self.client.get_collection(name).metadata or {})

    def _corpus(self, name: str, collection) -> tuple[list, BM25Index]:
        """All chunks in a collection plus their BM25 index, cached by size.

        The chunk text and metadata already live in Chroma (they are stored
        at index time), so BM25 needs no separate persisted index: it is
        rebuilt from Chroma on first search and reused while the collection
        size is unchanged.
        """
        count = collection.count()
        cached = self._bm25_cache.get(name)
        if cached is not None and cached[0] == count:
            return cached[1], cached[2]
        result = collection.get(include=["documents", "metadatas"])
        entries = []
        for chroma_id, text, meta in zip(result["ids"], result["documents"],
                                         result["metadatas"]):
            chunk = Chunk(meta["path"], meta["language"], meta["start_line"],
                          meta["end_line"], meta["kind"], meta["symbol"], text)
            entries.append((chroma_id, chunk))
        # Index the same header+text used for embeddings, so exact symbol
        # names and file paths are keyword-searchable too.
        index = BM25Index([chunk.embedding_text() for _id, chunk in entries])
        self._bm25_cache[name] = (count, entries, index)
        return entries, index

    def search(self, name: str, question: str, k: int = config.TOP_K) -> list[tuple[Chunk, float]]:
        """Return the k most relevant chunks, with fused retrieval scores.

        Hybrid retrieval: a wider pool is fetched from vector search and
        from BM25 keyword search, then the two rankings are fused with
        reciprocal rank fusion. The returned score is the fused RRF score
        (higher is better; it is a ranking score, not a 0-1 similarity).
        """
        collection = self.client.get_collection(name)
        count = collection.count()
        if k <= 0 or count == 0:
            return []
        pool = min(count, max(k * 4, k))

        entries, bm25 = self._corpus(name, collection)
        by_id = dict(entries)

        vector_ids = collection.query(
            query_embeddings=[self.embedder.embed_query(question)],
            n_results=pool,
        )["ids"][0]
        keyword_ids = [entries[idx][0] for idx, _score in bm25.search(question, pool)]

        fused = reciprocal_rank_fusion([vector_ids, keyword_ids])
        return [(by_id[chroma_id], score) for chroma_id, score in fused[:k]
                if chroma_id in by_id]


def chunk_repo(snapshot: RepoSnapshot) -> list[Chunk]:
    from .chunking import chunk_file

    return [chunk for file in snapshot.files for chunk in chunk_file(file)]

