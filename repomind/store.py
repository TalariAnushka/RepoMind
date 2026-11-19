"""
Vector store: turns chunks into embeddings and finds the most similar ones.

- Embeddings are made locally with fastembed (free, no API key, runs on CPU).
- ChromaDB stores them on disk, one collection per repository.
"""

import re
import time
from typing import Callable

import chromadb

from . import config
from .chunking import Chunk
from .github import RepoSnapshot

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
    def __init__(self, embedder, path: str = config.CHROMA_DIR):
        self.embedder = embedder
        self.client = chromadb.PersistentClient(path=path)

    # ---------- indexing ----------
    def index(self, snapshot: RepoSnapshot, chunks: list[Chunk],
              on_progress: Callable[[float], None] | None = None) -> str:
        name = collection_name(snapshot.owner, snapshot.name)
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

    def search(self, name: str, question: str, k: int = config.TOP_K) -> list[tuple[Chunk, float]]:
        """Return the k chunks most similar in meaning to the question, with similarity scores."""
        collection = self.client.get_collection(name)
        result = collection.query(
            query_embeddings=[self.embedder.embed_query(question)],
            n_results=min(k, collection.count()),
        )
        hits = []
        for text, meta, distance in zip(result["documents"][0], result["metadatas"][0],
                                        result["distances"][0]):
            chunk = Chunk(meta["path"], meta["language"], meta["start_line"], meta["end_line"],
                          meta["kind"], meta["symbol"], text)
            hits.append((chunk, 1 - distance))     # cosine distance -> similarity
        return hits


def chunk_repo(snapshot: RepoSnapshot) -> list[Chunk]:
    from .chunking import chunk_file

    return [chunk for file in snapshot.files for chunk in chunk_file(file)]

