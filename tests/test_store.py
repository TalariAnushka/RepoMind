"""Store search behaviour, using a fake Chroma client and fake embedder.

No embedding model is downloaded and no network is touched: the fake
collection returns canned vector rankings, and BM25 runs for real over
the fake corpus, so the hybrid fusion is genuinely exercised.
"""

from repomind.store import VectorStore

DOCS = [
    ("id-login", "def login(user, password): check credentials and start a session",
     {"path": "auth.py", "language": "python", "kind": "function",
      "symbol": "login", "start_line": 1, "end_line": 3}),
    ("id-token", "def validate_refresh_token(token): raise TokenExpired if expired",
     {"path": "auth.py", "language": "python", "kind": "function",
      "symbol": "validate_refresh_token", "start_line": 5, "end_line": 8}),
    ("id-cache", "def invalidate_user_cache(user_id): redis.delete(user key)",
     {"path": "cache.py", "language": "python", "kind": "function",
      "symbol": "invalidate_user_cache", "start_line": 1, "end_line": 2}),
]


class FakeCollection:
    def __init__(self, docs, vector_order):
        self.docs = docs
        self.vector_order = vector_order  # ids in fake vector-similarity order
        self.metadata = {"repo": "owner/repo", "commit": "abc123"}

    def count(self):
        return len(self.docs)

    def get(self, include=None):
        return {"ids": [d[0] for d in self.docs],
                "documents": [d[1] for d in self.docs],
                "metadatas": [d[2] for d in self.docs]}

    def query(self, query_embeddings, n_results):
        return {"ids": [self.vector_order[:n_results]]}


class FakeClient:
    def __init__(self, collection):
        self.collection = collection

    def get_collection(self, name):
        return self.collection

    def list_collections(self):
        return []


class FakeEmbedder:
    def embed_query(self, text):
        return [0.0, 1.0]

    def embed_documents(self, texts):
        return [[0.0, 1.0] for _ in texts]


def make_store(vector_order):
    return VectorStore(FakeEmbedder(), client=FakeClient(FakeCollection(DOCS, vector_order)))


def test_exact_identifier_beats_vector_ranking():
    # Vector search alone would put the login chunk first; the exact
    # identifier in the question must pull validate_refresh_token to the top.
    store = make_store(["id-login", "id-cache", "id-token"])
    hits = store.search("repo", "Where is validate_refresh_token defined?", k=2)
    assert hits[0][0].symbol == "validate_refresh_token"
    assert hits[0][1] > hits[1][1] > 0  # fused RRF scores, best first


def test_search_returns_chunks_with_metadata():
    store = make_store(["id-cache", "id-login", "id-token"])
    hits = store.search("repo", "clear the user cache", k=1)
    chunk, _score = hits[0]
    assert (chunk.path, chunk.symbol) == ("cache.py", "invalidate_user_cache")


def test_empty_collection_returns_no_hits():
    store = VectorStore(FakeEmbedder(), client=FakeClient(FakeCollection([], [])))
    assert store.search("repo", "anything", k=5) == []
