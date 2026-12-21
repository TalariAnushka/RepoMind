"""
BM25 keyword search, implemented with the standard library only.

Vector search is good at meaning ("how does login work?") but can miss exact
identifiers (`validate_refresh_token`, `MAX_RETRIES`). BM25 is the classic
keyword ranking function: chunks containing rare query terms score higher,
repeated terms help with diminishing returns, and long chunks are penalised
so they do not win just by containing more words.

No new dependency is needed: tokenising plus a few dictionaries is enough
for the size of corpus RepoMind indexes (thousands of chunks, not millions).
"""

import math
import re
from collections import Counter

# Identifiers and words: validate_refresh_token, Command.invoke, MAX_RETRIES.
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_]*|[0-9]+")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def tokenize(text: str) -> list[str]:
    """
    Split text into search tokens, code-aware.

    Each identifier is kept whole (so an exact search for
    ``validate_refresh_token`` matches strongly) and also split into its
    parts (``validate``, ``refresh``, ``token``), so a plain-English
    question about "refresh tokens" matches it too. CamelCase is split
    the same way: ``RefreshToken`` -> ``refreshtoken``, ``refresh``, ``token``.
    """
    tokens: list[str] = []
    for raw in _TOKEN.findall(text):
        lowered = raw.lower()
        tokens.append(lowered)
        parts = [p for chunk in raw.split("_") for p in _CAMEL.split(chunk) if p]
        for part in parts:
            part = part.lower()
            if part != lowered:
                tokens.append(part)
    return tokens


class BM25Index:
    """In-memory BM25 over a fixed list of documents (the indexed chunks)."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        # k1: how quickly repeated terms stop adding score.
        # b:  how strongly long documents are penalised (0 = not at all).
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(doc) for doc in documents]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.avg_length = (sum(self.doc_lengths) / len(self.doc_lengths)
                           if self.doc_lengths else 0.0)
        self.term_freqs = [Counter(tokens) for tokens in self.doc_tokens]
        doc_freq: Counter = Counter()
        for tokens in self.doc_tokens:
            doc_freq.update(set(tokens))
        n = len(documents)
        # Robertson IDF with +0.5 smoothing, floored at 0 via the log(1 + x)
        # form so very common terms never get a negative weight.
        self.idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5))
            for term, df in doc_freq.items()
        }

    def __len__(self) -> int:
        return len(self.doc_tokens)

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return [(document_index, score)] for the top k, best first.

        Documents sharing no token with the query score 0 and are omitted,
        so an empty result means "no keyword match at all".
        """
        if k <= 0 or not self.doc_tokens or self.avg_length == 0:
            return []
        query_terms = set(tokenize(query))
        if not query_terms:
            return []
        scores: dict[int, float] = {}
        for term in query_terms:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx, freqs in enumerate(self.term_freqs):
                freq = freqs.get(term, 0)
                if not freq:
                    continue
                length_norm = 1 - self.b + self.b * self.doc_lengths[idx] / self.avg_length
                denom = freq + self.k1 * length_norm
                scores[idx] = scores.get(idx, 0.0) + idf * freq * (self.k1 + 1) / denom
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [(idx, score) for idx, score in ranked[:k] if score > 0]
