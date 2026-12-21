"""
Retrieval evaluation harness: Recall@k and MRR over labelled questions.

"Is retrieval good?" should be a number, not a feeling. Each labelled case
names the chunk(s) that *should* be retrieved for a question; the harness
runs a retriever over the cases and reports:

- Recall@k: of the relevant chunks, what fraction appear in the top k?
- MRR (mean reciprocal rank): 1/rank of the first relevant chunk, averaged.
  Rank 1 gives 1.0, rank 2 gives 0.5, missing entirely gives 0.

Run it offline (no Groq key, no embedding-model download) with:

    python -m repomind.evaluation            # fixture in eval/
    python -m repomind.evaluation --k 3 --fixture path/to/fixture.json

Honesty note: the bundled fixture is a small synthetic corpus, and the
"vector" side offline is a deterministic hashing bag-of-words stand-in,
not the real embedding model. The numbers therefore demonstrate the
harness and catch ranking regressions; they are not a claim about
retrieval quality on real repositories. Point the same metrics at a
labelled set from a real repo (with the real embedder) for that.
"""

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from .bm25 import BM25Index, tokenize
from .retrieval import reciprocal_rank_fusion

DEFAULT_FIXTURE = Path(__file__).resolve().parent.parent / "eval" / "retrieval_fixture.json"

Retriever = Callable[[str, int], list[str]]  # (question, k) -> ranked chunk ids


@dataclass
class Case:
    question: str
    relevant: list[str]


@dataclass
class Report:
    k: int
    cases: int
    recall_at_k: float
    mrr: float

    def as_dict(self) -> dict:
        return {"k": self.k, "cases": self.cases,
                "recall_at_k": round(self.recall_at_k, 4), "mrr": round(self.mrr, 4)}


def recall_at_k(ranked: list[str], relevant: Iterable[str], k: int) -> float:
    relevant = set(relevant)
    if not relevant:
        return 0.0
    return len(relevant & set(ranked[:k])) / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: Iterable[str]) -> float:
    relevant = set(relevant)
    for rank, item in enumerate(ranked, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def evaluate(retrieve: Retriever, cases: list[Case], k: int = 5) -> Report:
    if not cases:
        return Report(k=k, cases=0, recall_at_k=0.0, mrr=0.0)
    recalls, ranks = [], []
    for case in cases:
        ranked = retrieve(case.question, k)
        recalls.append(recall_at_k(ranked, case.relevant, k))
        ranks.append(reciprocal_rank(ranked, case.relevant))
    return Report(k=k, cases=len(cases),
                  recall_at_k=sum(recalls) / len(recalls),
                  mrr=sum(ranks) / len(ranks))


# ---------- offline retrievers over a fixture corpus ----------

def _hashing_vector(text: str, dims: int = 256) -> list[float]:
    """Deterministic bag-of-words vector: a stand-in for real embeddings.

    Tokens are hashed into buckets, so texts sharing vocabulary get a high
    cosine similarity. This exercises the hybrid fusion path offline; it
    does not understand meaning the way bge-small does.
    """
    vector = [0.0] * dims
    for token in tokenize(text):
        bucket = int(hashlib.md5(token.encode()).hexdigest(), 16) % dims
        vector[bucket] += 1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


def fixture_retrievers(corpus: list[dict]) -> dict[str, Retriever]:
    """BM25-only, vector-only (hashing stand-in) and hybrid retrievers."""
    ids = [doc["id"] for doc in corpus]
    texts = [doc["text"] for doc in corpus]
    bm25 = BM25Index(texts)
    vectors = [_hashing_vector(text) for text in texts]

    def bm25_retrieve(question: str, k: int) -> list[str]:
        return [ids[idx] for idx, _ in bm25.search(question, k)]

    def vector_retrieve(question: str, k: int) -> list[str]:
        query = _hashing_vector(question)
        scored = sorted(range(len(ids)),
                        key=lambda i: -sum(a * b for a, b in zip(query, vectors[i])))
        return [ids[i] for i in scored[:k]]

    def hybrid_retrieve(question: str, k: int) -> list[str]:
        pool = max(k * 4, k)
        fused = reciprocal_rank_fusion([vector_retrieve(question, pool),
                                        bm25_retrieve(question, pool)])
        return [doc_id for doc_id, _ in fused[:k]]

    return {"bm25": bm25_retrieve, "vector (hashing stand-in)": vector_retrieve,
            "hybrid": hybrid_retrieve}


def load_fixture(path: Path | str = DEFAULT_FIXTURE) -> tuple[list[dict], list[Case]]:
    data = json.loads(Path(path).read_text())
    cases = [Case(question=c["question"], relevant=c["relevant"]) for c in data["cases"]]
    return data["corpus"], cases


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--k", type=int, default=5, help="cut-off for Recall@k (default 5)")
    parser.add_argument("--fixture", default=str(DEFAULT_FIXTURE),
                        help="labelled fixture JSON (default: eval/retrieval_fixture.json)")
    args = parser.parse_args(argv)

    corpus, cases = load_fixture(args.fixture)
    print(f"Fixture: {args.fixture} ({len(corpus)} chunks, {len(cases)} labelled questions)")
    print("Note: synthetic corpus + hashing vector stand-in; see module docstring.\n")
    print(f"{'retriever':<28} {'Recall@' + str(args.k):>9} {'MRR':>7}")
    for name, retrieve in fixture_retrievers(corpus).items():
        report = evaluate(retrieve, cases, k=args.k)
        print(f"{name:<28} {report.recall_at_k:>9.3f} {report.mrr:>7.3f}")


if __name__ == "__main__":
    main()
