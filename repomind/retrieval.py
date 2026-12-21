"""
Combining ranked lists with Reciprocal Rank Fusion (RRF).

Vector similarity (roughly 0..1) and BM25 scores (unbounded) live on
different scales, so adding them directly would let one dominate. RRF
ignores the raw scores and uses only each result's *rank* in each list:

    score(item) = sum over lists of 1 / (RRF_K + rank_in_list)

An item ranked highly by both retrievers beats an item ranked first by
only one. RRF_K = 60 is the value from the original RRF paper and the
common default; it softens the difference between adjacent ranks.
"""

from typing import Hashable, Iterable, TypeVar

RRF_K = 60

T = TypeVar("T", bound=Hashable)


def reciprocal_rank_fusion(rankings: Iterable[list[T]],
                           k: int = RRF_K) -> list[tuple[T, float]]:
    """Fuse ranked lists (best first) into one list of (item, fused_score).

    Items appearing in several lists accumulate score. Ties keep the order
    in which items were first seen, so results are deterministic.
    """
    scores: dict[T, float] = {}
    first_seen: dict[T, int] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            if item not in first_seen:
                first_seen[item] = len(first_seen)
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], first_seen[item[0]]))
