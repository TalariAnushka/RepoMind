from repomind.retrieval import reciprocal_rank_fusion


def test_item_ranked_by_both_lists_wins():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d", "a"]])
    assert fused[0][0] == "b"          # rank 2 + rank 1 beats rank 1 + rank 3
    assert {item for item, _ in fused} == {"a", "b", "c", "d"}


def test_scores_follow_rrf_formula():
    fused = dict(reciprocal_rank_fusion([["a", "b"]], k=60))
    assert fused["a"] == 1 / 61
    assert fused["b"] == 1 / 62


def test_single_list_preserves_order():
    fused = reciprocal_rank_fusion([["x", "y", "z"]])
    assert [item for item, _ in fused] == ["x", "y", "z"]


def test_empty_rankings():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []
