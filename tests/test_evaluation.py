from repomind.evaluation import (Case, evaluate, fixture_retrievers,
                                 load_fixture, recall_at_k, reciprocal_rank)


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c"], ["b"], k=2) == 1.0
    assert recall_at_k(["a", "b", "c"], ["c"], k=2) == 0.0
    assert recall_at_k(["a", "b", "c"], ["b", "c"], k=2) == 0.5
    assert recall_at_k(["a"], [], k=1) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "b"], ["a"]) == 1.0
    assert reciprocal_rank(["a", "b"], ["b"]) == 0.5
    assert reciprocal_rank(["a", "b"], ["z"]) == 0.0


def test_evaluate_averages_over_cases():
    rankings = {"q1": ["a", "b"], "q2": ["x", "y"]}
    report = evaluate(lambda q, k: rankings[q][:k],
                      [Case("q1", ["b"]), Case("q2", ["z"])], k=2)
    assert report.cases == 2
    assert report.recall_at_k == 0.5
    assert report.mrr == 0.25


def test_bundled_fixture_hybrid_finds_labelled_chunks():
    corpus, cases = load_fixture()
    assert corpus and cases
    corpus_ids = {doc["id"] for doc in corpus}
    for case in cases:  # fixture is self-consistent
        assert set(case.relevant) <= corpus_ids
    report = evaluate(fixture_retrievers(corpus)["hybrid"], cases, k=3)
    assert report.recall_at_k == 1.0
    assert report.mrr > 0.5
