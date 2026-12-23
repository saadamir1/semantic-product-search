from ssearch.metrics import mrr, ndcg_at_k, recall_at_k


def test_ndcg_perfect_is_one():
    labels = ["E", "S", "I"]
    assert ndcg_at_k(labels, labels, k=3) == 1.0


def test_ndcg_wrong_order_drops():
    ideal = ["E", "S", "I"]
    ranked = ["I", "S", "E"]
    assert ndcg_at_k(ranked, ideal, k=3) < 1.0


def test_mrr_first_exact():
    assert mrr(["S", "E", "I"]) == 0.5
    assert mrr(["I", "S"]) == 0.0


def test_recall_counts_exact_ids():
    assert recall_at_k(["a", "b", "c"], {"b", "d"}, k=2) == 0.5
