from ssearch.retrieve import BM25Ranker, rrf


def test_bm25_prefers_query_terms():
    products = [
        {"product_id": "a", "text": "wireless bluetooth headphones with mic"},
        {"product_id": "b", "text": "stainless steel water bottle"},
        {"product_id": "c", "text": "usb charging cable"},
    ]
    ranked = BM25Ranker().rank("bluetooth headphones", products)
    assert ranked[0] == "a"


def test_rrf_rewards_agreement():
    fused = rrf([["a", "b", "c"], ["b", "a", "d"]])
    assert fused[0] in {"a", "b"}
    assert set(fused[:2]) == {"a", "b"}
