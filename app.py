"""Local Flask demo: compare BM25, MiniLM, hybrid RRF, and cross-encoder rerank."""
from __future__ import annotations

import time

from flask import Flask, render_template, request

from ssearch.cli import _rerank_model
from ssearch.data import SAMPLE_PATH, load_sample
from ssearch.retrieve import BM25Ranker, CrossEncoderReranker, MiniLMRanker, rrf

app = Flask(__name__)
EXAMPLES = ("1/4 zip pullover women", "2x4 rug", "49ers hats for men")
MODES = ("compare", "bm25", "minilm", "hybrid", "hybrid_ce")

_CATALOG: list[dict] | None = None
_BM25: BM25Ranker | None = None
_DENSE: MiniLMRanker | None = None
_CE: CrossEncoderReranker | None = None
_CACHE: dict = {}


def catalog() -> list[dict]:
    global _CATALOG
    if _CATALOG is None:
        seen = set()
        items = []
        for row in load_sample():
            for item in row["products"]:
                if item["product_id"] not in seen:
                    seen.add(item["product_id"])
                    items.append(item)
        _CATALOG = items
    return _CATALOG


def rankers():
    global _BM25, _DENSE, _CE
    if _BM25 is None:
        _BM25 = BM25Ranker()
    if _DENSE is None:
        _DENSE = MiniLMRanker()
    if _CE is None:
        _CE = CrossEncoderReranker(_rerank_model())
    return _BM25, _DENSE, _CE


def _take(ids: list[str], by_id: dict, k: int = 5) -> list[dict]:
    rows = []
    for rank, pid in enumerate(ids[:k], start=1):
        item = by_id.get(pid)
        if item:
            rows.append({"rank": rank, "product_id": pid, "title": item["title"]})
    return rows


def run_search(query: str, mode: str) -> dict:
    products = catalog()
    by_id = {item["product_id"]: item for item in products}
    bm25, dense, ce = rankers()
    timings = {}
    t0 = time.perf_counter()
    bm25_ids = bm25.rank(query, products)
    timings["bm25"] = round((time.perf_counter() - t0) * 1000)
    t0 = time.perf_counter()
    dense_ids = dense.rank(query, products, _CACHE)
    timings["minilm"] = round((time.perf_counter() - t0) * 1000)
    t0 = time.perf_counter()
    hybrid_ids = rrf([bm25_ids, dense_ids])
    rrf_ms = round((time.perf_counter() - t0) * 1000)
    timings["hybrid"] = timings["bm25"] + timings["minilm"] + rrf_ms
    t0 = time.perf_counter()
    ce_ids = ce.rerank(query, products, hybrid_ids, k=5, score_all=False)
    timings["hybrid_ce"] = timings["hybrid"] + round((time.perf_counter() - t0) * 1000)
    lanes = {
        "bm25": _take(bm25_ids, by_id),
        "minilm": _take(dense_ids, by_id),
        "hybrid": _take(hybrid_ids, by_id),
        "hybrid_ce": _take(ce_ids, by_id),
    }
    if mode == "compare":
        shown = lanes
    else:
        shown = {mode: lanes[mode]}
    return {"query": query, "mode": mode, "lanes": shown, "timings": timings, "n_catalog": len(products)}


@app.route("/")
def home():
    query = (request.args.get("q") or "").strip()
    mode = request.args.get("mode") or "compare"
    if mode not in MODES:
        mode = "compare"
    result = None
    error = None
    if query:
        try:
            result = run_search(query, mode)
        except FileNotFoundError:
            error = f"Sample catalog missing: {SAMPLE_PATH}"
        except Exception as exc:
            error = str(exc)
    return render_template(
        "index.html",
        query=query,
        mode=mode,
        examples=EXAMPLES,
        result=result,
        error=error,
        catalog_ready=SAMPLE_PATH.exists(),
    )


if __name__ == "__main__":
    app.run(debug=False, port=5002, use_reloader=False)
