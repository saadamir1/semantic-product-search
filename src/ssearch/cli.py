from __future__ import annotations

import argparse
import json
from pathlib import Path

from ssearch.data import SAMPLE_PATH, build_sample, load_sample
from ssearch.metrics import mean, mrr, ndcg_at_k, recall_at_k
from ssearch.retrieve import BM25Ranker, CrossEncoderReranker, MiniLMRanker, rrf

ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = ROOT / "eval" / "report.json"


def _labels_for(products: list[dict], ranked_ids: list[str]) -> list[str]:
    by_id = {item["product_id"]: item["label"] for item in products}
    return [by_id.get(pid, "I") for pid in ranked_ids]


def evaluate(use_dense: bool = True, use_rerank: bool = False) -> dict:
    rows = load_sample()
    bm25 = BM25Ranker()
    dense = MiniLMRanker() if use_dense else None
    reranker = CrossEncoderReranker() if use_rerank else None
    cache: dict = {}
    systems = {"bm25": [], "minilm": [], "hybrid": []}
    if use_rerank:
        systems["hybrid_rerank"] = []

    for row in rows:
        products = row["products"]
        query = row["query"]
        ideal = [item["label"] for item in products]
        exact_ids = {item["product_id"] for item in products if str(item["label"]).upper().startswith("E")}
        bm25_ids = bm25.rank(query, products)
        dense_ids = dense.rank(query, products, cache) if dense else bm25_ids
        hybrid_ids = rrf([bm25_ids, dense_ids])
        ranked = {"bm25": bm25_ids, "minilm": dense_ids, "hybrid": hybrid_ids}
        if reranker:
            ranked["hybrid_rerank"] = reranker.rerank(query, products, hybrid_ids, k=10)
        for name, ids in ranked.items():
            labels = _labels_for(products, ids)
            systems[name].append(
                {
                    "ndcg@10": ndcg_at_k(labels, ideal, 10),
                    "mrr": mrr(labels),
                    "recall@10": recall_at_k(ids, exact_ids, 10),
                }
            )

    summary = {
        "n_queries": len(rows),
        "n_judgments": sum(len(row["products"]) for row in rows),
        "task": "ESCI Task 1 ranking over judged products",
        "gains": "E=1.0 S=0.1 C=0.01 I=0.0",
        "systems": {},
    }
    for name, items in systems.items():
        if not items:
            continue
        summary["systems"][name] = {
            "ndcg@10": round(mean([item["ndcg@10"] for item in items]), 4),
            "mrr": round(mean([item["mrr"] for item in items]), 4),
            "exact_recall@10": round(mean([item["recall@10"] for item in items]), 4),
        }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def search(query: str, k: int = 5, use_dense: bool = True) -> list[dict]:
    rows = load_sample()
    catalog = []
    seen = set()
    for row in rows:
        for item in row["products"]:
            if item["product_id"] not in seen:
                seen.add(item["product_id"])
                catalog.append(item)
    bm25_ids = BM25Ranker().rank(query, catalog)
    if use_dense:
        dense_ids = MiniLMRanker().rank(query, catalog)
        ranked = rrf([bm25_ids, dense_ids])
    else:
        ranked = bm25_ids
    by_id = {item["product_id"]: item for item in catalog}
    return [
        {"product_id": pid, "title": by_id[pid]["title"], "text": by_id[pid]["text"]}
        for pid in ranked[:k]
        if pid in by_id
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ssearch", description="Hybrid ESCI product search")
    sub = parser.add_subparsers(dest="cmd", required=True)
    seed = sub.add_parser("seed", help="Download ESCI parquet and write the US test sample")
    seed.add_argument("--n-queries", type=int, default=60)
    ev = sub.add_parser("eval", help="Rank judged products with BM25, MiniLM, and hybrid RRF")
    ev.add_argument("--bm25-only", action="store_true")
    ev.add_argument("--rerank", action="store_true")
    find = sub.add_parser("search", help="Search the sample catalog")
    find.add_argument("query")
    find.add_argument("--k", type=int, default=5)
    find.add_argument("--bm25-only", action="store_true")
    args = parser.parse_args(argv)

    if args.cmd == "seed":
        path = build_sample(n_queries=args.n_queries)
        print(json.dumps({"wrote": str(path), "exists": SAMPLE_PATH.exists()}, indent=2))
        return 0
    if args.cmd == "eval":
        report = evaluate(use_dense=not args.bm25_only, use_rerank=args.rerank)
        print(json.dumps(report, indent=2))
        return 0
    if args.cmd == "search":
        print(json.dumps(search(args.query, k=args.k, use_dense=not args.bm25_only), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
