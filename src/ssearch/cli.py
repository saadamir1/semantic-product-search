from __future__ import annotations

import argparse
import json
from pathlib import Path

from ssearch.data import SAMPLE_PATH, build_sample, load_sample, load_split
from ssearch.metrics import mean, mrr, ndcg, ndcg_at_k, recall_at_k
from ssearch.retrieve import BM25Ranker, CrossEncoderReranker, MiniLMRanker, rrf
from ssearch.train import MODEL_DIR, finetune

ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = ROOT / "eval" / "report.json"
FINETUNED_REPORT = ROOT / "eval" / "report_finetuned.json"


def _labels_for(products: list[dict], ranked_ids: list[str]) -> list[str]:
    by_id = {item["product_id"]: item["label"] for item in products}
    return [by_id.get(pid, "I") for pid in ranked_ids]


def _rerank_model() -> str:
    if MODEL_DIR.exists() and any(MODEL_DIR.glob("*")):
        return str(MODEL_DIR)
    return "cross-encoder/ms-marco-MiniLM-L-6-v2"


def evaluate(
    rows: list[dict] | None = None,
    use_dense: bool = True,
    use_rerank: bool = False,
    score_all: bool = False,
    rerank_model: str | None = None,
    report_path: Path | None = None,
    split_name: str = "sample",
) -> dict:
    rows = rows if rows is not None else load_sample()
    bm25 = BM25Ranker()
    dense = MiniLMRanker() if use_dense else None
    reranker = CrossEncoderReranker(rerank_model or _rerank_model()) if use_rerank else None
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
            ranked["hybrid_rerank"] = reranker.rerank(
                query, products, hybrid_ids, k=10, score_all=score_all
            )
        for name, ids in ranked.items():
            labels = _labels_for(products, ids)
            systems[name].append(
                {
                    "ndcg": ndcg(labels, ideal),
                    "ndcg@10": ndcg_at_k(labels, ideal, 10),
                    "mrr": mrr(labels),
                    "recall@10": recall_at_k(ids, exact_ids, 10),
                }
            )
        done = len(systems["bm25"])
        if done % 250 == 0 or done == len(rows):
            print(f"eval {done}/{len(rows)}", flush=True)

    summary = {
        "split": split_name,
        "n_queries": len(rows),
        "n_judgments": sum(len(row["products"]) for row in rows),
        "task": "ESCI Task 1 ranking over judged products",
        "gains": "E=1.0 S=0.1 C=0.01 I=0.0",
        "rerank_model": (rerank_model or _rerank_model()) if use_rerank else None,
        "score_all_judged": bool(score_all and use_rerank),
        "systems": {},
    }
    for name, items in systems.items():
        if not items:
            continue
        summary["systems"][name] = {
            "ndcg": round(mean([item["ndcg"] for item in items]), 4),
            "ndcg@10": round(mean([item["ndcg@10"] for item in items]), 4),
            "mrr": round(mean([item["mrr"] for item in items]), 4),
            "exact_recall@10": round(mean([item["recall@10"] for item in items]), 4),
        }
    dest = report_path or REPORT_PATH
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def search(query: str, k: int = 5, use_dense: bool = True, use_rerank: bool = False) -> list[dict]:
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
    if use_rerank:
        ranked = CrossEncoderReranker(_rerank_model()).rerank(query, catalog, ranked, k=k, score_all=False)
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
    ev = sub.add_parser("eval", help="Rank judged products with BM25, MiniLM, hybrid RRF, and optional rerank")
    ev.add_argument("--bm25-only", action="store_true")
    ev.add_argument("--rerank", action="store_true")
    ev.add_argument("--score-all", action="store_true", help="Rerank every judged product, not only the hybrid top pool")
    ev.add_argument("--split", choices=["sample", "test"], default="sample")
    ev.add_argument("--n-queries", type=int, default=None, help="Cap test queries. Omit for the full US test split")
    ev.add_argument("--finetuned", action="store_true", help="Use models/esci-minilm-ce when present")
    find = sub.add_parser("search", help="Search the sample catalog")
    find.add_argument("query")
    find.add_argument("--k", type=int, default=5)
    find.add_argument("--bm25-only", action="store_true")
    find.add_argument("--rerank", action="store_true")
    tr = sub.add_parser("train", help="Fine-tune MiniLM cross-encoder on ESCI US train")
    tr.add_argument("--n-queries", type=int, default=4000)
    tr.add_argument("--epochs", type=int, default=1)
    tr.add_argument("--batch-size", type=int, default=16)
    tr.add_argument("--max-pairs", type=int, default=80000)
    args = parser.parse_args(argv)

    if args.cmd == "seed":
        path = build_sample(n_queries=args.n_queries)
        print(json.dumps({"wrote": str(path), "exists": SAMPLE_PATH.exists()}, indent=2))
        return 0
    if args.cmd == "eval":
        if args.split == "test":
            rows = load_split("test", n_queries=args.n_queries)
            split_name = "us_test_full" if args.n_queries is None else f"us_test_{args.n_queries}"
        else:
            rows = load_sample()
            split_name = "sample"
        model = str(MODEL_DIR) if args.finetuned else None
        report = evaluate(
            rows=rows,
            use_dense=not args.bm25_only,
            use_rerank=args.rerank,
            score_all=args.score_all,
            rerank_model=model,
            report_path=FINETUNED_REPORT if args.finetuned else REPORT_PATH,
            split_name=split_name,
        )
        print(json.dumps(report, indent=2))
        return 0
    if args.cmd == "search":
        print(
            json.dumps(
                search(args.query, k=args.k, use_dense=not args.bm25_only, use_rerank=args.rerank),
                indent=2,
            )
        )
        return 0
    if args.cmd == "train":
        print(
            json.dumps(
                finetune(
                    n_queries=args.n_queries,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    max_pairs=args.max_pairs,
                ),
                indent=2,
            )
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
