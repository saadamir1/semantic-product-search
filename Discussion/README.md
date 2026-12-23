# Discussion

## 22 Dec 2026

- README had invented typical scores. Replaced with saved notebook MAP / NDCG.
- Recall@k in that same output is near zero. Keep that limit visible.

## 23 Dec 2026

- README-only was not enough. Added a package, tests, ESCI sample seed, and a ranking eval CLI.
- Last local run on 60 US test queries: MiniLM nDCG@10 0.7258, hybrid+rerank 0.7278. BM25 was 0.7048.
- Hybrid RRF did not beat MiniLM alone on this sample. Keep that visible.
