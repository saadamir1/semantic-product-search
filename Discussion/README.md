# Discussion

## 22 Dec 2026

- README had invented typical scores. Replaced with saved notebook MAP / NDCG.
- Recall@k in that same output is near zero. Keep that limit visible.

## 23 Dec 2026

- README-only was not enough. Added a package, tests, ESCI sample seed, and a ranking eval CLI.
- Last local run on 60 US test queries: MiniLM nDCG@10 0.7258, hybrid+rerank 0.7278. BM25 was 0.7048.
- Hybrid RRF did not beat MiniLM alone on this sample. Keep that visible.
- Fine-tuned MiniLM-L6 CE on ESCI train. Full US test, 8,956 queries: BM25 nDCG 0.8166, MiniLM 0.8287, hybrid 0.8295, hybrid+CE 0.8397.
- Judged-list ranking is not Amazon full-catalog nDCG. Keep that limit visible.

## 24 Dec 2026

- Full US test eval already matches the RAG bar: real split, ablation table, honest task limit.
- README now has a Why this shape section. No new train. Full-catalog search stays out of scope.
- Added a local Flask page that compares BM25, MiniLM, hybrid RRF, and hybrid+CE on the sample catalog, with stage latency.
- Set aside full-catalog Amazon search, SPLADE, and a hosted demo.
- Demo restyled as a catalog ranking console: navy bar, amber Search, numbered lanes. Same four stages.
