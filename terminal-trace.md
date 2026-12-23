# Terminal trace

## 22 Dec 2026

- Clone: `D:\MYAPPS\uni-portfolio\semantic-product-search`.
- README now quotes saved MAP 0.8394 and NDCG@10 0.9060.
- Assignment / roll-number header removed from the notebook.

## 23 Dec 2026

- Examples parquet: `data/raw/shopping_queries_dataset_examples.parquet` (51,286,808 bytes).
- Products parquet downloaded to `D:\temp\esci\shopping_queries_dataset_products.parquet` (1,108,857,465 bytes). Not committed.
- `python -m ssearch.cli seed`: 60 queries, 1,227 judgments, 0 empty titles.
- `python -m ssearch.cli eval --rerank`: BM25 nDCG@10 0.7048, MiniLM 0.7258, hybrid 0.7142, hybrid+rerank 0.7278.
- `pytest -q`: 6 passed.
