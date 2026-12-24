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

## 23 Dec 2026 — full test + fine-tune

- CUDA torch in `D:\MYAPPS\uni-portfolio\.venv`. Caches on D:.
- Built `data/raw/esci_us_test.jsonl`: 8,956 queries, 181,701 judgments.
- Built `data/raw/esci_us_train_4000.jsonl`.
- `python -m ssearch.cli train --n-queries 4000 --max-pairs 80000 --epochs 1 --batch-size 16`: 79,589 pairs, CUDA, MSE 0.6593.
- `python -m ssearch.cli eval --split test --rerank --score-all --finetuned`: BM25 nDCG 0.8166, MiniLM 0.8287, hybrid 0.8295, hybrid+CE 0.8397.
- `pytest -q`: 7 passed.
- Fine-tuned weights stay in `models/esci-minilm-ce` (~91 MB). Not committed.

## 24 Dec 2026

- README Why this shape added. No retrain.
- `pytest -q` after the README polish.

## 24 Dec 2026 — Flask compare demo

- Added `app.py` and `templates/index.html`. Port 5002.
- Flask added to `requirements.txt`.
- No retrain. Full-test scores unchanged.
- `pytest -q`: 8 passed.

## 24 Dec 2026 — ranking console UI

- Restyled `templates/index.html` as a catalog ranking console.
- Flask `debug=False`, so restart port 5002 after the template change.
