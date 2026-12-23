# Semantic Product Search

Hybrid ranking on the Amazon Shopping Queries (ESCI) dataset. BM25, MiniLM, reciprocal rank fusion, and an optional MiniLM cross-encoder.

The saved notebook scores and the new CLI scores are different runs. They are not mixed.

## Notebook results

From `semantic-product-search.ipynb` evaluation output:

| Metric | Saved value |
|---|---|
| MAP | 0.8394 |
| NDCG@5 | 0.9101 |
| NDCG@10 | 0.9060 |
| Precision@5 | 0.8000 |
| Recall@10 | 0.0067 |

Those notebook labels used E 1.0, S 0.7, C 0.3, I 0.0. Recall@k in that output is near zero, so it should not be described as high-recall retrieval.

## Measured ranking eval

Last local run: 60 US test queries, 1,227 judged products, ESCI Task 1 gains E=1.0, S=0.1, C=0.01, I=0.0.

This ranks the judged products for each query. It is not a full-catalog search.

| System | nDCG@10 | MRR | Exact recall@10 |
|---|---|---|---|
| BM25 | 0.7048 | 0.7761 | 0.6394 |
| MiniLM | 0.7258 | 0.7900 | 0.6633 |
| Hybrid RRF | 0.7142 | 0.7657 | 0.6507 |
| Hybrid + rerank | 0.7278 | 0.7685 | 0.6619 |

MiniLM is ahead of BM25 on this sample. Hybrid fusion did not beat MiniLM alone. Rerank gave the best nDCG@10.

## What it does

1. Download the ESCI examples parquet and join US product titles.
2. Rank judged products with BM25, MiniLM, hybrid RRF, and optional cross-encoder rerank.
3. Score nDCG@10, MRR, and exact recall@10.
4. Search the small sample catalog from the CLI.

## Run

```powershell
git clone https://github.com/saadamir1/semantic-product-search.git
cd semantic-product-search
pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m ssearch.cli seed
python -m ssearch.cli eval --rerank
python -m ssearch.cli search "1/4 zip pullover women"
pytest -q
```

The original notebook is still `semantic-product-search.ipynb`.

## Limits

- Notebook scores are from the saved Kaggle/BERT run, not a fresh retrain on this machine.
- The CLI eval uses a 60-query US test sample, not the full ESCI test set.
- Full products parquet is about 1.1 GB and is not stored in git.
- No hosted demo.

Sources: [`data/public/SOURCES.md`](data/public/SOURCES.md).

## License

MIT. ESCI data remains Apache 2.0 from Amazon Science.
