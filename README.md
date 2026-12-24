# Semantic Product Search

Hybrid ranking on the Amazon Shopping Queries (ESCI) dataset.

Last year: BM25, MiniLM, reciprocal rank fusion, and an MS MARCO MiniLM cross-encoder.

This upgrade keeps that stack and adds an ESCI fine-tune of the same MiniLM-L6 cross-encoder, plus a full US test eval.

Notebook scores, the 60-query sample, and the full test run are different measurements. They are not mixed.

## Why this shape

A ranking repo is judged on a real query set and a metric that can fail. This keeps last year's BM25 + MiniLM + RRF stack, then fine-tunes the MiniLM cross-encoder on ESCI pairs.

Kept: BM25, MiniLM, RRF, MiniLM-L6 cross-encoder, ESCI US judged lists.

Set aside: full-catalog Amazon search, a hosted demo, and mixing notebook nDCG with the judged-list run. The local Flask page compares BM25, MiniLM, hybrid RRF, and the fine-tuned cross-encoder on the sample catalog.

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

## Full US test eval

Last local run: 8,956 US test queries, 181,701 judged products, `small_version=1`.

This ranks the judged products for each query. It is not a full-catalog search.

Gains: E=1.0, S=0.1, C=0.01, I=0.0. `ndcg` is full-list nDCG. The reranker scores every judged product.

| System | nDCG | nDCG@10 | MRR | Exact recall@10 |
|---|---|---|---|---|
| BM25 | 0.8166 | 0.6889 | 0.7428 | 0.6601 |
| MiniLM | 0.8287 | 0.7101 | 0.7696 | 0.6745 |
| Hybrid RRF | 0.8295 | 0.7109 | 0.7741 | 0.6782 |
| Hybrid + ESCI MiniLM-L6 CE | 0.8397 | 0.7269 | 0.7938 | 0.6887 |

The fine-tuned cross-encoder is ahead of BM25, MiniLM, and hybrid fusion on this split.

Amazon's published Task 1 English BM25 nDCG of 0.675 is a full-catalog number. Do not compare it to the judged-list scores above.

## 60-query sample

Earlier sample run, off-the-shelf MS MARCO reranker, n=60:

| System | nDCG@10 | MRR | Exact recall@10 |
|---|---|---|---|
| BM25 | 0.7048 | 0.7761 | 0.6394 |
| MiniLM | 0.7258 | 0.7900 | 0.6633 |
| Hybrid RRF | 0.7142 | 0.7657 | 0.6507 |
| Hybrid + rerank | 0.7278 | 0.7685 | 0.6619 |

## What it does

1. Download the ESCI examples parquet and join US product titles.
2. Rank judged products with BM25, MiniLM, hybrid RRF, and optional cross-encoder rerank.
3. Fine-tune `cross-encoder/ms-marco-MiniLM-L-6-v2` on ESCI US train pairs.
4. Score full-list nDCG, nDCG@10, MRR, and exact recall@10.
5. Search the small sample catalog from the CLI or the local Flask page.

## Run

```powershell
git clone https://github.com/saadamir1/semantic-product-search.git
cd semantic-product-search
pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m ssearch.cli seed
python -m ssearch.cli train --n-queries 4000 --max-pairs 80000 --epochs 1
python -m ssearch.cli eval --split test --rerank --score-all --finetuned
python -m ssearch.cli search "1/4 zip pullover women"
python app.py
pytest -q
```

Open `http://127.0.0.1:5002`. Compare mode shows the four ranking stages on the same query. This is the sample catalog, not full Amazon search.

Fine-tune writes `models/esci-minilm-ce`. Full products parquet is about 1.1 GB and is not stored in git. Place it under `data/raw/` or `D:\temp\esci\`.

The original notebook is still `semantic-product-search.ipynb`.

## Limits

- Notebook scores are from the saved Kaggle/BERT run, not a fresh retrain on this machine.
- CLI eval ranks judged products, not the full catalog.
- Fine-tuned weights are trained locally and are not stored in git.
- Flask demo is local only, on the sample catalog.

Sources: [`data/public/SOURCES.md`](data/public/SOURCES.md).

## License

MIT. ESCI data remains Apache 2.0 from Amazon Science.
