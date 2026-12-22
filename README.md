# Semantic Product Search

BERT-style query–product ranking on the Amazon Shopping Queries (ESCI) dataset.

The saved notebook run is the source of the numbers below. This README does not invent a second score.

## Result

From `semantic-product-search.ipynb` evaluation output:

| Metric | Saved value |
|---|---|
| MAP | 0.8394 |
| NDCG@5 | 0.9101 |
| NDCG@10 | 0.9060 |
| Precision@5 | 0.8000 |
| Recall@10 | 0.0067 |

NDCG and MAP are the ranking scores. The notebook Recall@k values are near zero, so this run should not be described as high-recall retrieval.

## What it does

1. Load ESCI query–product pairs.
2. Clean text with NLTK.
3. Encode query and product with BERT or DistilBERT.
4. Score relevance and rank products for a query.
5. Report MAP, NDCG@k, Precision@k, and Recall@k.

Labels in the notebook: E 1.0, S 0.7, C 0.3, I 0.0.

## Run

```powershell
git clone https://github.com/saadamir1/semantic-product-search.git
cd semantic-product-search
pip install -r requirements.txt
```

Open `semantic-product-search.ipynb` and run the cells in order. Dataset download happens in the notebook.

## Limits

- Scores above are from the saved notebook outputs, not a fresh retrain on this machine.
- Recall@k in that output is very low. Ranking metrics and candidate recall are different jobs.
- Gradio demo code is in the notebook. There is no hosted demo link.

## License

MIT.
