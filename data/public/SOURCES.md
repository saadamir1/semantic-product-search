# Sources

Amazon Shopping Queries Dataset (ESCI), KDD Cup 2022.

- Repo: https://github.com/amazon-science/esci-data
- Examples parquet is downloaded by `python -m ssearch.cli seed`.
- Product titles come from the products parquet when present. If that 1.1 GB file is missing, seed reads titles from the public HuggingFace copy `milistu/amazon-esci-data`.
- This repo stores only a small US test sample of judged query–product rows after seed.
- License: Apache 2.0, as published by Amazon Science.

Full US test and train jsonl caches live under `data/raw/` after `eval --split test` or `train`. Do not commit the parquet files or those jsonl caches.
