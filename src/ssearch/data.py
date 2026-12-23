from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PUBLIC_DIR = ROOT / "data" / "public"
SAMPLE_PATH = PUBLIC_DIR / "esci_us_test_sample.jsonl"
TITLE_CACHE = RAW_DIR / "product_titles.json"
TEMP_ESCI = Path(r"D:\temp\esci")
HF_FILTER = "https://datasets-server.huggingface.co/filter"

EXAMPLES_URL = (
    "https://github.com/amazon-science/esci-data/raw/main/"
    "shopping_queries_dataset/shopping_queries_dataset_examples.parquet"
)
PRODUCTS_URL = (
    "https://media.githubusercontent.com/media/amazon-science/esci-data/main/"
    "shopping_queries_dataset/shopping_queries_dataset_products.parquet"
)

EXAMPLES_NAME = "shopping_queries_dataset_examples.parquet"
PRODUCTS_NAME = "shopping_queries_dataset_products.parquet"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def _place_cached(name: str, dest: Path, url: str, min_bytes: int) -> Path | None:
    cached = TEMP_ESCI / name
    if dest.exists() and dest.stat().st_size > min_bytes:
        return dest
    if cached.exists() and cached.stat().st_size > min_bytes:
        dest.write_bytes(cached.read_bytes())
        return dest
    try:
        _download(url, dest)
    except Exception:
        if dest.exists() and dest.stat().st_size > min_bytes:
            return dest
        return None
    return dest if dest.exists() and dest.stat().st_size > min_bytes else None


def ensure_parquet() -> tuple[Path, Path | None]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    examples = RAW_DIR / EXAMPLES_NAME
    products = RAW_DIR / PRODUCTS_NAME
    examples_path = _place_cached(EXAMPLES_NAME, examples, EXAMPLES_URL, 1_000_000)
    if examples_path is None:
        raise FileNotFoundError("ESCI examples parquet is missing")
    # Full products parquet is ~1.1 GB. Use it only when a complete local copy already exists.
    products_path = None
    for candidate in (products, TEMP_ESCI / PRODUCTS_NAME):
        if candidate.exists() and candidate.stat().st_size > 500_000_000:
            if candidate != products:
                products.write_bytes(candidate.read_bytes())
            products_path = products
            break
    return examples_path, products_path


def _hf_get(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": "ssearch-eval/2.0"})
    last_error = None
    for attempt in range(8):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if payload.get("error"):
                last_error = RuntimeError(str(payload["error"]))
                time.sleep(2 + attempt)
                continue
            return payload
        except Exception as exc:
            last_error = exc
            time.sleep(2 + attempt)
    raise RuntimeError(f"HuggingFace datasets server failed: {last_error}")


def fetch_titles(product_ids: list[str]) -> dict[str, dict[str, str]]:
    cache: dict[str, dict[str, str]] = {}
    if TITLE_CACHE.exists():
        cache = json.loads(TITLE_CACHE.read_text(encoding="utf-8"))
    missing = [pid for pid in product_ids if pid not in cache]
    for product_id in missing:
        where = urllib.parse.quote(f"\"product_id\"='{product_id}'", safe="")
        url = (
            f"{HF_FILTER}?dataset=milistu/amazon-esci-data&config=products"
            f"&split=test&where={where}&offset=0&length=5"
        )
        payload = _hf_get(url)
        chosen = None
        for item in payload.get("rows") or []:
            row = item.get("row") or {}
            if str(row.get("product_locale") or "") == "us":
                chosen = row
                break
            if chosen is None:
                chosen = row
        cache[product_id] = {
            "product_title": "" if not chosen else str(chosen.get("product_title") or ""),
            "product_brand": "" if not chosen else str(chosen.get("product_brand") or ""),
            "product_color": "" if not chosen else str(chosen.get("product_color") or ""),
        }
        if len(cache) % 25 == 0:
            TITLE_CACHE.write_text(json.dumps(cache), encoding="utf-8")
            print(f"titles {len(cache)}/{len(product_ids)}", flush=True)
    TITLE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    TITLE_CACHE.write_text(json.dumps(cache), encoding="utf-8")
    return cache


def build_sample(n_queries: int = 60, seed: int = 13) -> Path:
    import pandas as pd

    examples_path, products_path = ensure_parquet()
    examples = pd.read_parquet(examples_path)
    us = examples[
        (examples["product_locale"] == "us")
        & (examples["split"] == "test")
        & (examples["small_version"] == 1)
    ].copy()
    query_ids = (
        us["query_id"].drop_duplicates().sample(n=min(n_queries, us["query_id"].nunique()), random_state=seed)
    )
    judged = us[us["query_id"].isin(set(query_ids))]
    products = None
    if products_path is not None:
        try:
            products = pd.read_parquet(
                products_path,
                columns=["product_id", "product_locale", "product_title", "product_brand", "product_color"],
            )
        except Exception:
            products = None
    if products is not None:
        titles = products[products["product_locale"] == "us"][
            ["product_id", "product_title", "product_brand", "product_color"]
        ]
        merged = judged.merge(titles, on="product_id", how="left")
        title_source = "shopping_queries_dataset_products.parquet"
    else:
        fetched = fetch_titles(sorted({str(pid) for pid in judged["product_id"].tolist()}))
        merged = judged.copy()
        merged["product_title"] = merged["product_id"].map(lambda pid: fetched.get(str(pid), {}).get("product_title", ""))
        merged["product_brand"] = merged["product_id"].map(lambda pid: fetched.get(str(pid), {}).get("product_brand", ""))
        merged["product_color"] = merged["product_id"].map(lambda pid: fetched.get(str(pid), {}).get("product_color", ""))
        title_source = "HuggingFace milistu/amazon-esci-data products test split"
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    with SAMPLE_PATH.open("w", encoding="utf-8") as handle:
        for query_id, group in merged.groupby("query_id", sort=True):
            query = str(group["query"].iloc[0])
            products_out = []
            for row in group.itertuples(index=False):
                title = "" if pd.isna(row.product_title) else str(row.product_title)
                brand = "" if pd.isna(row.product_brand) else str(row.product_brand)
                color = "" if pd.isna(row.product_color) else str(row.product_color)
                text = " ".join(part for part in (title, brand, color) if part).strip()
                products_out.append(
                    {
                        "product_id": str(row.product_id),
                        "label": str(row.esci_label),
                        "title": title,
                        "text": text or title or str(row.product_id),
                    }
                )
            handle.write(
                json.dumps(
                    {"query_id": int(query_id), "query": query, "products": products_out},
                    ensure_ascii=False,
                )
                + "\n"
            )
    meta = {
        "source": "Amazon Shopping Queries ESCI, US locale, test split, small_version=1",
        "n_queries": int(merged["query_id"].nunique()),
        "n_judgments": int(len(merged)),
        "seed": seed,
        "gains": "E=1.0 S=0.1 C=0.01 I=0.0",
        "title_source": title_source,
    }
    (PUBLIC_DIR / "sample_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return SAMPLE_PATH


def load_sample(path: Path | None = None) -> list[dict]:
    target = path or SAMPLE_PATH
    if not target.exists():
        build_sample()
    rows = []
    with target.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def split_cache_path(split: str, n_queries: int | None = None) -> Path:
    if n_queries is None:
        return RAW_DIR / f"esci_us_{split}.jsonl"
    return RAW_DIR / f"esci_us_{split}_{n_queries}.jsonl"


def load_titles() -> dict[str, dict[str, str]]:
    import pandas as pd

    _, products_path = ensure_parquet()
    if products_path is None:
        raise FileNotFoundError(
            "Full ESCI products parquet is required for train/test splits. "
            "Place shopping_queries_dataset_products.parquet under data/raw or D:\\temp\\esci."
        )
    products = pd.read_parquet(
        products_path,
        columns=["product_id", "product_locale", "product_title", "product_brand", "product_color"],
    )
    us = products[products["product_locale"] == "us"]
    out: dict[str, dict[str, str]] = {}
    for row in us.itertuples(index=False):
        title = "" if pd.isna(row.product_title) else str(row.product_title)
        brand = "" if pd.isna(row.product_brand) else str(row.product_brand)
        color = "" if pd.isna(row.product_color) else str(row.product_color)
        text = " ".join(part for part in (title, brand, color) if part).strip()
        out[str(row.product_id)] = {"title": title, "text": text or title}
    return out


def build_split(split: str, n_queries: int | None = None, seed: int = 13) -> Path:
    """Write judged US Task-1 queries with titles. n_queries=None keeps the full split."""
    import pandas as pd

    examples_path, _ = ensure_parquet()
    titles = load_titles()
    examples = pd.read_parquet(examples_path)
    frame = examples[
        (examples["product_locale"] == "us")
        & (examples["small_version"] == 1)
        & (examples["split"] == split)
    ]
    ids = list(dict.fromkeys(frame["query_id"].tolist()))
    if n_queries is not None and n_queries < len(ids):
        rng = np.random.default_rng(seed)
        ids = rng.choice(ids, size=n_queries, replace=False).tolist()
    chosen = set(int(qid) for qid in ids)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = split_cache_path(split, n_queries)
    grouped: dict[int, dict] = {}
    for row in frame.itertuples(index=False):
        query_id = int(row.query_id)
        if query_id not in chosen:
            continue
        product_id = str(row.product_id)
        meta = titles.get(product_id)
        if not meta or not meta["text"]:
            continue
        bucket = grouped.setdefault(
            query_id,
            {"query_id": query_id, "query": str(row.query), "products": []},
        )
        bucket["products"].append(
            {
                "product_id": product_id,
                "label": str(row.esci_label),
                "title": meta["title"],
                "text": meta["text"],
            }
        )
    with path.open("w", encoding="utf-8") as handle:
        for query_id in sorted(grouped):
            if grouped[query_id]["products"]:
                handle.write(json.dumps(grouped[query_id], ensure_ascii=False) + "\n")
    return path


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_split(split: str, n_queries: int | None = None, seed: int = 13) -> list[dict]:
    path = split_cache_path(split, n_queries)
    if not path.exists():
        build_split(split, n_queries=n_queries, seed=seed)
    return load_jsonl(path)
