from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
from rank_bm25 import BM25Okapi

from ssearch.local_model import resolve_model

TOKEN = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in TOKEN.findall(text or "")]


def rrf(rank_lists: list[list[str]], k: int = 60) -> list[str]:
    scores: dict[str, float] = defaultdict(float)
    for ranks in rank_lists:
        for rank, item in enumerate(ranks, start=1):
            scores[item] += 1.0 / (k + rank)
    return [item for item, _ in sorted(scores.items(), key=lambda pair: pair[1], reverse=True)]


class BM25Ranker:
    def rank(self, query: str, products: list[dict]) -> list[str]:
        corpus = [tokenize(item["text"]) for item in products]
        if not corpus:
            return []
        model = BM25Okapi(corpus)
        scores = model.get_scores(tokenize(query))
        order = np.argsort(-np.asarray(scores))
        return [products[int(i)]["product_id"] for i in order]


class MiniLMRanker:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(resolve_model(model_name))

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False, batch_size=64)
        return np.asarray(vectors, dtype=np.float32)

    def rank(self, query: str, products: list[dict], cache: dict[str, np.ndarray] | None = None) -> list[str]:
        if not products:
            return []
        query_vec = self.encode([query])[0]
        missing = [item for item in products if cache is None or item["product_id"] not in cache]
        if missing:
            vectors = self.encode([item["text"] for item in missing])
            if cache is not None:
                for item, vec in zip(missing, vectors):
                    cache[item["product_id"]] = vec
        matrix = []
        for item in products:
            if cache is not None:
                matrix.append(cache[item["product_id"]])
            else:
                matrix.append(self.encode([item["text"]])[0])
        scores = np.vstack(matrix) @ query_vec
        order = np.argsort(-scores)
        return [products[int(i)]["product_id"] for i in order]


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.model = CrossEncoder(resolve_model(model_name))

    def rerank(
        self,
        query: str,
        products: list[dict],
        candidate_ids: list[str],
        k: int = 10,
        score_all: bool = False,
    ) -> list[str]:
        by_id = {item["product_id"]: item for item in products}
        pool = candidate_ids if score_all else candidate_ids[: max(k * 3, k)]
        chosen = [pid for pid in pool if pid in by_id]
        if not chosen:
            return candidate_ids
        pairs = [(query, by_id[pid]["text"]) for pid in chosen]
        scores = self.model.predict(pairs, batch_size=32, show_progress_bar=False)
        order = np.argsort(-np.asarray(scores))
        reranked = [chosen[int(i)] for i in order]
        rest = [pid for pid in candidate_ids if pid not in set(reranked)]
        return reranked + rest
