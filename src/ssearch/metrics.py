from __future__ import annotations

import math

# Official ESCI Task 1 gains.
GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}


def gain(label: str) -> float:
    return GAINS.get(str(label).strip().upper()[:1], 0.0)


def dcg(gains: list[float]) -> float:
    return sum(rel / math.log2(idx + 2) for idx, rel in enumerate(gains))


def ndcg_at_k(ranked_labels: list[str], ideal_labels: list[str], k: int = 10) -> float:
    ranked = [gain(label) for label in ranked_labels[:k]]
    ideal = sorted((gain(label) for label in ideal_labels), reverse=True)[:k]
    denom = dcg(ideal)
    if denom <= 0:
        return 0.0
    return dcg(ranked) / denom


def ndcg(ranked_labels: list[str], ideal_labels: list[str]) -> float:
    k = max(len(ranked_labels), len(ideal_labels), 1)
    return ndcg_at_k(ranked_labels, ideal_labels, k=k)


def mrr(ranked_labels: list[str], positive: str = "E") -> float:
    for idx, label in enumerate(ranked_labels, start=1):
        if str(label).strip().upper()[:1] == positive:
            return 1.0 / idx
    return 0.0


def recall_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int = 10) -> float:
    if not relevant_ids:
        return 0.0
    hit = sum(1 for item in ranked_ids[:k] if item in relevant_ids)
    return hit / len(relevant_ids)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
