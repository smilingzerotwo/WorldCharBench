from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List


def topk_accuracy(ranks: Iterable[int], k: int) -> float:
    ranks = list(ranks)
    return sum(rank <= k for rank in ranks) / len(ranks) if ranks else 0.0


def mean_reciprocal_rank(ranks: Iterable[int]) -> float:
    ranks = list(ranks)
    return sum(1.0 / rank for rank in ranks) / len(ranks) if ranks else 0.0


def per_world_accuracy(rows: List[dict]) -> Dict[str, float]:
    counts = defaultdict(int)
    correct = defaultdict(int)
    for row in rows:
        world = row["true_world"]
        counts[world] += 1
        correct[world] += int(row["true_world"] == row["predicted_world"])
    return {world: correct[world] / counts[world] for world in sorted(counts)}


def confusion_matrix(rows: List[dict], labels: List[str]) -> List[List[int]]:
    index = {label: idx for idx, label in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    for row in rows:
        true_idx = index[row["true_world"]]
        pred_idx = index[row["predicted_world"]]
        matrix[true_idx][pred_idx] += 1
    return matrix
