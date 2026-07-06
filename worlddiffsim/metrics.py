from __future__ import annotations

from typing import Dict, List

import numpy as np


def _is_true(value: object) -> bool:
    return str(value).lower() in {"1", "true", "yes"}


def compute_ranking_metrics(rows: List[Dict[str, object]], topk: List[int] | None = None) -> Dict[str, float]:
    topk = topk or [1, 3, 5]

    known_ranks: List[int] = []
    unknown_gt_total = 0
    unknown_gt_correct = 0
    unknown_flags: List[bool] = []

    for row in rows:
        gt_world = str(row.get("gt_world_id", "") or "")
        is_unknown = _is_true(row.get("is_unknown", False))
        unknown_flags.append(is_unknown)

        if not gt_world:
            continue
        if gt_world == "unknown":
            unknown_gt_total += 1
            pred = str(row.get("pred_world_id", "") or "")
            if is_unknown or pred == "unknown":
                unknown_gt_correct += 1
            continue

        rank_value = row.get("rank_of_gt", "")
        if rank_value in ("", None):
            known_ranks.append(10**9)
        else:
            known_ranks.append(int(rank_value))

    metrics: Dict[str, float] = {
        "num_queries": float(len(rows)),
        "num_evaluated": float(len(known_ranks)),
    }

    if known_ranks:
        ranks = np.asarray(known_ranks, dtype=np.float64)
        metrics["top1_accuracy"] = float(np.mean(ranks <= 1))
        for k in topk:
            metrics[f"top{k}_accuracy"] = float(np.mean(ranks <= int(k)))
        metrics["mrr"] = float(np.mean(1.0 / ranks))
        metrics["mean_rank"] = float(np.mean(ranks))
    else:
        metrics["top1_accuracy"] = 0.0
        for k in topk:
            metrics[f"top{k}_accuracy"] = 0.0
        metrics["mrr"] = 0.0
        metrics["mean_rank"] = 0.0

    metrics["unknown_rate"] = float(np.mean(unknown_flags)) if unknown_flags else 0.0
    if unknown_gt_total:
        metrics["unknown_rejection_accuracy"] = float(unknown_gt_correct / unknown_gt_total)
        metrics["num_unknown_gt"] = float(unknown_gt_total)
    return metrics


def evaluate_ranking(rows: List[Dict[str, object]], topk: List[int] | None = None) -> Dict[str, float]:
    return compute_ranking_metrics(rows, topk=topk)
