from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from worlddiffsim.worldcompat_utils import load_queries, read_csv_utf8, save_json_utf8


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def load_query_meta(path: str) -> Dict[str, Dict[str, Any]]:
    return {row["character_id"]: row for row in load_queries(path)}


def accepted_worlds(row: Dict[str, Any]) -> List[str]:
    gt_world_id = str(row.get("gt_world_id", ""))
    raw = row.get("acceptable_world_ids", "")
    ids: List[str] = []
    if isinstance(raw, list):
        ids = [str(item) for item in raw if str(item)]
    elif isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                ids = [str(item) for item in parsed if str(item)]
        except json.JSONDecodeError:
            ids = [part.strip() for part in raw.split(";") if part.strip()]
    if gt_world_id and gt_world_id not in ids:
        ids.insert(0, gt_world_id)
    return ids


def is_known_eval_row(row: Dict[str, Any]) -> bool:
    accepted = accepted_worlds(row)
    return bool(accepted) and "unknown" not in accepted


def accuracy(rows: List[Dict[str, Any]]) -> float | None:
    eval_rows = [row for row in rows if is_known_eval_row(row)]
    if not eval_rows:
        return None
    return sum(1 for row in eval_rows if row.get("pred_world_id") in set(accepted_worlds(row))) / len(eval_rows)


def topk_accuracy(rows: List[Dict[str, Any]], k: int) -> float | None:
    eval_rows = [row for row in rows if is_known_eval_row(row)]
    if not eval_rows:
        return None
    hits = 0
    for row in eval_rows:
        ranking = parse_ranking(row.get("ranking_json", ""))
        topk = {item.get("world_id") for item in ranking[:k]}
        if set(accepted_worlds(row)) & topk:
            hits += 1
    return hits / len(eval_rows)


def parse_ranking(value: str) -> List[Dict[str, Any]]:
    try:
        parsed = json.loads(value) if value else []
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []


def compute_auroc(labels: List[int], scores: List[float]) -> float | None:
    positives = [(score, label) for score, label in zip(scores, labels) if label == 1]
    negatives = [(score, label) for score, label in zip(scores, labels) if label == 0]
    if not positives or not negatives:
        return None
    wins = 0.0
    total = 0
    for pscore, _ in positives:
        for nscore, _ in negatives:
            total += 1
            if pscore > nscore:
                wins += 1.0
            elif pscore == nscore:
                wins += 0.5
    return wins / total if total else None


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    eval_rows = [row for row in rows if is_known_eval_row(row)]
    ranks = [int(row["rank_of_gt"]) for row in eval_rows if str(row.get("rank_of_gt", "")).isdigit() and int(row["rank_of_gt"]) > 0]
    margins = [safe_float(row.get("margin")) for row in rows if str(row.get("margin", "")) != ""]

    unknown_rows = [row for row in rows if row.get("gt_label") == "unknown" or row.get("gt_world_id") == "unknown"]
    known_rows = [row for row in rows if row not in unknown_rows]
    unknown_rejection_accuracy = None
    if unknown_rows:
        unknown_rejection_accuracy = sum(1 for row in unknown_rows if row.get("pred_world_id") == "unknown" or row.get("is_unknown") == "1") / len(unknown_rows)
    false_acceptance_rate = None
    if unknown_rows:
        false_acceptance_rate = sum(1 for row in unknown_rows if row.get("pred_world_id") != "unknown" and row.get("is_unknown") != "1") / len(unknown_rows)

    labels: List[int] = []
    scores: List[float] = []
    for row in rows:
        is_positive = 1 if row.get("gt_label", "compatible") in {"compatible", "", "none"} and "unknown" not in accepted_worlds(row) else 0
        labels.append(is_positive)
        scores.append(safe_float(row.get("top1_score")))

    return {
        "num_queries": len(rows),
        "num_eval_queries": len(eval_rows),
        "top1_accuracy": accuracy(rows),
        "top3_accuracy": topk_accuracy(rows, 3),
        "top5_accuracy": topk_accuracy(rows, 5),
        "mrr": (sum(1.0 / rank for rank in ranks) / len(ranks)) if ranks else None,
        "mean_rank": (sum(ranks) / len(ranks)) if ranks else None,
        "mean_margin": (sum(margins) / len(margins)) if margins else None,
        "unknown_rejection_accuracy": unknown_rejection_accuracy,
        "false_acceptance_rate": false_acceptance_rate,
        "auroc": compute_auroc(labels, scores),
        "num_unknown_queries": len(unknown_rows),
        "num_known_queries": len(known_rows),
    }


def f1_for_group(rows: List[Dict[str, Any]], mismatch_type: str) -> Dict[str, Any]:
    tp = fp = fn = 0
    for row in rows:
        actual = row.get("mismatch_type") == mismatch_type
        predicted = row.get("unknown_reason") == mismatch_type or row.get("mismatch_type_pred") == mismatch_type
        if actual and predicted:
            tp += 1
        elif not actual and predicted:
            fp += 1
        elif actual and not predicted:
            fn += 1
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
    return {"precision": precision, "recall": recall, "f1": f1, "support": sum(1 for row in rows if row.get("mismatch_type") == mismatch_type)}


def run(args: argparse.Namespace) -> None:
    rows = read_csv_utf8(args.ranking_csv)
    meta = load_query_meta(args.queries_json)
    enriched: List[Dict[str, Any]] = []
    for row in rows:
        query = meta.get(row.get("character_id", ""), {})
        enriched.append(
            {
                **row,
                "gt_world_id": row.get("gt_world_id") or query.get("gt_world_id", ""),
                "acceptable_world_ids": row.get("acceptable_world_ids") or json.dumps(query.get("acceptable_world_ids", []), ensure_ascii=False),
                "gt_label": query.get("gt_label", row.get("gt_label", "")),
                "mismatch_type": query.get("mismatch_type", row.get("mismatch_type", "")),
            }
        )

    summary = summarize(enriched)
    if args.group_by_mismatch_type:
        grouped: Dict[str, Dict[str, Any]] = {}
        for mismatch_type in sorted({row.get("mismatch_type", "") for row in enriched if row.get("mismatch_type", "")}):
            group_rows = [row for row in enriched if row.get("mismatch_type") == mismatch_type]
            grouped[mismatch_type] = {**summarize(group_rows), **f1_for_group(enriched, mismatch_type)}
        summary["by_mismatch_type"] = grouped
    save_json_utf8(args.output_json, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate world compatibility benchmark rankings.")
    parser.add_argument("--ranking_csv", required=True)
    parser.add_argument("--queries_json", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--group_by_mismatch_type", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
