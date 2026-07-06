from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.evaluate_worldcompat_benchmark import accepted_worlds, load_query_meta, safe_float, summarize
from worlddiffsim.worldcompat_utils import read_csv_utf8, save_json_utf8, write_csv_utf8


def enrich_rows(ranking_csv: str, queries_json: str) -> List[Dict[str, Any]]:
    rows = read_csv_utf8(ranking_csv)
    meta = load_query_meta(queries_json)
    enriched: List[Dict[str, Any]] = []
    for row in rows:
        query = meta.get(row.get("character_id", ""), {})
        enriched.append(
            {
                **row,
                "gt_world_id": row.get("gt_world_id") or query.get("gt_world_id", ""),
                "acceptable_world_ids": row.get("acceptable_world_ids")
                or json.dumps(query.get("acceptable_world_ids", []), ensure_ascii=False),
                "gt_label": query.get("gt_label", row.get("gt_label", "")),
                "mismatch_type": query.get("mismatch_type", row.get("mismatch_type", "")),
            }
        )
    return enriched


def apply_threshold(rows: List[Dict[str, Any]], threshold: float) -> List[Dict[str, Any]]:
    adjusted: List[Dict[str, Any]] = []
    for row in rows:
        next_row = dict(row)
        top1_world_id = str(row.get("top1_world_id", ""))
        top1_score = safe_float(row.get("top1_score"))
        if top1_score < threshold:
            next_row["pred_world_id"] = "unknown"
            next_row["is_unknown"] = "1"
            next_row["unknown_reason"] = "score_below_threshold"
        else:
            next_row["pred_world_id"] = top1_world_id
            next_row["is_unknown"] = "0"
            next_row["unknown_reason"] = ""
        adjusted.append(next_row)
    return adjusted


def overall_decision_accuracy(rows: List[Dict[str, Any]]) -> float | None:
    if not rows:
        return None
    hits = 0
    for row in rows:
        accepted = set(accepted_worlds(row))
        pred = row.get("pred_world_id", "")
        is_unknown_gt = row.get("gt_label") == "unknown" or row.get("gt_world_id") == "unknown" or "unknown" in accepted
        if is_unknown_gt:
            hits += 1 if pred == "unknown" or row.get("is_unknown") == "1" else 0
        else:
            hits += 1 if pred in accepted else 0
    return hits / len(rows)


def threshold_values(start: float, stop: float, step: float) -> List[float]:
    if step <= 0:
        raise ValueError("--step must be positive")
    values: List[float] = []
    current = start
    while current <= stop + 1e-12:
        values.append(round(current, 10))
        current += step
    return values


def run(args: argparse.Namespace) -> None:
    base_rows = enrich_rows(args.ranking_csv, args.queries_json)
    summaries: List[Dict[str, Any]] = []
    for threshold in threshold_values(args.start, args.stop, args.step):
        adjusted = apply_threshold(base_rows, threshold)
        summary = summarize(adjusted)
        summary["threshold"] = threshold
        summary["overall_decision_accuracy"] = overall_decision_accuracy(adjusted)
        summaries.append(summary)

    csv_rows = [
        {
            "threshold": row.get("threshold"),
            "top1_accuracy": row.get("top1_accuracy"),
            "top3_accuracy": row.get("top3_accuracy"),
            "top5_accuracy": row.get("top5_accuracy"),
            "mrr": row.get("mrr"),
            "unknown_rejection_accuracy": row.get("unknown_rejection_accuracy"),
            "false_acceptance_rate": row.get("false_acceptance_rate"),
            "overall_decision_accuracy": row.get("overall_decision_accuracy"),
            "auroc": row.get("auroc"),
        }
        for row in summaries
    ]
    fieldnames = list(csv_rows[0].keys()) if csv_rows else []
    if args.output_csv:
        write_csv_utf8(args.output_csv, csv_rows, fieldnames)
    if args.output_json:
        save_json_utf8(
            args.output_json,
            {
                "ranking_csv": args.ranking_csv,
                "queries_json": args.queries_json,
                "start": args.start,
                "stop": args.stop,
                "step": args.step,
                "summaries": summaries,
            },
        )
    print(json.dumps(csv_rows, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze unknown-threshold sensitivity for a ranking output.")
    parser.add_argument("--ranking_csv", required=True)
    parser.add_argument("--queries_json", required=True)
    parser.add_argument("--output_csv", default="")
    parser.add_argument("--output_json", default="")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--stop", type=float, default=1.0)
    parser.add_argument("--step", type=float, default=0.05)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
