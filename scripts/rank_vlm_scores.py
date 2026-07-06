from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from worlddiffsim.worldcompat_utils import load_queries, read_csv_utf8, save_json_utf8, write_csv_utf8


CSV_FIELDS = [
    "character_id",
    "gt_world_id",
    "acceptable_world_ids",
    "pred_world_id",
    "rank_of_gt",
    "top1_world_id",
    "top1_score",
    "top2_world_id",
    "top2_score",
    "margin",
    "is_unknown",
    "unknown_reason",
    "ranking_json",
]


def acceptable_world_ids(query: Dict[str, Any]) -> List[str]:
    values = query.get("acceptable_world_ids")
    ids = [str(value) for value in values if str(value)] if isinstance(values, list) else []
    gt_world_id = str(query.get("gt_world_id", ""))
    if gt_world_id and gt_world_id not in ids:
        ids.insert(0, gt_world_id)
    return ids


def safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def run(args: argparse.Namespace) -> None:
    query_meta = {row["character_id"]: row for row in load_queries(args.queries_json)}
    rows = read_csv_utf8(args.score_csv)
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        character_id = row.get("character_id", "")
        world_id = row.get("world_id", "")
        if not character_id or not world_id:
            continue
        grouped[character_id].append(
            {
                "world_id": world_id,
                "score": safe_float(row.get(args.score_column)),
                "vlm_style_score": safe_float(row.get("vlm_style_score")),
                "semantic_score": safe_float(row.get("semantic_score")),
                "compatible_score": safe_float(row.get("compatible_score")),
                "decomposed_score": safe_float(row.get("decomposed_score")),
                "final_label": row.get("final_label", ""),
            }
        )

    output_rows: List[Dict[str, Any]] = []
    json_rows: List[Dict[str, Any]] = []
    for character_id in sorted(grouped):
        ranking = sorted(grouped[character_id], key=lambda item: float(item["score"]), reverse=True)
        if not ranking:
            continue
        query = query_meta.get(character_id, {})
        gt_world_id = str(query.get("gt_world_id", ""))
        accepted = acceptable_world_ids(query)
        accepted_set = set(accepted)
        top1 = ranking[0]
        top2 = ranking[1] if len(ranking) > 1 else None
        pred_world_id = str(top1["world_id"])
        is_unknown = False
        unknown_reason = ""
        if args.unknown_threshold is not None and float(top1["score"]) < args.unknown_threshold:
            pred_world_id = "unknown"
            is_unknown = True
            unknown_reason = "below_threshold"
        rank_of_gt: Any = ""
        if gt_world_id and gt_world_id != "unknown":
            rank_of_gt = next((idx + 1 for idx, row in enumerate(ranking) if row["world_id"] in accepted_set), -1)
        row = {
            "character_id": character_id,
            "gt_world_id": gt_world_id,
            "acceptable_world_ids": json.dumps(accepted, ensure_ascii=False),
            "pred_world_id": pred_world_id,
            "rank_of_gt": rank_of_gt,
            "top1_world_id": top1["world_id"],
            "top1_score": top1["score"],
            "top2_world_id": top2["world_id"] if top2 else "",
            "top2_score": top2["score"] if top2 else "",
            "margin": float(top1["score"] - top2["score"]) if top2 else "",
            "is_unknown": int(is_unknown),
            "unknown_reason": unknown_reason,
            "ranking_json": json.dumps(ranking, ensure_ascii=False),
        }
        output_rows.append(row)
        json_rows.append({**row, "ranking": ranking})

    write_csv_utf8(args.output_csv, output_rows, CSV_FIELDS)
    if args.output_json:
        save_json_utf8(args.output_json, json_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert VLM query-world scores into per-query rankings.")
    parser.add_argument("--score_csv", required=True)
    parser.add_argument("--queries_json", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--output_json", default="")
    parser.add_argument("--score_column", default="compatible_score")
    parser.add_argument("--unknown_threshold", type=float, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
