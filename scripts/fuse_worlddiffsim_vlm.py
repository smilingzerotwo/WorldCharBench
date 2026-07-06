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

from worlddiffsim.worldcompat_utils import clamp01, read_csv_utf8, save_json_utf8, write_csv_utf8


CSV_FIELDS = [
    "candidate_id",
    "world_name",
    "style_score",
    "style_score_norm",
    "vlm_score",
    "vlm_score_norm",
    "fused_score",
    "rank",
    "is_gt",
]


def parse_json_list(value: str) -> List[Dict[str, Any]]:
    try:
        parsed = json.loads(value) if value else []
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []


def canonical_candidate(row: Dict[str, str]) -> str:
    return row.get("candidate_id") or row.get("character_id") or row.get("query_id") or ""


def canonical_world(row: Dict[str, Any]) -> str:
    # world_id is the stable key used by current WorldDiffSim outputs. The output
    # column remains world_name for compatibility with the requested flat schema.
    return str(row.get("world_id") or row.get("world_name") or row.get("pred_world_id") or "")


def load_style_result(path: str) -> Dict[str, Dict[str, float]]:
    rows = read_csv_utf8(path)
    result: Dict[str, Dict[str, float]] = defaultdict(dict)
    for row in rows:
        candidate_id = canonical_candidate(row)
        if not candidate_id:
            continue
        ranking_value = row.get("ranking_json") or row.get("all_world_scores")
        if ranking_value:
            for item in parse_json_list(ranking_value):
                world_name = canonical_world(item)
                if not world_name:
                    continue
                score = item.get("style_score", item.get("score", item.get("final_score", 0.0)))
                result[candidate_id][world_name] = float(score)
            continue
        world_name = canonical_world(row)
        if not world_name:
            continue
        score = row.get("style_score", row.get("score", row.get("pairwise_score", row.get("top1_score", 0.0))))
        try:
            result[candidate_id][world_name] = float(score)
        except (TypeError, ValueError):
            continue
    return result


def load_vlm_result(path: str) -> Dict[str, Dict[str, float]]:
    rows = read_csv_utf8(path)
    result: Dict[str, Dict[str, float]] = defaultdict(dict)
    for row in rows:
        candidate_id = canonical_candidate(row)
        world_name = canonical_world(row)
        if not candidate_id or not world_name:
            continue
        try:
            result[candidate_id][world_name] = float(row.get("vlm_score", row.get("compatible_score", 0.0)))
        except (TypeError, ValueError):
            result[candidate_id][world_name] = 0.0
    return result


def load_ground_truth(path: str) -> Dict[str, str]:
    if not path:
        return {}
    rows = read_csv_utf8(path)
    truth: Dict[str, str] = {}
    for row in rows:
        candidate_id = canonical_candidate(row)
        world_name = row.get("world_name") or row.get("gt_world_name") or row.get("gt_world_id") or row.get("world_id")
        if candidate_id and world_name:
            truth[candidate_id] = str(world_name)
    return truth


def minmax(values: Dict[str, float]) -> Dict[str, float]:
    if not values:
        return {}
    vmin = min(values.values())
    vmax = max(values.values())
    if vmax == vmin:
        return {key: 1.0 for key in values}
    return {key: (value - vmin) / (vmax - vmin) for key, value in values.items()}


def evaluate(rankings: Dict[str, List[Dict[str, Any]]], truth: Dict[str, str]) -> Dict[str, Any]:
    eval_items = [(candidate_id, rows) for candidate_id, rows in rankings.items() if candidate_id in truth]
    if not eval_items:
        return {"num_eval": 0, "top1_accuracy": None, "top3_accuracy": None, "mrr": None}
    top1 = top3 = 0
    rr_sum = 0.0
    for candidate_id, rows in eval_items:
        gt = truth[candidate_id]
        rank = next((idx + 1 for idx, row in enumerate(rows) if row["world_name"] == gt), None)
        if rank == 1:
            top1 += 1
        if rank is not None and rank <= 3:
            top3 += 1
        if rank is not None:
            rr_sum += 1.0 / rank
    n = len(eval_items)
    return {
        "num_eval": n,
        "top1_accuracy": top1 / n,
        "top3_accuracy": top3 / n,
        "mrr": rr_sum / n,
    }


def run(args: argparse.Namespace) -> None:
    style = load_style_result(args.style_result)
    vlm = load_vlm_result(args.vlm_result)
    truth = load_ground_truth(args.ground_truth)
    candidate_ids = sorted(set(style) | set(vlm))
    rows: List[Dict[str, Any]] = []
    rankings: Dict[str, List[Dict[str, Any]]] = {}

    for candidate_id in candidate_ids:
        worlds = sorted(set(style.get(candidate_id, {})) | set(vlm.get(candidate_id, {})))
        style_norm = minmax(style.get(candidate_id, {}))
        vlm_norm = minmax(vlm.get(candidate_id, {}))
        ranking: List[Dict[str, Any]] = []
        for world_name in worlds:
            style_score = float(style.get(candidate_id, {}).get(world_name, 0.0))
            vlm_score = float(vlm.get(candidate_id, {}).get(world_name, 0.0))
            fused = args.alpha * style_norm.get(world_name, 0.0) + args.beta * vlm_norm.get(world_name, 0.0)
            ranking.append(
                {
                    "candidate_id": candidate_id,
                    "world_name": world_name,
                    "style_score": style_score,
                    "style_score_norm": style_norm.get(world_name, 0.0),
                    "vlm_score": vlm_score,
                    "vlm_score_norm": vlm_norm.get(world_name, 0.0),
                    "fused_score": fused,
                    "is_gt": int(truth.get(candidate_id, "") == world_name) if truth else "",
                }
            )
        ranking.sort(key=lambda row: float(row["fused_score"]), reverse=True)
        for idx, row in enumerate(ranking, start=1):
            row["rank"] = idx
            rows.append(row)
        rankings[candidate_id] = ranking

    write_csv_utf8(args.output_path, rows, CSV_FIELDS)
    metrics = evaluate(rankings, truth)
    metrics_path = os.path.splitext(args.output_path)[0] + ".metrics.json"
    save_json_utf8(metrics_path, metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fuse WorldDiffSim style rankings with VLM semantic rankings.")
    parser.add_argument("--style_result", required=True)
    parser.add_argument("--vlm_result", required=True)
    parser.add_argument("--ground_truth", default="")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--output_path", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
