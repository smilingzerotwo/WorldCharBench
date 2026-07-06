from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from worlddiffsim.worldcompat_utils import load_json_list, load_queries, write_csv_utf8


OUTPUT_FIELDS = [
    "character_id",
    "query_id",
    "gt_world_id",
    "acceptable_world_ids",
    "pred_world_id",
    "predicted_world",
    "rank_of_gt",
    "top1_world_id",
    "top1_score",
    "top2_world_id",
    "top2_score",
    "margin",
    "query_agg",
    "topk",
    "is_correct",
    "ranking_json",
]

DETAIL_FIELDS = [
    "character_id",
    "gt_world_id",
    "query_image",
    "world_id",
    "reference_image",
    "pairwise_score",
]


def norm(path: str) -> str:
    return os.path.normpath(path).replace("\\", "/")


def topk_mean(values: List[float], topk: int) -> float | None:
    if not values:
        return None
    ordered = sorted(values, reverse=True)
    k = min(max(topk, 1), len(ordered))
    return sum(ordered[:k]) / k


def acceptable_world_ids(query: Dict[str, Any]) -> List[str]:
    values = query.get("acceptable_world_ids")
    ids = [str(value) for value in values if str(value)] if isinstance(values, list) else []
    gt_world_id = str(query.get("gt_world_id", ""))
    if gt_world_id and gt_world_id not in ids:
        ids.insert(0, gt_world_id)
    return ids


def load_world_ref_map(worlds_json: str) -> Dict[str, set[str]]:
    worlds = load_json_list(worlds_json, "worlds")
    mapping: Dict[str, set[str]] = {}
    for world in worlds:
        world_id = str(world.get("world_id", "")).strip()
        refs = world.get("reference_images", world.get("ref_images", []))
        if world_id and isinstance(refs, list):
            mapping[world_id] = {norm(str(path)) for path in refs}
    return mapping


def read_cache(cache_csv: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(cache_csv, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            try:
                rows.append(
                    {
                        "query_image": norm(row["query_image"]),
                        "reference_image": norm(row["reference_image"]),
                        "pairwise_score": float(row["pairwise_score"]),
                    }
                )
            except (KeyError, TypeError, ValueError):
                continue
    return rows


def run(args: argparse.Namespace) -> None:
    queries = load_queries(args.queries_json)
    world_refs = load_world_ref_map(args.worlds_json)
    ref_to_world: Dict[str, str] = {}
    for world_id, refs in world_refs.items():
        for ref in refs:
            ref_to_world[ref] = world_id

    by_query_world: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    detail_rows: List[Dict[str, Any]] = []
    image_to_query: Dict[str, Dict[str, Any]] = {}
    for query in queries:
        for image_path in query.get("image_paths", []):
            image_to_query[norm(str(image_path))] = query

    for cache_row in read_cache(args.cache_csv):
        query = image_to_query.get(cache_row["query_image"])
        world_id = ref_to_world.get(cache_row["reference_image"])
        if not query or not world_id:
            continue
        character_id = query["character_id"]
        by_query_world[character_id][world_id].append(cache_row["pairwise_score"])
        detail_rows.append(
            {
                "character_id": character_id,
                "gt_world_id": query.get("gt_world_id", ""),
                "query_image": cache_row["query_image"],
                "world_id": world_id,
                "reference_image": cache_row["reference_image"],
                "pairwise_score": cache_row["pairwise_score"],
            }
        )

    output_rows: List[Dict[str, Any]] = []
    for query in queries:
        character_id = query["character_id"]
        scores = by_query_world.get(character_id, {})
        ranking = []
        for world_id, values in scores.items():
            score = topk_mean(values, args.topk)
            if score is not None:
                ranking.append({"world_id": world_id, "score": score, "coverage_pairs": len(values)})
        if not ranking:
            continue
        ranking.sort(key=lambda item: float(item["score"]), reverse=True)
        gt_world_id = str(query.get("gt_world_id", ""))
        accepted = acceptable_world_ids(query)
        accepted_set = set(accepted)
        top1 = ranking[0]
        top2 = ranking[1] if len(ranking) > 1 else None
        pred_world_id = top1["world_id"]
        rank_of_gt: Any = ""
        if gt_world_id and gt_world_id != "unknown":
            rank_of_gt = next((idx + 1 for idx, row in enumerate(ranking) if row["world_id"] in accepted_set), -1)
        output_rows.append(
            {
                "character_id": character_id,
                "query_id": query.get("query_id", character_id),
                "gt_world_id": gt_world_id,
                "acceptable_world_ids": json.dumps(accepted, ensure_ascii=False),
                "pred_world_id": pred_world_id,
                "predicted_world": pred_world_id,
                "rank_of_gt": rank_of_gt,
                "top1_world_id": pred_world_id,
                "top1_score": top1["score"],
                "top2_world_id": top2["world_id"] if top2 else "",
                "top2_score": top2["score"] if top2 else "",
                "margin": float(top1["score"] - top2["score"]) if top2 else "",
                "query_agg": f"cache_only_{args.query_agg}",
                "topk": args.topk,
                "is_correct": int(pred_world_id in accepted_set) if gt_world_id and gt_world_id != "unknown" else "",
                "ranking_json": json.dumps(ranking, ensure_ascii=False),
            }
        )

    write_csv_utf8(args.output_csv, output_rows, OUTPUT_FIELDS)
    if args.output_detail_csv:
        write_csv_utf8(args.output_detail_csv, detail_rows, DETAIL_FIELDS)
    print(
        json.dumps(
            {
                "status": "cache_only",
                "cache_csv": args.cache_csv,
                "num_queries_with_scores": len(output_rows),
                "num_detail_rows": len(detail_rows),
                "output_csv": args.output_csv,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create WorldDiffSim rankings from an existing pairwise cache without running PyTorch.")
    parser.add_argument("--worlds_json", required=True)
    parser.add_argument("--queries_json", required=True)
    parser.add_argument("--cache_csv", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--output_detail_csv", default="")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--query_agg", default="all_pairs_topk")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
