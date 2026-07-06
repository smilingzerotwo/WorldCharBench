from __future__ import annotations

import argparse
import csv
import json
import os
import sys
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
    "style_topk",
    "rerank_score_column",
    "ranking_json",
]


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_ranking_json(value: str) -> List[Dict[str, Any]]:
    try:
        parsed = json.loads(value) if value else []
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []


def accepted_worlds(query: Dict[str, Any]) -> List[str]:
    gt_world_id = str(query.get("gt_world_id", ""))
    raw = query.get("acceptable_world_ids", [])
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


def load_style_rankings(path: str) -> Dict[str, List[Dict[str, Any]]]:
    result: Dict[str, List[Dict[str, Any]]] = {}
    for row in read_csv_utf8(path):
        character_id = str(row.get("character_id", row.get("query_id", "")))
        ranking = parse_ranking_json(row.get("ranking_json", ""))
        if not ranking and row.get("world_id"):
            ranking = [{"world_id": row["world_id"], "score": safe_float(row.get("score"))}]
        result[character_id] = ranking
    return result


def load_vlm_scores(path: str, score_column: str) -> Dict[str, Dict[str, Dict[str, Any]]]:
    result: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for row in read_csv_utf8(path):
        character_id = str(row.get("character_id", ""))
        world_id = str(row.get("world_id", ""))
        if not character_id or not world_id:
            continue
        result.setdefault(character_id, {})[world_id] = {
            "rerank_score": safe_float(row.get(score_column)),
            "rerank_score_column": score_column,
            "semantic_score": safe_float(row.get("semantic_score")),
            "vlm_style_score": safe_float(row.get("vlm_style_score")),
            "decomposed_score": safe_float(row.get("decomposed_score")),
            "final_label": row.get("final_label", ""),
        }
    return result


def run(args: argparse.Namespace) -> None:
    queries = load_queries(args.queries_json)
    style_rankings = load_style_rankings(args.style_ranking_csv)
    vlm_scores = load_vlm_scores(args.vlm_scores_csv, args.vlm_score_column)

    rows: List[Dict[str, Any]] = []
    for query in queries:
        character_id = query["character_id"]
        accepted = accepted_worlds(query)
        style_ranking = style_rankings.get(character_id, [])
        candidates = style_ranking[: args.topk]
        candidate_rows: List[Dict[str, Any]] = []
        for style_rank, item in enumerate(candidates, start=1):
            world_id = str(item.get("world_id", ""))
            semantic = vlm_scores.get(character_id, {}).get(world_id, {})
            candidate_rows.append(
                {
                    "world_id": world_id,
                    "style_rank": style_rank,
                    "style_score": safe_float(item.get("score", item.get("style_score"))),
                    "rerank_score": safe_float(semantic.get("rerank_score")),
                    "rerank_score_column": args.vlm_score_column,
                    "semantic_score": safe_float(semantic.get("semantic_score")),
                    "vlm_style_score": safe_float(semantic.get("vlm_style_score")),
                    "decomposed_score": safe_float(semantic.get("decomposed_score")),
                    "final_label": semantic.get("final_label", ""),
                }
            )

        candidate_rows.sort(key=lambda row: (row["rerank_score"], row["style_score"]), reverse=True)
        top1 = candidate_rows[0] if candidate_rows else {}
        top2 = candidate_rows[1] if len(candidate_rows) > 1 else {}
        best_score = safe_float(top1.get("rerank_score"))
        pred_world_id = str(top1.get("world_id", ""))
        is_unknown = "0"
        unknown_reason = ""
        if args.unknown_threshold is not None and best_score < args.unknown_threshold:
            pred_world_id = "unknown"
            is_unknown = "1"
            unknown_reason = "semantic_below_threshold"

        rank_of_gt = ""
        for idx, item in enumerate(candidate_rows, start=1):
            if item["world_id"] in set(accepted):
                rank_of_gt = str(idx)
                break
        if not rank_of_gt and accepted and "unknown" not in set(accepted):
            rank_of_gt = str(args.topk + 1)

        margin = ""
        if top1 and top2:
            margin = str(best_score - safe_float(top2.get("rerank_score")))

        row = {
            "character_id": character_id,
            "gt_world_id": query.get("gt_world_id", ""),
            "acceptable_world_ids": json.dumps(accepted, ensure_ascii=False),
            "pred_world_id": pred_world_id,
            "rank_of_gt": rank_of_gt,
            "top1_world_id": top1.get("world_id", ""),
            "top1_score": best_score,
            "top2_world_id": top2.get("world_id", ""),
            "top2_score": safe_float(top2.get("semantic_score")) if top2 else "",
            "margin": margin,
            "is_unknown": is_unknown,
            "unknown_reason": unknown_reason,
            "style_topk": args.topk,
            "rerank_score_column": args.vlm_score_column,
            "ranking_json": json.dumps(candidate_rows, ensure_ascii=False),
        }
        rows.append(row)

    write_csv_utf8(args.output_csv, rows, CSV_FIELDS)
    if args.output_json:
        save_json_utf8(args.output_json, rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="WorldDiffSim-guided VLM semantic reranking.")
    parser.add_argument("--style_ranking_csv", required=True)
    parser.add_argument("--vlm_scores_csv", required=True)
    parser.add_argument("--queries_json", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--output_json", default="")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--vlm_score_column", default="semantic_score")
    parser.add_argument("--unknown_threshold", type=float, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
