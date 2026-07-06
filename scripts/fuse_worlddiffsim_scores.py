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


def parse_acceptable_world_ids(value: Any, gt_world_id: str = "") -> List[str]:
    ids: List[str] = []
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                ids = [str(item) for item in parsed if str(item)]
        except json.JSONDecodeError:
            ids = [part.strip() for part in value.split(";") if part.strip()]
    elif isinstance(value, list):
        ids = [str(item) for item in value if str(item)]
    if gt_world_id and gt_world_id not in ids:
        ids.insert(0, gt_world_id)
    return ids


def parse_json_field(value: str, default: Any) -> Any:
    try:
        return json.loads(value) if value else default
    except json.JSONDecodeError:
        return default


def load_style_pairs(path: str, score_column: str) -> Dict[str, Dict[str, Dict[str, Any]]]:
    rows = read_csv_utf8(path)
    pairs: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        character_id = row.get("character_id", row.get("query_id", ""))
        if not character_id:
            continue
        gt_world_id = row.get("gt_world_id", "")
        acceptable = parse_acceptable_world_ids(row.get("acceptable_world_ids", ""), gt_world_id)
        ranking_json = row.get("ranking_json", row.get("all_world_scores", ""))
        if ranking_json:
            for item in parse_json_field(ranking_json, []):
                world_id = str(item.get("world_id", ""))
                if not world_id:
                    continue
                score = float(item.get(score_column, item.get("score", item.get("style_score", 0.0))))
                pairs[character_id][world_id] = {"style_score": score, "gt_world_id": gt_world_id, "acceptable_world_ids": acceptable}
            continue
        world_id = row.get("world_id", "")
        if not world_id:
            continue
        score_value = row.get(score_column, row.get("score", row.get("pairwise_score", "")))
        try:
            score = float(score_value)
        except (TypeError, ValueError):
            continue
        existing = pairs[character_id].get(world_id)
        if existing is None or score > float(existing["style_score"]):
            pairs[character_id][world_id] = {"style_score": score, "gt_world_id": gt_world_id, "acceptable_world_ids": acceptable}
    return pairs


def load_semantic_pairs(path: str, score_column: str) -> Dict[str, Dict[str, Dict[str, Any]]]:
    rows = read_csv_utf8(path)
    pairs: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        character_id = row.get("character_id", "")
        world_id = row.get("world_id", "")
        if not character_id or not world_id:
            continue
        try:
            semantic_score = float(row.get(score_column, 0.0))
        except (TypeError, ValueError):
            semantic_score = 0.0
        pairs[character_id][world_id] = {
            "semantic_score": semantic_score,
            "matched_evidence": parse_json_field(row.get("matched_evidence_json", ""), []),
            "conflicting_evidence": parse_json_field(row.get("conflicting_evidence_json", ""), []),
            "mismatch_type": row.get("mismatch_type", ""),
        }
    return pairs


def minmax_normalize(values: Dict[str, float]) -> Dict[str, float]:
    if not values:
        return {}
    vmin = min(values.values())
    vmax = max(values.values())
    if vmax == vmin:
        return {key: 1.0 for key in values}
    return {key: (value - vmin) / (vmax - vmin) for key, value in values.items()}


def unknown_reason(best: Dict[str, Any]) -> str:
    style_low = float(best.get("style_score_norm", 0.0)) < 0.45
    semantic_low = float(best.get("semantic_score", 0.0)) < 0.45
    if style_low and semantic_low:
        return "style_and_semantic_unknown"
    if style_low:
        return "style_unknown"
    if semantic_low:
        return "semantic_unknown"
    return "below_threshold"


def run(args: argparse.Namespace) -> None:
    style_pairs = load_style_pairs(args.style_csv, args.style_score_column)
    semantic_pairs = load_semantic_pairs(args.semantic_csv, args.semantic_score_column)
    all_character_ids = sorted(set(style_pairs) | set(semantic_pairs))
    output_rows: List[Dict[str, Any]] = []
    json_rows: List[Dict[str, Any]] = []

    for character_id in all_character_ids:
        worlds = sorted(set(style_pairs.get(character_id, {})) | set(semantic_pairs.get(character_id, {})))
        raw_style = {world_id: float(style_pairs.get(character_id, {}).get(world_id, {}).get("style_score", 0.0)) for world_id in worlds}
        style_norm = minmax_normalize(raw_style) if args.normalize_style else {key: clamp01(value) for key, value in raw_style.items()}
        ranking: List[Dict[str, Any]] = []
        gt_world_id = ""
        accepted: List[str] = []
        for world_id in worlds:
            style_info = style_pairs.get(character_id, {}).get(world_id, {})
            semantic_info = semantic_pairs.get(character_id, {}).get(world_id, {})
            gt_world_id = gt_world_id or str(style_info.get("gt_world_id", ""))
            if not accepted:
                accepted = list(style_info.get("acceptable_world_ids", []))
            semantic_score = float(semantic_info.get("semantic_score", 0.0))
            if args.normalize_semantic:
                semantic_score = clamp01(semantic_score)
            final_score = args.alpha * style_norm.get(world_id, 0.0) + args.beta * semantic_score
            ranking.append(
                {
                    "world_id": world_id,
                    "style_score": raw_style.get(world_id, 0.0),
                    "style_score_norm": style_norm.get(world_id, 0.0),
                    "semantic_score": semantic_score,
                    "final_score": final_score,
                    "matched_evidence": semantic_info.get("matched_evidence", []),
                    "conflicting_evidence": semantic_info.get("conflicting_evidence", []),
                    "mismatch_type": semantic_info.get("mismatch_type", ""),
                }
            )
        ranking.sort(key=lambda row: float(row["final_score"]), reverse=True)
        if not ranking:
            continue
        top1 = ranking[0]
        top2 = ranking[1] if len(ranking) > 1 else None
        is_unknown = False
        reason = ""
        pred_world_id = str(top1["world_id"])
        if args.unknown_threshold is not None and float(top1["final_score"]) < args.unknown_threshold:
            is_unknown = True
            pred_world_id = "unknown"
            reason = unknown_reason(top1)
        rank_of_gt: Any = ""
        if gt_world_id and gt_world_id != "unknown":
            accepted_set = set(accepted or [gt_world_id])
            rank_of_gt = next((idx + 1 for idx, row in enumerate(ranking) if row["world_id"] in accepted_set), -1)
        row = {
            "character_id": character_id,
            "gt_world_id": gt_world_id,
            "acceptable_world_ids": json.dumps(accepted or ([gt_world_id] if gt_world_id else []), ensure_ascii=False),
            "pred_world_id": pred_world_id,
            "rank_of_gt": rank_of_gt,
            "top1_world_id": top1["world_id"],
            "top1_score": top1["final_score"],
            "top2_world_id": top2["world_id"] if top2 else "",
            "top2_score": top2["final_score"] if top2 else "",
            "margin": float(top1["final_score"] - top2["final_score"]) if top2 else "",
            "is_unknown": int(is_unknown),
            "unknown_reason": reason,
            "ranking_json": json.dumps(ranking, ensure_ascii=False),
        }
        output_rows.append(row)
        json_rows.append({**row, "ranking": ranking})

    write_csv_utf8(args.output_csv, output_rows, CSV_FIELDS)
    if args.output_json:
        save_json_utf8(args.output_json, json_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fuse WorldDiffSim style scores with semantic scores.")
    parser.add_argument("--style_csv", required=True)
    parser.add_argument("--semantic_csv", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--output_json", default="")
    parser.add_argument("--alpha", type=float, default=0.4)
    parser.add_argument("--beta", type=float, default=0.6)
    parser.add_argument("--style_score_column", default="score")
    parser.add_argument("--semantic_score_column", default="semantic_score")
    parser.add_argument("--unknown_threshold", type=float, default=None)
    parser.add_argument("--normalize_style", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--normalize_semantic", action=argparse.BooleanOptionalAction, default=False)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
