from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List


ROOT = Path(__file__).resolve().parents[1]

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

if os.name == "nt" and os.environ.get("WORLDDIFFSIM_ALLOW_WINDOWS_TORCH") != "1":
    raise SystemExit(
        "Refusing to resume local WorldDiffSim/PyTorch on Windows because this host has triggered "
        "kernel bugchecks while running DiffSim (0x0000000a and 0x000000f7). "
        "Use scripts/rank_worlddiffsim_from_cache.py for cache-only ranking, or run this stage "
        "on Linux/WSL/cloud GPU. To override at your own risk, set WORLDDIFFSIM_ALLOW_WINDOWS_TORCH=1."
    )


def load_json_list(path: str, key: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if isinstance(data, dict) and key in data:
        data = data[key]
    if not isinstance(data, list):
        raise ValueError(f"{path} must be a JSON list or contain a '{key}' list.")
    return [dict(row) for row in data]


def count_cache_rows(path: str) -> int:
    if not path or not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return sum(1 for _ in csv.DictReader(f))


def expected_pairs(args: argparse.Namespace) -> int:
    worlds = load_json_list(args.worlds_json, "worlds")
    queries = load_json_list(args.queries_json, "queries")
    if args.limit_queries is not None:
        queries = queries[: max(0, args.limit_queries)]
    if args.only_character_id:
        queries = [
            query
            for query in queries
            if str(query.get("character_id", query.get("query_id", ""))) == args.only_character_id
        ]
    total_query_images = 0
    for query in queries:
        total_query_images += sum(1 for path in query.get("image_paths", []) if os.path.exists(str(path)))

    total_refs = 0
    for world in worlds:
        refs = world.get("reference_images", world.get("ref_images", []))
        refs = [str(path) for path in refs if os.path.exists(str(path))]
        if args.limit_refs_per_world is not None:
            refs = refs[: max(0, args.limit_refs_per_world)]
        total_refs += len(refs)
    return total_query_images * total_refs


def build_command(args: argparse.Namespace, max_new_pairs: int) -> List[str]:
    command = [
        sys.executable,
        "-X",
        "faulthandler",
        str(ROOT / "scripts" / "rank_worlddiffsim_pairwise.py"),
        "--worlds_json",
        args.worlds_json,
        "--queries_json",
        args.queries_json,
        "--output_csv",
        args.output_csv,
        "--output_detail_csv",
        args.output_detail_csv,
        "--topk",
        str(args.topk),
        "--query_agg",
        args.query_agg,
        "--image_size",
        str(args.image_size),
        "--target_block",
        args.target_block,
        "--target_layer",
        str(args.target_layer),
        "--target_step",
        str(args.target_step),
        "--feature_type",
        args.feature_type,
        "--similarity",
        args.similarity,
        "--seed",
        str(args.seed),
        "--device",
        args.device,
        "--cache_csv",
        args.cache_csv,
        "--max_new_pairs",
        str(max_new_pairs),
    ]
    if args.limit_queries is not None:
        command.extend(["--limit_queries", str(args.limit_queries)])
    if args.limit_refs_per_world is not None:
        command.extend(["--limit_refs_per_world", str(args.limit_refs_per_world)])
    if args.only_character_id:
        command.extend(["--only_character_id", args.only_character_id])
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume WorldDiffSim pairwise ranking in small safe chunks.")
    parser.add_argument("--worlds_json", required=True)
    parser.add_argument("--queries_json", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--output_detail_csv", required=True)
    parser.add_argument("--cache_csv", required=True)
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--query_agg", default="all_pairs_topk")
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--target_block", default="up_blocks")
    parser.add_argument("--target_layer", type=int, default=0)
    parser.add_argument("--target_step", type=int, default=600)
    parser.add_argument("--feature_type", default="query")
    parser.add_argument("--similarity", default="cosine")
    parser.add_argument("--seed", type=int, default=2334)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit_queries", type=int, default=None)
    parser.add_argument("--limit_refs_per_world", type=int, default=None)
    parser.add_argument("--only_character_id", default="")
    parser.add_argument("--chunk_pairs", type=int, default=8)
    parser.add_argument("--max_rounds", type=int, default=2000)
    parser.add_argument("--max_failed_starts", type=int, default=50)
    args = parser.parse_args()

    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    expected = expected_pairs(args)
    print(f"Expected pairwise rows: {expected}", flush=True)

    failed_starts = 0
    for round_idx in range(1, args.max_rounds + 1):
        before = count_cache_rows(args.cache_csv)
        if os.path.exists(args.output_csv) and before >= expected:
            print(f"Done: {args.output_csv}", flush=True)
            return
        print(f"[round {round_idx}] cache rows before: {before}/{expected}", flush=True)

        max_new_pairs = args.chunk_pairs if before < expected else 0
        command = build_command(args, max_new_pairs=max_new_pairs)
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["TORCHDYNAMO_DISABLE"] = "1"
        env["TORCH_COMPILE_DISABLE"] = "1"
        completed = subprocess.run(command, cwd=str(ROOT), env=env)
        after = count_cache_rows(args.cache_csv)
        print(f"[round {round_idx}] cache rows after: {after}/{expected}; returncode={completed.returncode}", flush=True)

        if os.path.exists(args.output_csv) and after >= expected:
            print(f"Done: {args.output_csv}", flush=True)
            return
        if completed.returncode != 0 and after <= before:
            failed_starts += 1
            print(
                f"[round {round_idx}] subprocess failed before adding cache rows; retry {failed_starts}/{args.max_failed_starts}",
                flush=True,
            )
            if failed_starts >= args.max_failed_starts:
                raise RuntimeError("WorldDiffSim subprocess repeatedly failed without adding cache rows.")
            continue
        if after > before:
            failed_starts = 0
        if after >= expected:
            final_command = build_command(args, max_new_pairs=0)
            subprocess.run(final_command, check=True)
            print(f"Done: {args.output_csv}", flush=True)
            return

    raise RuntimeError(f"Reached max_rounds={args.max_rounds} before finishing.")


if __name__ == "__main__":
    main()
