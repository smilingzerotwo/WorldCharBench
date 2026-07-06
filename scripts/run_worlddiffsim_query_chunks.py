from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple


ROOT = Path(__file__).resolve().parents[1]


def load_json_list(path: str, key: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if isinstance(data, dict) and key in data:
        data = data[key]
    if not isinstance(data, list):
        raise ValueError(f"{path} must be a JSON list or contain a '{key}' list.")
    return [dict(row) for row in data]


def norm(path: str) -> str:
    return os.path.normpath(path).replace("\\", "/")


def valid_refs(worlds_json: str) -> Set[str]:
    refs: Set[str] = set()
    for world in load_json_list(worlds_json, "worlds"):
        paths = world.get("reference_images", world.get("ref_images", []))
        if isinstance(paths, list):
            refs.update(norm(str(path)) for path in paths if os.path.exists(str(path)))
    return refs


def valid_query_images(query: Dict[str, Any]) -> Set[str]:
    paths = query.get("image_paths", [])
    if not isinstance(paths, list):
        return set()
    return {norm(str(path)) for path in paths if os.path.exists(str(path))}


def load_cache_keys(cache_csv: str) -> Set[Tuple[str, ...]]:
    if not cache_csv or not os.path.exists(cache_csv):
        return set()
    keys: Set[Tuple[str, ...]] = set()
    with open(cache_csv, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            try:
                keys.add(
                    (
                        norm(row["query_image"]),
                        norm(row["reference_image"]),
                        str(row["target_block"]),
                        str(row["target_layer"]),
                        str(row["target_step"]),
                        str(row["feature_type"]),
                        str(row["similarity"]),
                        str(row["image_size"]),
                        str(row["seed"]),
                    )
                )
            except KeyError:
                continue
    return keys


def count_query_done(cache_keys: Set[Tuple[str, ...]], query_images: Set[str], refs: Set[str]) -> int:
    return sum(1 for key in cache_keys if key[0] in query_images and key[1] in refs)


def run_command(command: List[str], env: Dict[str, str]) -> int:
    print("$ " + " ".join(command), flush=True)
    completed = subprocess.run(command, cwd=str(ROOT), env=env)
    return int(completed.returncode)


def refresh_outputs(args: argparse.Namespace, env: Dict[str, str]) -> None:
    rank_cmd = [
        args.utility_python,
        "scripts/rank_worlddiffsim_from_cache.py",
        "--worlds_json",
        args.worlds_json,
        "--queries_json",
        args.queries_json,
        "--cache_csv",
        args.cache_csv,
        "--output_csv",
        args.output_csv,
        "--output_detail_csv",
        args.output_detail_csv,
        "--topk",
        str(args.topk),
        "--query_agg",
        args.query_agg,
    ]
    run_command(rank_cmd, env)

    if os.path.exists(args.decomposed_csv):
        fusion_cmd = [
            args.utility_python,
            "scripts/fuse_worlddiffsim_scores.py",
            "--style_csv",
            args.output_csv,
            "--semantic_csv",
            args.decomposed_csv,
            "--output_csv",
            args.fusion_csv,
            "--output_json",
            args.fusion_json,
            "--alpha",
            str(args.alpha),
            "--beta",
            str(args.beta),
            "--semantic_score_column",
            "semantic_score",
        ]
        if args.unknown_threshold is not None:
            fusion_cmd.extend(["--unknown_threshold", str(args.unknown_threshold)])
        run_command(fusion_cmd, env)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run WorldDiffSim in small per-query chunks and refresh outputs after each chunk.")
    parser.add_argument("--worlds_json", default="data/manifests/worlds.json")
    parser.add_argument("--queries_json", default="data/manifests/queries.json")
    parser.add_argument("--output_csv", default="outputs/worldcompat_experiments/t1-t10/01_worlddiffsim_style_ranking.csv")
    parser.add_argument("--output_detail_csv", default="outputs/worldcompat_experiments/t1-t10/01_worlddiffsim_style_detail.csv")
    parser.add_argument("--cache_csv", default="outputs/worldcompat_experiments/t1-t10/cache_worlddiffsim_pairwise.csv")
    parser.add_argument("--decomposed_csv", default="outputs/worldcompat_experiments/t1-t10/03_vlm_decomposed_scores.csv")
    parser.add_argument("--fusion_csv", default="outputs/worldcompat_experiments/t1-t10/04_fusion_ranking.csv")
    parser.add_argument("--fusion_json", default="outputs/worldcompat_experiments/t1-t10/04_fusion_ranking.json")
    parser.add_argument("--worlddiffsim_python", default=".venv_worlddiffsim/Scripts/python.exe")
    parser.add_argument("--utility_python", default=".venv_worlddiffsim/Scripts/python.exe")
    parser.add_argument("--chunk_pairs", type=int, default=25)
    parser.add_argument("--max_rounds_per_query", type=int, default=200)
    parser.add_argument("--stop_after_chunks", type=int, default=0)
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
    parser.add_argument("--alpha", type=float, default=0.4)
    parser.add_argument("--beta", type=float, default=0.6)
    parser.add_argument("--unknown_threshold", type=float, default=0.45)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)

    refs = valid_refs(args.worlds_json)
    queries = load_json_list(args.queries_json, "queries")
    expected_per_image = len(refs)
    total_expected = sum(len(valid_query_images(query)) * expected_per_image for query in queries)
    print(f"Expected total pairwise rows: {total_expected}", flush=True)

    env = os.environ.copy()
    env["WORLDDIFFSIM_ALLOW_WINDOWS_TORCH"] = "1"
    env["WORLDDIFFSIM_FAST_EXIT"] = "1"
    env["TORCHDYNAMO_DISABLE"] = "1"
    env["TORCH_COMPILE_DISABLE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("WORLDDIFFSIM_STUB_DYNAMO", None)

    chunks_done = 0
    for query in queries:
        character_id = str(query.get("character_id", query.get("query_id", ""))).strip()
        query_images = valid_query_images(query)
        expected = len(query_images) * expected_per_image
        if not character_id or expected == 0:
            continue
        for round_idx in range(1, args.max_rounds_per_query + 1):
            before_keys = load_cache_keys(args.cache_csv)
            before = count_query_done(before_keys, query_images, refs)
            print(f"[{character_id} round {round_idx}] before {before}/{expected}", flush=True)
            if before >= expected:
                break

            cmd = [
                args.worlddiffsim_python,
                "-X",
                "faulthandler",
                "scripts/rank_worlddiffsim_pairwise.py",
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
                "--only_character_id",
                character_id,
                "--max_new_pairs",
                str(args.chunk_pairs),
            ]
            code = run_command(cmd, env)
            after_keys = load_cache_keys(args.cache_csv)
            after = count_query_done(after_keys, query_images, refs)
            print(f"[{character_id} round {round_idx}] after {after}/{expected}; exit={code}", flush=True)
            refresh_outputs(args, env)
            chunks_done += 1
            if args.stop_after_chunks and chunks_done >= args.stop_after_chunks:
                print(f"Stopped after {chunks_done} chunks by request.", flush=True)
                return
            if after <= before:
                raise RuntimeError(f"No WorldDiffSim cache progress for {character_id}.")

    refresh_outputs(args, env)
    final_keys = load_cache_keys(args.cache_csv)
    print(f"Final unique cache rows: {len(final_keys)}/{total_expected}", flush=True)


if __name__ == "__main__":
    main()
