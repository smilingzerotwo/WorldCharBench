from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def run_command(command: list[str], dry_run: bool = False) -> None:
    print("\n$ " + " ".join(command), flush=True)
    if dry_run:
        return
    subprocess.run(command, check=True)


def optional_arg(command: list[str], name: str, value: Any) -> None:
    if value is None:
        return
    if isinstance(value, str) and value == "":
        return
    command.extend([name, str(value)])


def write_manifest(path: Path, args: argparse.Namespace, outputs: dict[str, str]) -> None:
    manifest = {
        "experiment_name": args.experiment_name,
        "queries_json": args.queries_json,
        "worlds_json": args.worlds_json,
        "world_cards_json": args.world_cards_json,
        "style_formula": "world_style_score = mean(topk(DiffSim(query_image, reference_image)))",
        "joint_vlm_formula": "VLM directly outputs vlm_style_score, semantic_score, compatible_score from query image + world card + reference images.",
        "decomposed_vlm_formula": "decomposed_score = alpha * VLM_style_prompt_score + beta * VLM_semantic_prompt_score",
        "fusion_formula": "final_score = alpha * normalized_worlddiffsim_style_score + beta * decomposed_semantic_score",
        "alpha": args.alpha,
        "beta": args.beta,
        "prompt_protocol": args.prompt_protocol,
        "vlm_provider": args.vlm_provider,
        "run_semantic_only": args.run_semantic_only,
        "outputs": outputs,
    }
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run world compatibility experiments: style-only, VLM joint, VLM decomposed, and style+VLM fusion.",
    )
    parser.add_argument("--queries_json", default="data/manifests/queries.json")
    parser.add_argument("--worlds_json", default="data/manifests/worlds.json")
    parser.add_argument("--world_cards_json", default="data/manifests/world_cards.json")
    parser.add_argument("--output_dir", default="outputs/worldcompat_experiments")
    parser.add_argument("--experiment_name", default="t1-t10")

    parser.add_argument("--vlm_provider", default="openai_compatible", choices=["mock", "openai_compatible"])
    parser.add_argument("--semantic_provider", default="rule", choices=["rule", "llm"])
    parser.add_argument("--run_semantic_only", action="store_true", help="Also run the older attribute-extraction + semantic-score baseline.")
    parser.add_argument("--model", default=os.environ.get("VLM_MODEL", "Qwen/Qwen3-VL-8B-Instruct"))
    parser.add_argument("--base_url", default=os.environ.get("VLM_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--prompt_protocol", default="strict_structured_prompt_v3")
    parser.add_argument("--prompt_file", default="")
    parser.add_argument("--num_reference_images", type=int, default=3)
    parser.add_argument("--max_query_images", type=int, default=3)
    parser.add_argument("--joint_max_tokens", type=int, default=300)
    parser.add_argument("--request_timeout", type=int, default=300)

    parser.add_argument("--alpha", type=float, default=0.4)
    parser.add_argument("--beta", type=float, default=0.6)
    parser.add_argument("--unknown_threshold", type=float, default=None)

    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--query_agg", default="all_pairs_topk", choices=["all_pairs_topk", "per_query_topk_mean", "max"])
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--target_block", default="up_blocks")
    parser.add_argument("--target_layer", type=int, default=0)
    parser.add_argument("--target_step", type=int, default=600)
    parser.add_argument("--feature_type", default="query", choices=["query", "key", "value"])
    parser.add_argument("--similarity", default="cosine")
    parser.add_argument("--seed", type=int, default=2334)
    parser.add_argument("--device", default="auto")

    parser.add_argument("--limit_queries", type=int, default=None)
    parser.add_argument("--limit_refs_per_world", type=int, default=None)
    parser.add_argument("--only_character_id", default="")

    parser.add_argument("--skip_style", action="store_true")
    parser.add_argument("--skip_joint", action="store_true")
    parser.add_argument("--skip_decomposed", action="store_true")
    parser.add_argument("--skip_fusion", action="store_true")
    parser.add_argument("--style_resume", action="store_true", help="Run WorldDiffSim through the crash-resilient resume wrapper.")
    parser.add_argument("--style_chunk_pairs", type=int, default=8)
    parser.add_argument("--style_max_rounds", type=int, default=2000)
    parser.add_argument("--style_max_failed_starts", type=int, default=50)
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir) / args.experiment_name
    ensure_dir(output_dir)

    py = sys.executable
    outputs = {
        "style_csv": str(output_dir / "01_worlddiffsim_style_ranking.csv"),
        "style_detail_csv": str(output_dir / "01_worlddiffsim_style_detail.csv"),
        "style_cache_csv": str(output_dir / "cache_worlddiffsim_pairwise.csv"),
        "query_attributes_json": str(output_dir / "legacy_query_attributes.json"),
        "query_attributes_csv": str(output_dir / "legacy_query_attributes.csv"),
        "query_attributes_flat_csv": str(output_dir / "legacy_query_attributes_flat.csv"),
        "query_attributes_flat_jsonl": str(output_dir / "legacy_query_attributes_flat.jsonl"),
        "attribute_cache_json": str(output_dir / "cache_vlm_attributes.json"),
        "semantic_csv": str(output_dir / "legacy_semantic_scores.csv"),
        "semantic_json": str(output_dir / "legacy_semantic_scores.json"),
        "semantic_cache_json": str(output_dir / "cache_semantic_llm.json"),
        "joint_csv": str(output_dir / "02_vlm_joint_scores.csv"),
        "joint_json": str(output_dir / "02_vlm_joint_scores.json"),
        "joint_ranking_csv": str(output_dir / "02_vlm_joint_ranking.csv"),
        "joint_ranking_json": str(output_dir / "02_vlm_joint_ranking.json"),
        "joint_cache_json": str(output_dir / "cache_vlm_joint.json"),
        "decomposed_csv": str(output_dir / "03_vlm_decomposed_scores.csv"),
        "decomposed_json": str(output_dir / "03_vlm_decomposed_scores.json"),
        "decomposed_ranking_csv": str(output_dir / "03_vlm_decomposed_ranking.csv"),
        "decomposed_ranking_json": str(output_dir / "03_vlm_decomposed_ranking.json"),
        "decomposed_cache_json": str(output_dir / "cache_vlm_decomposed.json"),
        "fusion_csv": str(output_dir / "04_fusion_ranking.csv"),
        "fusion_json": str(output_dir / "04_fusion_ranking.json"),
        "style_eval_json": str(output_dir / "eval_01_style.json"),
        "joint_eval_json": str(output_dir / "eval_02_joint.json"),
        "decomposed_eval_json": str(output_dir / "eval_03_decomposed.json"),
        "fusion_eval_json": str(output_dir / "eval_04_fusion.json"),
        "manifest_json": str(output_dir / "experiment_manifest.json"),
    }

    if not args.skip_style:
        command = [
            py,
            "scripts/run_worlddiffsim_pairwise_resume.py" if args.style_resume else "scripts/rank_worlddiffsim_pairwise.py",
            "--worlds_json",
            args.worlds_json,
            "--queries_json",
            args.queries_json,
            "--output_csv",
            outputs["style_csv"],
            "--output_detail_csv",
            outputs["style_detail_csv"],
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
            outputs["style_cache_csv"],
        ]
        if args.style_resume:
            command.extend(
                [
                    "--chunk_pairs",
                    str(args.style_chunk_pairs),
                    "--max_rounds",
                    str(args.style_max_rounds),
                    "--max_failed_starts",
                    str(args.style_max_failed_starts),
                ]
            )
        optional_arg(command, "--limit_queries", args.limit_queries)
        optional_arg(command, "--limit_refs_per_world", args.limit_refs_per_world)
        optional_arg(command, "--only_character_id", args.only_character_id)
        run_command(command, args.dry_run)

    if args.run_semantic_only:
        command = [
            py,
            "scripts/vlm_extract_query_attributes.py",
            "--queries_json",
            args.queries_json,
            "--output_json",
            outputs["query_attributes_json"],
            "--output_csv",
            outputs["query_attributes_csv"],
            "--flat_output_csv",
            outputs["query_attributes_flat_csv"],
            "--flat_output_jsonl",
            outputs["query_attributes_flat_jsonl"],
            "--provider",
            args.vlm_provider,
            "--api_key_env",
            args.api_key_env,
            "--cache_json",
            outputs["attribute_cache_json"],
            "--prompt_protocol",
            args.prompt_protocol,
        ]
        optional_arg(command, "--model", args.model)
        optional_arg(command, "--base_url", args.base_url)
        optional_arg(command, "--prompt_file", args.prompt_file)
        optional_arg(command, "--limit_queries", args.limit_queries)
        run_command(command, args.dry_run)

        command = [
            py,
            "scripts/score_worlddiffsim_semantic.py",
            "--query_attributes_json",
            outputs["query_attributes_json"],
            "--world_cards_json",
            args.world_cards_json,
            "--output_csv",
            outputs["semantic_csv"],
            "--output_json",
            outputs["semantic_json"],
            "--provider",
            args.semantic_provider,
            "--api_key_env",
            args.api_key_env,
            "--cache_json",
            outputs["semantic_cache_json"],
        ]
        optional_arg(command, "--model", args.model)
        optional_arg(command, "--base_url", args.base_url)
        run_command(command, args.dry_run)

    if not args.skip_joint:
        command = [
            py,
            "scripts/vlm_joint_world_judge.py",
            "--queries_json",
            args.queries_json,
            "--world_cards_json",
            args.world_cards_json,
            "--worlds_json",
            args.worlds_json,
            "--output_csv",
            outputs["joint_csv"],
            "--output_json",
            outputs["joint_json"],
            "--provider",
            args.vlm_provider,
            "--api_key_env",
            args.api_key_env,
            "--num_reference_images",
            str(args.num_reference_images),
            "--max_query_images",
            str(args.max_query_images),
            "--max_tokens",
            str(args.joint_max_tokens),
            "--request_timeout",
            str(args.request_timeout),
            "--cache_json",
            outputs["joint_cache_json"],
            "--prompt_protocol",
            args.prompt_protocol,
        ]
        optional_arg(command, "--model", args.model)
        optional_arg(command, "--base_url", args.base_url)
        optional_arg(command, "--prompt_file", args.prompt_file)
        optional_arg(command, "--limit_queries", args.limit_queries)
        run_command(command, args.dry_run)

        command = [
            py,
            "scripts/rank_vlm_scores.py",
            "--score_csv",
            outputs["joint_csv"],
            "--queries_json",
            args.queries_json,
            "--output_csv",
            outputs["joint_ranking_csv"],
            "--output_json",
            outputs["joint_ranking_json"],
            "--score_column",
            "compatible_score",
        ]
        optional_arg(command, "--unknown_threshold", args.unknown_threshold)
        run_command(command, args.dry_run)

    if not args.skip_decomposed:
        command = [
            py,
            "scripts/vlm_decomposed_world_judge.py",
            "--queries_json",
            args.queries_json,
            "--world_cards_json",
            args.world_cards_json,
            "--worlds_json",
            args.worlds_json,
            "--output_csv",
            outputs["decomposed_csv"],
            "--output_json",
            outputs["decomposed_json"],
            "--provider",
            args.vlm_provider,
            "--api_key_env",
            args.api_key_env,
            "--num_reference_images",
            str(args.num_reference_images),
            "--max_query_images",
            str(args.max_query_images),
            "--max_tokens",
            str(args.joint_max_tokens),
            "--request_timeout",
            str(args.request_timeout),
            "--cache_json",
            outputs["decomposed_cache_json"],
            "--prompt_protocol",
            args.prompt_protocol,
            "--alpha",
            str(args.alpha),
            "--beta",
            str(args.beta),
        ]
        optional_arg(command, "--model", args.model)
        optional_arg(command, "--base_url", args.base_url)
        optional_arg(command, "--prompt_file", args.prompt_file)
        optional_arg(command, "--limit_queries", args.limit_queries)
        run_command(command, args.dry_run)

        command = [
            py,
            "scripts/rank_vlm_scores.py",
            "--score_csv",
            outputs["decomposed_csv"],
            "--queries_json",
            args.queries_json,
            "--output_csv",
            outputs["decomposed_ranking_csv"],
            "--output_json",
            outputs["decomposed_ranking_json"],
            "--score_column",
            "decomposed_score",
        ]
        optional_arg(command, "--unknown_threshold", args.unknown_threshold)
        run_command(command, args.dry_run)

    if not args.skip_fusion:
        command = [
            py,
            "scripts/fuse_worlddiffsim_scores.py",
            "--style_csv",
            outputs["style_csv"],
            "--semantic_csv",
            outputs["decomposed_csv"],
            "--output_csv",
            outputs["fusion_csv"],
            "--output_json",
            outputs["fusion_json"],
            "--alpha",
            str(args.alpha),
            "--beta",
            str(args.beta),
        ]
        command.extend(["--semantic_score_column", "semantic_score"])
        optional_arg(command, "--unknown_threshold", args.unknown_threshold)
        run_command(command, args.dry_run)

    eval_jobs = [
        (outputs["style_csv"], outputs["style_eval_json"]),
        (outputs["joint_ranking_csv"], outputs["joint_eval_json"]),
        (outputs["decomposed_ranking_csv"], outputs["decomposed_eval_json"]),
        (outputs["fusion_csv"], outputs["fusion_eval_json"]),
    ]
    for ranking_csv, eval_json in eval_jobs:
        if os.path.exists(ranking_csv):
            command = [
                py,
                "scripts/evaluate_worldcompat_benchmark.py",
                "--ranking_csv",
                ranking_csv,
                "--queries_json",
                args.queries_json,
                "--output_json",
                eval_json,
                "--group_by_mismatch_type",
            ]
            run_command(command, args.dry_run)

    write_manifest(Path(outputs["manifest_json"]), args, outputs)
    print(f"\nExperiment manifest: {outputs['manifest_json']}", flush=True)


if __name__ == "__main__":
    main()
