from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import warnings
import types
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# DiffSim does not need torch.compile. On this Windows/CUDA setup, importing
# torch inductor/dynamo paths can crash the native process before Python can
# raise an exception, so keep them disabled for this batch ranking script.
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

if os.name == "nt" and os.environ.get("WORLDDIFFSIM_ALLOW_WINDOWS_TORCH") != "1":
    raise SystemExit(
        "Refusing to run local WorldDiffSim/PyTorch on Windows because this host has triggered "
        "kernel bugchecks while running DiffSim (0x0000000a and 0x000000f7). "
        "Use scripts/rank_worlddiffsim_from_cache.py for cache-only ranking, or run this stage "
        "on Linux/WSL/cloud GPU. To override at your own risk, set WORLDDIFFSIM_ALLOW_WINDOWS_TORCH=1."
    )

if os.name == "nt":
    try:
        import ctypes

        SEM_FAILCRITICALERRORS = 0x0001
        SEM_NOGPFAULTERRORBOX = 0x0002
        SEM_NOOPENFILEERRORBOX = 0x8000
        ctypes.windll.kernel32.SetErrorMode(
            SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX
        )
    except Exception:
        pass


CACHE_FIELDS = [
    "query_image",
    "reference_image",
    "target_block",
    "target_layer",
    "target_step",
    "feature_type",
    "similarity",
    "image_size",
    "seed",
    "pairwise_score",
]

DETAIL_FIELDS = [
    "character_id",
    "gt_world_id",
    "query_image",
    "world_id",
    "reference_image",
    "pairwise_score",
]

OUTPUT_FIELDS = [
    "character_id",
    "query_id",
    "gt_world_id",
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


@dataclass(frozen=True)
class PairKey:
    query_image: str
    reference_image: str
    target_block: str
    target_layer: str
    target_step: str
    feature_type: str
    similarity: str
    image_size: str
    seed: str

    def as_tuple(self) -> Tuple[str, ...]:
        return (
            self.query_image,
            self.reference_image,
            self.target_block,
            self.target_layer,
            self.target_step,
            self.feature_type,
            self.similarity,
            self.image_size,
            self.seed,
        )


def ensure_dir_for_file(path: str) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)


def load_json_list(path: str, key: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if isinstance(data, dict) and key in data:
        data = data[key]
    if not isinstance(data, list):
        raise ValueError(f"{path} must be a JSON list or contain a '{key}' list.")
    return [dict(row) for row in data]


def load_worlds(path: str, limit_refs_per_world: Optional[int]) -> List[Dict[str, Any]]:
    worlds = load_json_list(path, "worlds")
    normalized = []
    for idx, world in enumerate(worlds):
        if "reference_images" not in world and "ref_images" in world:
            world["reference_images"] = world["ref_images"]
        world_id = str(world.get("world_id", "")).strip()
        if not world_id:
            warnings.warn(f"Skipping worlds[{idx}] because world_id is empty.")
            continue
        refs = world.get("reference_images", [])
        if not isinstance(refs, list):
            warnings.warn(f"Skipping world {world_id}: reference_images is not a list.")
            continue
        refs = [str(path) for path in refs if str(path).strip()]
        if limit_refs_per_world is not None:
            refs = refs[: max(0, limit_refs_per_world)]
        normalized.append(
            {
                "world_id": world_id,
                "world_name": world.get("world_name", world_id),
                "reference_images": refs,
            }
        )
    return normalized


def load_queries(path: str, limit_queries: Optional[int]) -> List[Dict[str, Any]]:
    queries = load_json_list(path, "queries")
    normalized = []
    for idx, query in enumerate(queries):
        character_id = str(query.get("character_id", query.get("query_id", f"query_{idx}"))).strip()
        image_paths = query.get("image_paths", [])
        if not isinstance(image_paths, list):
            warnings.warn(f"Skipping query {character_id}: image_paths is not a list.")
            continue
        image_paths = [str(path) for path in image_paths if str(path).strip()]
        normalized.append(
            {
                "character_id": character_id,
                "query_id": str(query.get("query_id", character_id)),
                "gt_world_id": str(query.get("gt_world_id", query.get("world_id", "unknown"))),
                "image_paths": image_paths,
            }
        )
    if limit_queries is not None:
        normalized = normalized[: max(0, limit_queries)]
    return normalized


def filter_queries(queries: List[Dict[str, Any]], only_character_id: str) -> List[Dict[str, Any]]:
    if not only_character_id:
        return queries
    selected = [query for query in queries if query["character_id"] == only_character_id]
    if not selected:
        warnings.warn(f"No query matched --only_character_id {only_character_id!r}.")
    return selected


def resolve_device(device: str) -> str:
    if device != "auto":
        return device

    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def install_torch_dynamo_stub() -> None:
    """Prevent diffusers from importing torch._dynamo on this Windows stack.

    diffusers only needs torch._dynamo.allow_in_graph as an optional decorator
    in this path. Importing real torch._dynamo has caused native crashes on this
    host, so provide the tiny surface diffusers checks for.
    """
    if "torch._dynamo" in sys.modules:
        return
    dynamo_stub = types.ModuleType("torch._dynamo")

    def allow_in_graph(obj: Any) -> Any:
        return obj

    def disable(fn: Any = None, recursive: bool = True) -> Any:
        if fn is None:
            def decorator(obj: Any) -> Any:
                return obj

            return decorator
        return fn

    dynamo_stub.allow_in_graph = allow_in_graph  # type: ignore[attr-defined]
    dynamo_stub.disable = disable  # type: ignore[attr-defined]
    dynamo_stub.eval_frame = types.SimpleNamespace(OptimizedModule=type("_NeverOptimizedModule", (), {}))  # type: ignore[attr-defined]
    dynamo_stub.__path__ = []  # type: ignore[attr-defined]
    sys.modules["torch._dynamo"] = dynamo_stub
    utils_stub = types.ModuleType("torch._dynamo.utils")

    def is_compile_supported(*args: Any, **kwargs: Any) -> bool:
        return False

    utils_stub.is_compile_supported = is_compile_supported  # type: ignore[attr-defined]
    sys.modules["torch._dynamo.utils"] = utils_stub
    try:
        import torch

        torch._dynamo = dynamo_stub  # type: ignore[attr-defined]
    except Exception:
        pass


def normalize_path_for_key(path: str) -> str:
    if path is None:
        raise ValueError("path is None")
    path = str(path).strip()
    if not path:
        raise ValueError("path is empty")
    return os.path.normpath(path).replace("\\", "/")


def build_pair_key(
    query_image: str,
    reference_image: str,
    args: argparse.Namespace,
) -> PairKey:
    return PairKey(
        query_image=normalize_path_for_key(query_image),
        reference_image=normalize_path_for_key(reference_image),
        target_block=str(args.target_block),
        target_layer=str(args.target_layer),
        target_step=str(args.target_step),
        feature_type=str(args.feature_type),
        similarity=str(args.similarity),
        image_size=str(args.image_size),
        seed=str(args.seed),
    )


def load_cache(path: Optional[str]) -> Dict[Tuple[str, ...], float]:
    if not path or not os.path.exists(path):
        return {}
    cache: Dict[Tuple[str, ...], float] = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                key = (
                    normalize_path_for_key(row["query_image"]),
                    normalize_path_for_key(row["reference_image"]),
                    str(row["target_block"]),
                    str(row["target_layer"]),
                    str(row["target_step"]),
                    str(row["feature_type"]),
                    str(row["similarity"]),
                    str(row["image_size"]),
                    str(row["seed"]),
                )
                cache[key] = float(row["pairwise_score"])
            except (KeyError, TypeError, ValueError) as exc:
                warnings.warn(f"Skipping malformed cache row in {path}: {exc}")
    return cache


def append_cache_row(path: Optional[str], key: PairKey, score: float) -> None:
    if not path:
        return
    ensure_dir_for_file(path)
    file_exists = os.path.exists(path) and os.path.getsize(path) > 0
    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CACHE_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "query_image": key.query_image,
                "reference_image": key.reference_image,
                "target_block": key.target_block,
                "target_layer": key.target_layer,
                "target_step": key.target_step,
                "feature_type": key.feature_type,
                "similarity": key.similarity,
                "image_size": key.image_size,
                "seed": key.seed,
                "pairwise_score": f"{score:.10f}",
            }
        )


def compute_pairwise_score(
    diffsim_model: Any,
    query_image: str,
    reference_image: str,
    args: argparse.Namespace,
    device: str,
) -> float:
    # feature_type is kept in the CLI/cache key for experiment bookkeeping.
    # The original DiffSim pairwise API compares attention outputs directly and
    # does not expose query/key/value selection.
    score = diffsim_model.diffsim(
        image_A=query_image,
        image_B=reference_image,
        img_size=args.image_size,
        prompt="High quality image",
        target_block=args.target_block,
        target_layer=args.target_layer,
        target_step=args.target_step,
        ip_adapter=False,
        seed=args.seed,
        device=device,
        similarity=args.similarity,
    )
    if hasattr(score, "detach"):
        score = score.detach().cpu().item()
    return float(score)


def ranking_value(raw_score: float, similarity: str) -> float:
    if similarity == "cosine":
        return raw_score
    # DiffSim's non-cosine branch is MSE, where smaller means more similar.
    return -raw_score


def topk_mean(scores: Iterable[float], topk: int) -> Optional[float]:
    values = sorted([float(score) for score in scores], reverse=True)
    if not values:
        return None
    k = min(max(int(topk), 1), len(values))
    return float(sum(values[:k]) / k)


def aggregate_world_score(scores_by_query: List[List[float]], query_agg: str, topk: int) -> Optional[float]:
    flat = [score for scores in scores_by_query for score in scores]
    if not flat:
        return None
    if query_agg == "max":
        return float(max(flat))
    if query_agg == "per_query_topk_mean":
        per_query = [topk_mean(scores, topk) for scores in scores_by_query if scores]
        per_query = [score for score in per_query if score is not None]
        if not per_query:
            return None
        return float(sum(per_query) / len(per_query))
    return topk_mean(flat, topk)


def write_csv(path: str, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    ensure_dir_for_file(path)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def summarize(rows: List[Dict[str, Any]], worlds: List[Dict[str, Any]]) -> Dict[str, Any]:
    known_world_ids = {world["world_id"] for world in worlds}
    eval_rows = [
        row
        for row in rows
        if row.get("gt_world_id") not in ("", "unknown") and row.get("gt_world_id") in known_world_ids and row.get("rank_of_gt") not in ("", -1)
    ]
    ranks = [int(row["rank_of_gt"]) for row in eval_rows]
    margins = [float(row["margin"]) for row in rows if row.get("margin") not in ("", None)]
    return {
        "num_queries": len(rows),
        "num_worlds": len(worlds),
        "num_eval_queries": len(eval_rows),
        "top1_accuracy": (sum(1 for rank in ranks if rank == 1) / len(ranks)) if ranks else None,
        "mean_rank": (sum(ranks) / len(ranks)) if ranks else None,
        "mrr": (sum(1.0 / rank for rank in ranks) / len(ranks)) if ranks else None,
        "mean_margin": (sum(margins) / len(margins)) if margins else None,
    }


def run(args: argparse.Namespace) -> None:
    worlds = load_worlds(args.worlds_json, args.limit_refs_per_world)
    queries = load_queries(args.queries_json, args.limit_queries)
    queries = filter_queries(queries, args.only_character_id)
    cache = load_cache(args.cache_csv)
    device = resolve_device(args.device)
    if os.environ.get("WORLDDIFFSIM_STUB_DYNAMO") == "1":
        install_torch_dynamo_stub()

    from diffsim.diffsim import DiffSim

    diffsim_model = DiffSim(device=device, ip_adapter=False)

    output_rows: List[Dict[str, Any]] = []
    detail_rows: List[Dict[str, Any]] = []
    new_pairs = 0

    for query_idx, query in enumerate(queries, start=1):
        character_id = query["character_id"]
        gt_world_id = query["gt_world_id"]
        query_images = [path for path in query["image_paths"] if os.path.exists(path)]
        missing_query_images = [path for path in query["image_paths"] if not os.path.exists(path)]
        for path in missing_query_images:
            warnings.warn(f"Query image not found, skipping: {path}")
        if not query_images:
            warnings.warn(f"Skipping query {character_id}: no valid query images.")
            continue

        print(f"[{query_idx}/{len(queries)}] ranking query {character_id} with {len(query_images)} image(s)")
        ranking: List[Dict[str, Any]] = []
        for world in worlds:
            world_id = world["world_id"]
            refs = [path for path in world["reference_images"] if os.path.exists(path)]
            missing_refs = [path for path in world["reference_images"] if not os.path.exists(path)]
            for path in missing_refs:
                warnings.warn(f"Reference image not found for world {world_id}, skipping: {path}")
            if not refs:
                warnings.warn(f"World {world_id} has no valid reference images; excluding from ranking.")
                continue

            scores_by_query: List[List[float]] = []
            for query_image in query_images:
                query_scores: List[float] = []
                for ref_image in refs:
                    key = build_pair_key(query_image, ref_image, args)
                    cached_score = cache.get(key.as_tuple())
                    if cached_score is None:
                        try:
                            raw_score = compute_pairwise_score(diffsim_model, query_image, ref_image, args, device)
                        except Exception as exc:  # keep a long experiment moving.
                            warnings.warn(f"Failed pair {query_image} vs {ref_image}: {exc}")
                            continue
                        cache[key.as_tuple()] = raw_score
                        append_cache_row(args.cache_csv, key, raw_score)
                        new_pairs += 1
                        if args.max_new_pairs and new_pairs >= args.max_new_pairs:
                            print(
                                json.dumps(
                                    {
                                        "status": "partial",
                                        "reason": "max_new_pairs reached",
                                        "new_pairs": new_pairs,
                                        "cache_csv": args.cache_csv,
                                    },
                                    ensure_ascii=False,
                                    indent=2,
                                )
                            )
                            sys.stdout.flush()
                            sys.stderr.flush()
                            if os.name == "nt":
                                os._exit(0)
                            return
                    else:
                        raw_score = cached_score

                    detail_rows.append(
                        {
                            "character_id": character_id,
                            "gt_world_id": gt_world_id,
                            "query_image": normalize_path_for_key(query_image),
                            "world_id": world_id,
                            "reference_image": normalize_path_for_key(ref_image),
                            "pairwise_score": raw_score,
                        }
                    )
                    query_scores.append(ranking_value(raw_score, args.similarity))
                scores_by_query.append(query_scores)

            world_score = aggregate_world_score(scores_by_query, args.query_agg, args.topk)
            if world_score is not None:
                ranking.append({"world_id": world_id, "score": world_score})

        if not ranking:
            warnings.warn(f"Skipping query {character_id}: no valid world scores.")
            continue

        ranking.sort(key=lambda row: row["score"], reverse=True)
        top1 = ranking[0]
        top2 = ranking[1] if len(ranking) > 1 else None
        pred_world_id = top1["world_id"]
        rank_of_gt: Any = ""
        if gt_world_id and gt_world_id != "unknown":
            rank_of_gt = next((idx + 1 for idx, row in enumerate(ranking) if row["world_id"] == gt_world_id), -1)
        margin: Any = ""
        if top2 is not None:
            margin = float(top1["score"] - top2["score"])

        is_correct: Any = ""
        if gt_world_id and gt_world_id != "unknown":
            is_correct = int(pred_world_id == gt_world_id)

        output_rows.append(
            {
                "character_id": character_id,
                "query_id": query["query_id"],
                "gt_world_id": gt_world_id,
                "pred_world_id": pred_world_id,
                "predicted_world": pred_world_id,
                "rank_of_gt": rank_of_gt,
                "top1_world_id": pred_world_id,
                "top1_score": top1["score"],
                "top2_world_id": top2["world_id"] if top2 else "",
                "top2_score": top2["score"] if top2 else "",
                "margin": margin,
                "query_agg": args.query_agg,
                "topk": args.topk,
                "is_correct": is_correct,
                "ranking_json": json.dumps(ranking, ensure_ascii=False),
            }
        )

    write_csv(args.output_csv, output_rows, OUTPUT_FIELDS)
    if args.output_detail_csv:
        write_csv(args.output_detail_csv, detail_rows, DETAIL_FIELDS)

    summary = summarize(output_rows, worlds)
    summary["output_csv"] = args.output_csv
    if args.output_detail_csv:
        summary["output_detail_csv"] = args.output_detail_csv

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    sys.stdout.flush()
    sys.stderr.flush()
    if os.name == "nt" and os.environ.get("WORLDDIFFSIM_FAST_EXIT", "1") == "1":
        os._exit(0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rank worlds by original DiffSim pairwise query-reference similarity.",
    )
    parser.add_argument("--worlds_json", required=True)
    parser.add_argument("--queries_json", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--output_detail_csv", default="")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument(
        "--query_agg",
        default="all_pairs_topk",
        choices=["all_pairs_topk", "per_query_topk_mean", "max"],
    )
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--target_block", default="up_blocks")
    parser.add_argument("--target_layer", type=int, default=0)
    parser.add_argument("--target_step", type=int, default=600)
    parser.add_argument("--feature_type", default="query", choices=["query", "key", "value"])
    parser.add_argument("--similarity", default="cosine")
    parser.add_argument("--seed", type=int, default=2334)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cache_csv", default="")
    parser.add_argument("--limit_queries", type=int, default=None)
    parser.add_argument("--limit_refs_per_world", type=int, default=None)
    parser.add_argument("--only_character_id", default="")
    parser.add_argument("--max_new_pairs", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
