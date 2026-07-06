from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Dict, List

import torch

from worlddiffsim.feature_extractor import DiffSimFeatureExtractor
from worlddiffsim.src.data.dataset import CachedFeatureDataset
from worlddiffsim.src.evaluation.eval_worlddiffsim_sup import _encode, _score_world
from worlddiffsim.src.models.worlddiffsim_sup import WorldDiffSimSupModel
from worlddiffsim.src.utils.device import resolve_device
from worlddiffsim.src.utils.io import ensure_dir, read_json, write_csv, write_json


def _load_query_manifest(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows: List[dict] = []
    for item_idx, item in enumerate(data):
        character_id = str(item.get("character_id", item.get("query_id", f"query_{item_idx}")))
        query_id = str(item.get("query_id", character_id))
        true_world = str(item.get("world_id", item.get("true_world", "")))
        for image_idx, image_path in enumerate(item.get("image_paths", [])):
            rows.append(
                {
                    "query_id": f"{query_id}_{image_idx}" if len(item.get("image_paths", [])) > 1 else query_id,
                    "character_id": character_id,
                    "image_path": image_path,
                    "true_world": true_world,
                }
            )
    return rows


def _effective_target_layer(target_block: str, target_layer: int) -> int:
    if target_block == "up_blocks" and target_layer == 0:
        print("Remapping up_blocks target_layer=0 to attention-bearing layer 1.")
        return 1
    return target_layer


@torch.no_grad()
def _encode_queries(
    model: WorldDiffSimSupModel,
    query_rows: List[dict],
    torch_device: torch.device,
    image_size: int,
    target_block: str,
    target_layer: int,
    target_step: int,
    seed: int,
    extractor_device: str,
    feature_type: str,
) -> List[dict]:
    extractor = DiffSimFeatureExtractor(
        target_block=target_block,
        target_layer=_effective_target_layer(target_block, target_layer),
        target_step=target_step,
        image_size=image_size,
        seed=seed,
        device=extractor_device,
        feature_type=feature_type,
    )

    rows: List[dict] = []
    model.eval()
    for index, row in enumerate(query_rows, start=1):
        feature = torch.as_tensor(
            extractor.extract_embedding(row["image_path"], pooling="mean_std", normalize=True),
            dtype=torch.float32,
        ).flatten()
        embedding, _ = model(feature.unsqueeze(0).to(torch_device))
        rows.append({**row, "embedding": embedding.squeeze(0).cpu()})
        print(f"[{index}/{len(query_rows)}] query_feature_dim={feature.numel()} {row['image_path']}")
    return rows


def rank_queries_sup(
    queries: str,
    metadata: str,
    feature_cache: str,
    checkpoint: str,
    world_label_map: str,
    output_dir: str,
    reference_split: str = "train",
    scoring: str = "topk",
    top_k: int = 5,
    image_size: int = 512,
    target_block: str = "up_blocks",
    target_layer: int = 0,
    target_step: int = 600,
    seed: int = 2334,
    device: str = "auto",
    extractor_device: str = "cuda",
    feature_type: str = "query",
) -> None:
    ensure_dir(output_dir)
    label_map: Dict[str, int] = read_json(world_label_map)
    ckpt = torch.load(checkpoint, map_location="cpu")
    model = WorldDiffSimSupModel(
        in_dim=int(ckpt["in_dim"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        embed_dim=int(ckpt["embed_dim"]),
        num_worlds=int(ckpt["num_worlds"]),
    )
    model.load_state_dict(ckpt["model_state"])
    torch_device = resolve_device(device)
    model.to(torch_device)

    ref_dataset = CachedFeatureDataset(metadata, feature_cache, [reference_split], label_map)
    refs = _encode(model, ref_dataset, torch_device)
    refs_by_world: Dict[str, List[dict]] = defaultdict(list)
    for ref in refs:
        refs_by_world[ref["world_id"]].append(ref)

    query_rows = _load_query_manifest(queries)
    encoded_queries = _encode_queries(
        model,
        query_rows,
        torch_device,
        image_size,
        target_block,
        target_layer,
        target_step,
        seed,
        extractor_device,
        feature_type,
    )

    detail_rows: List[dict] = []
    json_rows: List[dict] = []
    for query in encoded_queries:
        scores_by_world = []
        matched_by_world = {}
        for world_id, world_refs in refs_by_world.items():
            filtered_refs = [row for row in world_refs if row["character_id"] != query["character_id"]]
            if not filtered_refs:
                continue
            score, matched = _score_world(query["embedding"], filtered_refs, scoring, top_k)
            scores_by_world.append({"world_id": world_id, "score": score})
            matched_by_world[world_id] = matched

        scores_by_world.sort(key=lambda row: row["score"], reverse=True)
        predicted = scores_by_world[0]["world_id"] if scores_by_world else ""
        top_matches = matched_by_world.get(predicted, [])
        true_world = query.get("true_world", "")
        rank = ""
        if true_world:
            rank = next((idx + 1 for idx, row in enumerate(scores_by_world) if row["world_id"] == true_world), "")

        row = {
            "query_id": query["query_id"],
            "query_image_path": query["image_path"],
            "character_id": query["character_id"],
            "true_world": true_world,
            "predicted_world": predicted,
            "rank_of_true_world": rank,
            "scores_by_world": json.dumps(scores_by_world, ensure_ascii=False),
            "top_matched_reference_images": json.dumps(top_matches, ensure_ascii=False),
        }
        detail_rows.append(row)
        json_rows.append(
            {
                **{k: v for k, v in row.items() if k not in {"scores_by_world", "top_matched_reference_images"}},
                "scores_by_world": scores_by_world,
                "top_matched_reference_images": top_matches,
            }
        )

    summary = {
        "num_queries": len(detail_rows),
        "reference_split": reference_split,
        "scoring": scoring,
        "top_k": top_k,
        "world_reference_counts": {world_id: len(rows) for world_id, rows in refs_by_world.items()},
    }
    write_json(os.path.join(output_dir, "summary.json"), summary)
    write_json(os.path.join(output_dir, "query_rankings.json"), json_rows)
    write_csv(
        os.path.join(output_dir, "query_rankings.csv"),
        detail_rows,
        [
            "query_id",
            "query_image_path",
            "character_id",
            "true_world",
            "predicted_world",
            "rank_of_true_world",
            "scores_by_world",
            "top_matched_reference_images",
        ],
    )
    print(json.dumps({"summary": summary, "results": json_rows}, ensure_ascii=False, indent=2))
