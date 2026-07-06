from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Dict, List

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from worlddiffsim.src.data.dataset import CachedFeatureDataset
from worlddiffsim.src.models.worlddiffsim_sup import WorldDiffSimSupModel
from worlddiffsim.src.utils.device import resolve_device
from worlddiffsim.src.utils.io import ensure_dir, read_json, write_csv, write_json
from worlddiffsim.src.utils.metrics import confusion_matrix, mean_reciprocal_rank, per_world_accuracy, topk_accuracy


def _collate_keep_meta(batch: List[dict]) -> dict:
    return {
        "feature": torch.stack([item["feature"] for item in batch], dim=0),
        "world_id": [item["world_id"] for item in batch],
        "character_id": [item["character_id"] for item in batch],
        "image_path": [item["image_path"] for item in batch],
    }


@torch.no_grad()
def _encode(model: WorldDiffSimSupModel, dataset: CachedFeatureDataset, device: torch.device) -> List[dict]:
    loader = DataLoader(dataset, batch_size=128, shuffle=False, collate_fn=_collate_keep_meta)
    rows: List[dict] = []
    model.eval()
    for batch in loader:
        features = batch["feature"].to(device)
        embeddings, _ = model(features)
        embeddings = embeddings.cpu()
        for idx in range(embeddings.shape[0]):
            rows.append(
                {
                    "embedding": embeddings[idx],
                    "world_id": batch["world_id"][idx],
                    "character_id": batch["character_id"][idx],
                    "image_path": batch["image_path"][idx],
                }
            )
    return rows


def _score_world(query: torch.Tensor, refs: List[dict], scoring: str, top_k: int) -> tuple[float, List[dict]]:
    ref_embeddings = torch.stack([row["embedding"] for row in refs], dim=0)
    scores = F.cosine_similarity(query.unsqueeze(0), ref_embeddings, dim=1)
    if scoring == "mean_prototype":
        # Baseline only: collapse a world's reference region to one centroid.
        proto = F.normalize(ref_embeddings.mean(dim=0), p=2, dim=0)
        score = float(F.cosine_similarity(query, proto, dim=0))
    elif scoring == "max":
        score = float(scores.max())
    else:
        # Default: keep each world as a reference embedding set and score by
        # the nearest top-k samples in that set.
        k = min(max(1, top_k), scores.numel())
        score = float(torch.topk(scores, k=k).values.mean())
    matched = []
    for idx in torch.argsort(scores, descending=True)[:top_k].tolist():
        matched.append({"image_path": refs[idx]["image_path"], "score": float(scores[idx])})
    return score, matched


def eval_worlddiffsim_sup(
    metadata: str,
    feature_cache: str,
    checkpoint: str,
    world_label_map: str,
    reference_split: str = "train",
    query_split: str = "test",
    scoring: str = "topk",
    top_k: int = 5,
    output_dir: str = "outputs/worlddiffsim_sup_eval",
    device: str = "auto",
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
    query_dataset = CachedFeatureDataset(metadata, feature_cache, [query_split], label_map)
    refs = _encode(model, ref_dataset, torch_device)
    queries = _encode(model, query_dataset, torch_device)

    refs_by_world: Dict[str, List[dict]] = defaultdict(list)
    for ref in refs:
        refs_by_world[ref["world_id"]].append(ref)

    detail_rows: List[dict] = []
    for query in queries:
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
        true_world = query["world_id"]
        rank = next((idx + 1 for idx, row in enumerate(scores_by_world) if row["world_id"] == true_world), 10**9)
        detail_rows.append(
            {
                "query_image_path": query["image_path"],
                "true_world": true_world,
                "predicted_world": predicted,
                "rank_of_true_world": rank,
                "scores_by_world": json.dumps(scores_by_world, ensure_ascii=False),
                "top_matched_reference_images": json.dumps(matched_by_world.get(predicted, []), ensure_ascii=False),
            }
        )

    ranks = [int(row["rank_of_true_world"]) for row in detail_rows]
    labels = sorted(label_map.keys())
    summary = {
        "num_queries": len(detail_rows),
        "reference_split": reference_split,
        "query_split": query_split,
        "scoring": scoring,
        "top_k": top_k,
        "world_reference_counts": {world_id: len(rows) for world_id, rows in refs_by_world.items()},
        "top1_accuracy": topk_accuracy(ranks, 1),
        "top3_accuracy": topk_accuracy(ranks, 3),
        "mrr": mean_reciprocal_rank(ranks),
        "per_world_accuracy": per_world_accuracy(detail_rows),
        "labels": labels,
        "confusion_matrix": confusion_matrix(detail_rows, labels),
    }
    write_json(os.path.join(output_dir, "summary.json"), summary)
    write_csv(
        os.path.join(output_dir, "detailed_results.csv"),
        detail_rows,
        [
            "query_image_path",
            "true_world",
            "predicted_world",
            "rank_of_true_world",
            "scores_by_world",
            "top_matched_reference_images",
        ],
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
