from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Dict

import torch

from worlddiffsim.feature_extractor import DiffSimFeatureExtractor
from worlddiffsim.src.utils.io import ensure_dir, read_csv


def safe_image_id(image_path: str) -> str:
    digest = hashlib.sha1(image_path.encode("utf-8")).hexdigest()[:16]
    stem = Path(image_path).stem
    safe_stem = "".join(ch if ch.isalnum() else "_" for ch in stem).strip("_") or "image"
    return f"{safe_stem}_{digest}"


def cache_path_for_row(row: Dict[str, str], feature_cache: str) -> str:
    return str(Path(feature_cache) / f"{safe_image_id(row['image_path'])}.pt")


def cache_features(
    metadata: str,
    feature_cache: str,
    image_size: int = 512,
    target_block: str = "up_blocks",
    target_layer: int = 0,
    target_step: int = 600,
    seed: int = 2334,
    device: str = "cuda",
    feature_type: str = "query",
    overwrite: bool = False,
) -> None:
    ensure_dir(feature_cache)
    rows = read_csv(metadata)
    effective_layer = target_layer
    if target_block == "up_blocks" and target_layer == 0:
        effective_layer = 1
        print("Remapping up_blocks target_layer=0 to attention-bearing layer 1.")

    extractor = DiffSimFeatureExtractor(
        target_block=target_block,
        target_layer=effective_layer,
        target_step=target_step,
        image_size=image_size,
        seed=seed,
        device=device,
        feature_type=feature_type,
    )
    for index, row in enumerate(rows, start=1):
        out_path = cache_path_for_row(row, feature_cache)
        if os.path.exists(out_path) and not overwrite:
            print(f"[{index}/{len(rows)}] skip {out_path}")
            continue
        feature = torch.as_tensor(
            extractor.extract_embedding(row["image_path"], pooling="mean_std", normalize=True),
            dtype=torch.float32,
        ).flatten()
        print(f"[{index}/{len(rows)}] feature_dim={feature.numel()} {row['image_path']}")
        payload = {
            "image_path": row["image_path"],
            "feature": feature.cpu(),
            "world_id": row["world_id"],
            "character_id": row["character_id"],
            "split": row["split"],
        }
        torch.save(payload, out_path)
        print(f"[{index}/{len(rows)}] saved {out_path}")
