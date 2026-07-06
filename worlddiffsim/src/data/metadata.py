from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def safe_world_id(name: str) -> str:
    value = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()
    return value or "world"


def infer_character_id(path: Path) -> str:
    stem = path.stem
    for sep in ("_", "-"):
        if sep in stem:
            first = stem.split(sep)[0]
            if first:
                return first
    return stem


def build_metadata_rows(
    data_root: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
) -> List[Dict[str, str]]:
    root = Path(data_root)
    rows: List[Dict[str, str]] = []
    if not root.exists():
        raise FileNotFoundError(f"data_root not found: {data_root}")

    for world_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        world_id = safe_world_id(world_dir.name)
        images = sorted([p for p in world_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS])
        character_to_images: Dict[str, List[Path]] = {}
        for image in images:
            character_to_images.setdefault(infer_character_id(image), []).append(image)

        characters = sorted(character_to_images)
        num_chars = len(characters)
        train_cut = max(1, int(num_chars * train_ratio)) if num_chars else 0
        val_cut = train_cut + int(num_chars * val_ratio)
        if num_chars >= 3 and val_cut <= train_cut:
            val_cut = train_cut + 1

        for idx, character_id in enumerate(characters):
            if idx < train_cut:
                split = "train"
            elif idx < val_cut:
                split = "val"
            else:
                split = "test"
            for image in character_to_images[character_id]:
                rows.append(
                    {
                        "image_path": os.path.normpath(str(image)).replace("\\", "/"),
                        "world_id": world_id,
                        "character_id": character_id,
                        "split": split,
                    }
                )
    return rows
