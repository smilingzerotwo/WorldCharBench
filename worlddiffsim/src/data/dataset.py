from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import torch
from torch.utils.data import Dataset

from worlddiffsim.src.features.cache_features import cache_path_for_row
from worlddiffsim.src.utils.io import read_csv


def build_world_label_map(rows: Iterable[Dict[str, str]]) -> Dict[str, int]:
    worlds = sorted({row["world_id"] for row in rows})
    return {world: idx for idx, world in enumerate(worlds)}


class CachedFeatureDataset(Dataset):
    def __init__(
        self,
        metadata: str,
        feature_cache: str,
        splits: Iterable[str],
        world_label_map: Dict[str, int] | None = None,
    ):
        split_set = set(splits)
        self.rows = [row for row in read_csv(metadata) if row["split"] in split_set]
        self.feature_cache = feature_cache
        self.world_label_map = world_label_map or build_world_label_map(read_csv(metadata))
        self.items: List[Tuple[Dict[str, str], str]] = []
        for row in self.rows:
            path = cache_path_for_row(row, feature_cache)
            if Path(path).exists():
                self.items.append((row, path))
            else:
                raise FileNotFoundError(f"Missing cached feature: {path}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Dict[str, object]:
        row, path = self.items[index]
        payload = torch.load(path, map_location="cpu")
        return {
            "feature": payload["feature"].float().flatten(),
            "label": torch.tensor(self.world_label_map[row["world_id"]], dtype=torch.long),
            "world_id": row["world_id"],
            "character_id": row["character_id"],
            "image_path": row["image_path"],
            "split": row["split"],
        }
