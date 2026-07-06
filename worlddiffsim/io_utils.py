from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict, List, Tuple

import numpy as np


def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, obj: Any) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_json(path: str) -> Any:
    return load_json(path)


def write_json(path: str, data: Any) -> None:
    save_json(path, data)


def _require_fields(rows: List[Dict[str, Any]], required: List[str], source: str) -> None:
    for idx, row in enumerate(rows):
        missing = [field for field in required if field not in row]
        if missing:
            raise ValueError(f"{source}[{idx}] missing required fields: {missing}")


def load_worlds_json(path: str) -> List[Dict[str, Any]]:
    """
    Load worlds JSON. Supports the requested list format and the older
    {"worlds": [{"ref_images": ...}]} demo format.
    """
    data = load_json(path)
    if isinstance(data, dict) and "worlds" in data:
        data = data["worlds"]
    if not isinstance(data, list):
        raise ValueError(f"worlds_json must be a list or contain a 'worlds' list: {path}")

    worlds: List[Dict[str, Any]] = []
    for row in data:
        item = dict(row)
        if "reference_images" not in item and "ref_images" in item:
            item["reference_images"] = item["ref_images"]
        item.setdefault("world_name", item.get("world_id", ""))
        worlds.append(item)

    _require_fields(worlds, ["world_id", "reference_images"], "worlds")
    for world in worlds:
        if not isinstance(world["reference_images"], list) or not world["reference_images"]:
            raise ValueError(f"World {world.get('world_id')} has no reference_images.")
    return worlds


def load_queries_json(path: str) -> List[Dict[str, Any]]:
    data = load_json(path)
    if isinstance(data, dict) and "queries" in data:
        data = data["queries"]
    if not isinstance(data, list):
        raise ValueError(f"queries_json must be a list or contain a 'queries' list: {path}")
    queries = [dict(row) for row in data]
    _require_fields(queries, ["character_id", "image_paths"], "queries")
    for query in queries:
        if not isinstance(query["image_paths"], list) or not query["image_paths"]:
            raise ValueError(f"Query {query.get('character_id')} has no image_paths.")
    return queries


def read_csv(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: str, rows: List[Dict[str, Any]], fieldnames: List[str] | None = None) -> None:
    ensure_dir(os.path.dirname(path))
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def _metadata_to_np(metadata: List[Dict[str, Any]] | None) -> np.ndarray:
    text = json.dumps(metadata or [], ensure_ascii=False)
    return np.array(text)


def _metadata_from_np(value: np.ndarray) -> List[Dict[str, Any]]:
    return json.loads(str(value.item()))


def save_embeddings_npz(
    path: str,
    embeddings: np.ndarray,
    metadata: List[Dict[str, Any]] | None = None,
) -> None:
    ensure_dir(os.path.dirname(path))
    np.savez_compressed(
        path,
        embeddings=np.asarray(embeddings, dtype=np.float32),
        metadata_json=_metadata_to_np(metadata),
    )


def load_embeddings_npz(
    path: str,
    return_metadata: bool = False,
) -> np.ndarray | Tuple[np.ndarray, List[Dict[str, Any]]]:
    data = np.load(path, allow_pickle=False)
    embeddings = data["embeddings"]
    metadata: List[Dict[str, Any]] = []
    if "metadata_json" in data:
        metadata = _metadata_from_np(data["metadata_json"])
    if return_metadata:
        return embeddings, metadata
    return embeddings


def save_prototypes_npz(
    path: str,
    prototypes: np.ndarray,
    metadata: List[Dict[str, Any]] | None = None,
) -> None:
    ensure_dir(os.path.dirname(path))
    np.savez_compressed(
        path,
        prototypes=np.asarray(prototypes, dtype=np.float32),
        metadata_json=_metadata_to_np(metadata),
    )


def load_prototypes_npz(
    path: str,
    return_metadata: bool = False,
) -> np.ndarray | Tuple[np.ndarray, List[Dict[str, Any]]]:
    data = np.load(path, allow_pickle=False)
    prototypes = data["prototypes"]
    metadata: List[Dict[str, Any]] = []
    if "metadata_json" in data:
        metadata = _metadata_from_np(data["metadata_json"])
    if return_metadata:
        return prototypes, metadata
    return prototypes
