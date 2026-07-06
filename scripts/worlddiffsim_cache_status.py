from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set, Tuple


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
    if not cache_csv or not Path(cache_csv).exists():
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


def query_id(query: Dict[str, Any]) -> str:
    return str(query.get("character_id", query.get("query_id", ""))).strip()


def count_query_done(cache_keys: Iterable[Tuple[str, ...]], query_images: Set[str], refs: Set[str]) -> int:
    return sum(1 for key in cache_keys if key[0] in query_images and key[1] in refs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Report WorldDiffSim cache completion without importing torch.")
    parser.add_argument("--worlds_json", required=True)
    parser.add_argument("--queries_json", required=True)
    parser.add_argument("--cache_csv", required=True)
    parser.add_argument("--character_id")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    refs = valid_refs(args.worlds_json)
    queries = load_json_list(args.queries_json, "queries")
    cache_keys = load_cache_keys(args.cache_csv)
    rows: List[Dict[str, Any]] = []
    for query in queries:
        cid = query_id(query)
        if args.character_id and cid != args.character_id:
            continue
        images = valid_query_images(query)
        expected = len(images) * len(refs)
        done = count_query_done(cache_keys, images, refs)
        rows.append({"character_id": cid, "done": done, "expected": expected})
    result = {
        "total_done": sum(row["done"] for row in rows),
        "total_expected": sum(row["expected"] for row in rows),
        "queries": rows,
    }
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
