from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict, List


REQUIRED_WORLD_CARD_FIELDS = [
    "world_id",
    "world_name",
    "setting_summary",
    "visual_style",
    "semantic_rules",
]

REQUIRED_SEMANTIC_RULE_FIELDS = [
    "allowed_attributes",
    "unlikely_attributes",
    "forbidden_attributes",
    "technology_level",
    "power_system",
    "common_scenes",
]


def load_world_cards(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if isinstance(data, dict):
        if "world_cards" in data:
            data = data["world_cards"]
        elif "worlds" in data:
            data = data["worlds"]
    if not isinstance(data, list):
        raise ValueError(f"world_cards_json must be a list or contain 'world_cards': {path}")
    cards = [dict(row) for row in data]
    validate_world_cards(cards)
    return cards


def load_world_card_file(path: str) -> List[Dict[str, Any]]:
    """Load one JSON file that may contain a single card, a list, or {"world_cards": [...]}."""
    with open(path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if isinstance(data, dict) and all(field in data for field in REQUIRED_WORLD_CARD_FIELDS):
        cards = [dict(data)]
    elif isinstance(data, dict) and "world_cards" in data:
        cards = [dict(row) for row in data["world_cards"]]
    elif isinstance(data, list):
        cards = [dict(row) for row in data]
    else:
        raise ValueError(f"World card file must contain a card object or card list: {path}")
    validate_world_cards(cards)
    return cards


def load_world_cards_dir(path: str) -> List[Dict[str, Any]]:
    root = Path(path)
    if not root.is_dir():
        raise NotADirectoryError(f"world_cards_dir not found: {path}")
    cards: List[Dict[str, Any]] = []
    for json_path in sorted(root.rglob("*.json")):
        try:
            cards.extend(load_world_card_file(str(json_path)))
        except ValueError as exc:
            warnings.warn(f"Skipping non-world-card JSON {json_path}: {exc}")
    if not cards:
        raise FileNotFoundError(f"No world card JSON files found under: {path}")
    validate_world_cards(cards)
    return cards


def validate_world_cards(cards: List[Dict[str, Any]]) -> None:
    if not isinstance(cards, list):
        raise ValueError("World cards must be a list.")

    seen_world_ids: set[str] = set()
    for idx, card in enumerate(cards):
        if not isinstance(card, dict):
            raise ValueError(f"world_cards[{idx}] must be a JSON object.")

        missing = [field for field in REQUIRED_WORLD_CARD_FIELDS if field not in card]
        if missing:
            raise ValueError(f"world_cards[{idx}] missing required fields: {missing}")

        world_id = str(card.get("world_id", "")).strip()
        if not world_id:
            raise ValueError(f"world_cards[{idx}].world_id must be a non-empty string.")
        if world_id in seen_world_ids:
            raise ValueError(f"Duplicate world_id in world cards: {world_id}")
        seen_world_ids.add(world_id)

        if not isinstance(card.get("visual_style"), dict):
            raise ValueError(f"world_cards[{idx}] {world_id}: visual_style must be an object.")
        semantic_rules = card.get("semantic_rules")
        if not isinstance(semantic_rules, dict):
            raise ValueError(f"world_cards[{idx}] {world_id}: semantic_rules must be an object.")
        missing_rules = [field for field in REQUIRED_SEMANTIC_RULE_FIELDS if field not in semantic_rules]
        if missing_rules:
            raise ValueError(f"world_cards[{idx}] {world_id}: semantic_rules missing fields: {missing_rules}")

        for field in ["allowed_attributes", "unlikely_attributes", "forbidden_attributes", "common_scenes"]:
            value = semantic_rules.get(field)
            if not isinstance(value, list):
                raise ValueError(f"world_cards[{idx}] {world_id}: semantic_rules.{field} must be a list.")


def get_world_card_map(cards: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    validate_world_cards(cards)
    return {str(card["world_id"]): card for card in cards}


def load_world_card_map(path: str) -> Dict[str, Dict[str, Any]]:
    return get_world_card_map(load_world_cards(path))


def world_cards_path_exists(path: str) -> bool:
    return Path(path).exists()
