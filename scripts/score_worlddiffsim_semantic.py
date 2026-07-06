from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from worlddiffsim.world_cards import load_world_cards
from worlddiffsim.worldcompat_utils import (
    as_list,
    clamp01,
    flatten_attribute_terms,
    load_json_utf8,
    load_optional_cache,
    normalize_text,
    openai_compatible_chat_completion,
    parse_json_object,
    save_json_utf8,
    save_optional_cache,
    stable_cache_key,
    write_csv_utf8,
)


CSV_FIELDS = [
    "character_id",
    "world_id",
    "semantic_score",
    "attribute_score",
    "scene_score",
    "rule_score",
    "matched_evidence_json",
    "conflicting_evidence_json",
    "semantic_reason",
    "mismatch_type",
]


def load_query_attributes(path: str) -> List[Dict[str, Any]]:
    data = load_json_utf8(path)
    if not isinstance(data, list):
        raise ValueError(f"query_attributes_json must be a list: {path}")
    return [dict(row) for row in data]


def contains_match(query_terms: List[str], rule_terms: List[str]) -> List[str]:
    query_norm = [(term, normalize_text(term)) for term in query_terms]
    matches: List[str] = []
    for rule in rule_terms:
        rule_norm = normalize_text(rule)
        if not rule_norm:
            continue
        for original, qnorm in query_norm:
            if rule_norm in qnorm or qnorm in rule_norm:
                matches.append(f"{original} matches {rule}")
                break
    return matches


def infer_technology_conflict(attributes: Dict[str, Any], card: Dict[str, Any]) -> List[str]:
    conflicts: List[str] = []
    query_tech = normalize_text(str(attributes.get("technology_level", "")))
    query_fantasy = normalize_text(str(attributes.get("fantasy_level", "")))
    rules = card.get("semantic_rules", {})
    world_tech = normalize_text(str(rules.get("technology_level", "")))
    power_system = normalize_text(str(rules.get("power_system", "")))
    if "modern" in world_tech and any(token in query_tech for token in ["ancient", "medieval"]):
        conflicts.append(f"technology_level {attributes.get('technology_level')} conflicts with {rules.get('technology_level')}")
    if any(token in world_tech for token in ["ancient", "medieval"]) and "futuristic" in query_tech:
        conflicts.append(f"technology_level {attributes.get('technology_level')} conflicts with {rules.get('technology_level')}")
    if "science" in power_system and query_fantasy == "high":
        conflicts.append("high fantasy tendency conflicts with science-based power system")
    return conflicts


def rule_score(attributes: Dict[str, Any], card: Dict[str, Any]) -> Dict[str, Any]:
    rules = card.get("semantic_rules", {})
    query_terms = flatten_attribute_terms(attributes)
    allowed_matches = contains_match(query_terms, as_list(rules.get("allowed_attributes")))
    unlikely_matches = contains_match(query_terms, as_list(rules.get("unlikely_attributes")))
    forbidden_matches = contains_match(query_terms, as_list(rules.get("forbidden_attributes")))
    scene_matches = contains_match(as_list(attributes.get("scene")) + as_list(attributes.get("semantic_tags")), as_list(rules.get("common_scenes")))
    tech_conflicts = infer_technology_conflict(attributes, card)

    positive = len(allowed_matches)
    negative = len(unlikely_matches) + 2 * len(forbidden_matches) + len(tech_conflicts)
    attribute_score = clamp01(0.45 + 0.12 * positive - 0.18 * len(unlikely_matches) - 0.32 * len(forbidden_matches))
    scene_score = clamp01(0.35 + 0.18 * len(scene_matches))
    rules_score_value = clamp01(0.75 - 0.20 * len(tech_conflicts) - 0.35 * len(forbidden_matches))
    semantic_score = clamp01(0.50 * attribute_score + 0.20 * scene_score + 0.30 * rules_score_value)

    conflicts = unlikely_matches + forbidden_matches + tech_conflicts
    mismatch_type = "none"
    if forbidden_matches or tech_conflicts:
        mismatch_type = "rule_mismatch"
    elif unlikely_matches:
        mismatch_type = "attribute_mismatch"
    elif not scene_matches:
        mismatch_type = "scene_mismatch"
    if semantic_score < 0.25:
        mismatch_type = "open_world"

    return {
        "attribute_score": attribute_score,
        "scene_score": scene_score,
        "rule_score": rules_score_value,
        "semantic_score": semantic_score,
        "matched_evidence": allowed_matches + scene_matches,
        "conflicting_evidence": conflicts,
        "mismatch_type": mismatch_type,
        "reason": f"{positive} allowed matches, {negative} conflicts/penalties.",
    }


def build_llm_prompt(attributes: Dict[str, Any], card: Dict[str, Any]) -> str:
    return """
You are scoring semantic compatibility between extracted character attributes and an anonymous target world card.
Do not use franchise knowledge. Use only the JSON inputs.
Output exactly one JSON object with scores in [0, 1].

Required schema:
{
  "attribute_score": 0.0,
  "scene_score": 0.0,
  "rule_score": 0.0,
  "semantic_score": 0.0,
  "matched_evidence": [],
  "conflicting_evidence": [],
  "mismatch_type": "none/style_mismatch/attribute_mismatch/scene_mismatch/rule_mismatch/open_world",
  "reason": "..."
}

Query attributes:
%s

World card:
%s
""".strip() % (
        json.dumps(attributes, ensure_ascii=False, indent=2),
        json.dumps(card, ensure_ascii=False, indent=2),
    )


def llm_score(
    attributes: Dict[str, Any],
    card: Dict[str, Any],
    args: argparse.Namespace,
    cache: Dict[str, Any],
) -> Dict[str, Any]:
    cache_key = stable_cache_key("semantic_llm", args.model, attributes, card)
    if cache_key in cache:
        return dict(cache[cache_key])
    api_key = os.environ.get(args.api_key_env, "")
    if not api_key:
        raise ValueError(f"Environment variable {args.api_key_env} is required for provider=llm.")
    raw = openai_compatible_chat_completion(
        base_url=args.base_url,
        api_key=api_key,
        model=args.model,
        messages=[{"role": "user", "content": build_llm_prompt(attributes, card)}],
        max_tokens=900,
    )
    parsed, warning = parse_json_object(raw)
    if parsed is None:
        parsed = rule_score(attributes, card)
        parsed["reason"] = f"LLM parse failed; fell back to rule scorer. {warning}"
    parsed["raw_response"] = raw
    cache[cache_key] = parsed
    return parsed


def normalize_score_result(result: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "attribute_score": clamp01(result.get("attribute_score")),
        "scene_score": clamp01(result.get("scene_score")),
        "rule_score": clamp01(result.get("rule_score")),
        "semantic_score": clamp01(result.get("semantic_score")),
        "matched_evidence": as_list(result.get("matched_evidence")),
        "conflicting_evidence": as_list(result.get("conflicting_evidence")),
        "mismatch_type": str(result.get("mismatch_type", "none")),
        "reason": str(result.get("reason", "")),
        "raw_response": result.get("raw_response", ""),
    }


def run(args: argparse.Namespace) -> None:
    query_rows = load_query_attributes(args.query_attributes_json)
    world_cards = load_world_cards(args.world_cards_json)
    cache = load_optional_cache(args.cache_json)
    output_rows: List[Dict[str, Any]] = []
    json_rows: List[Dict[str, Any]] = []

    for query in query_rows:
        attributes = query.get("aggregated_attributes", query.get("attributes", {}))
        for card in world_cards:
            if args.provider == "rule":
                scored = rule_score(attributes, card)
            elif args.provider == "llm":
                scored = llm_score(attributes, card, args, cache)
            else:
                raise ValueError(f"Unsupported provider: {args.provider}")
            scored = normalize_score_result(scored)
            row = {
                "character_id": query["character_id"],
                "world_id": card["world_id"],
                "semantic_score": scored["semantic_score"],
                "attribute_score": scored["attribute_score"],
                "scene_score": scored["scene_score"],
                "rule_score": scored["rule_score"],
                "matched_evidence_json": json.dumps(scored["matched_evidence"], ensure_ascii=False),
                "conflicting_evidence_json": json.dumps(scored["conflicting_evidence"], ensure_ascii=False),
                "semantic_reason": scored["reason"],
                "mismatch_type": scored["mismatch_type"],
            }
            output_rows.append(row)
            json_rows.append({**row, "query_attributes": attributes, "world_card": card, "raw_response": scored["raw_response"]})

    write_csv_utf8(args.output_csv, output_rows, CSV_FIELDS)
    if args.output_json:
        save_json_utf8(args.output_json, json_rows)
    save_optional_cache(args.cache_json, cache)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score query attributes against world cards.")
    parser.add_argument("--query_attributes_json", required=True)
    parser.add_argument("--world_cards_json", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--output_json", default="")
    parser.add_argument("--provider", default="rule", choices=["rule", "llm"])
    parser.add_argument("--model", default=os.environ.get("VLM_MODEL", ""))
    parser.add_argument("--api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--base_url", default=os.environ.get("VLM_BASE_URL", ""))
    parser.add_argument("--cache_json", default="")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
