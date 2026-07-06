from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from urllib.parse import urlparse
from typing import Any, Dict, List

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from worlddiffsim.world_cards import load_world_cards
from worlddiffsim.worldcompat_utils import (
    as_list,
    choose_reference_images,
    clamp01,
    image_to_data_url,
    load_json_list,
    load_optional_cache,
    load_queries,
    normalize_text,
    normalize_prompt_protocol_args,
    openai_compatible_chat_completion,
    parse_json_object,
    prepend_prompt_protocol,
    resolve_prompt_protocol_text,
    save_json_utf8,
    save_optional_cache,
    stable_cache_key,
    write_csv_utf8,
)


PROMPT_PROTOCOL_FILES = {
    "structured_prompt_v1": "vlm_prompts/joint_style_semantic_judge_v1.md",
    "strict_structured_prompt_v2": "vlm_prompts/joint_style_semantic_judge_v2.md",
    "strict_structured_prompt_v3": "vlm_prompts/joint_style_semantic_judge_v3.md",
}


CSV_FIELDS = [
    "character_id",
    "world_id",
    "prompt_protocol",
    "prompt_file",
    "max_query_images",
    "vlm_style_score",
    "semantic_score",
    "compatible_score",
    "final_label",
]

JOINT_OUTPUT_SCHEMA_VERSION = "joint_score_only_v1"


def limit_list(values: Any, max_items: int) -> List[str]:
    if not isinstance(values, list):
        return []
    return [str(value) for value in values[:max_items]]


def select_query_images(query: Dict[str, Any], max_query_images: int) -> List[str]:
    image_paths = query.get("image_paths", [])
    if not isinstance(image_paths, list):
        return []
    if max_query_images <= 0:
        return []
    return [str(path) for path in image_paths[:max_query_images]]


def compact_world_card(card: Dict[str, Any]) -> Dict[str, Any]:
    visual = card.get("visual_style", {}) if isinstance(card.get("visual_style"), dict) else {}
    rules = card.get("semantic_rules", {}) if isinstance(card.get("semantic_rules"), dict) else {}
    return {
        "world_id": card.get("world_id", ""),
        "world_name": "anonymous target world",
        "setting_summary": str(card.get("setting_summary", ""))[:700],
        "visual_style": {
            "line_style": str(visual.get("line_style", ""))[:220],
            "color_palette": str(visual.get("color_palette", ""))[:220],
            "character_proportion": str(visual.get("character_proportion", ""))[:220],
            "common_visual_elements": limit_list(visual.get("common_visual_elements"), 8),
        },
        "semantic_rules": {
            "allowed_attributes": limit_list(rules.get("allowed_attributes"), 8),
            "unlikely_attributes": limit_list(rules.get("unlikely_attributes"), 6),
            "forbidden_attributes": limit_list(rules.get("forbidden_attributes"), 6),
            "technology_level": str(rules.get("technology_level", ""))[:260],
            "power_system": str(rules.get("power_system", ""))[:260],
            "common_scenes": limit_list(rules.get("common_scenes"), 8),
        },
    }


def load_worlds_map(path: str) -> Dict[str, Dict[str, Any]]:
    if not path:
        return {}
    worlds = load_json_list(path, "worlds")
    normalized: Dict[str, Dict[str, Any]] = {}
    for world in worlds:
        if "reference_images" not in world and "ref_images" in world:
            world["reference_images"] = world["ref_images"]
        world_id = str(world.get("world_id", "")).strip()
        if world_id:
            normalized[world_id] = world
    return normalized


def build_joint_prompt(card: Dict[str, Any], num_refs: int, prompt_text: str = "") -> str:
    anonymous_card = compact_world_card(card)
    prompt = """
You are judging whether a query anime character is compatible with an anonymous target world profile.
Use only the target profile, visible query image, and optional reference images.
Do not rely on franchise names or outside lore.

Judge two dimensions:
1. visual style compatibility with the visual_style profile and reference images
2. semantic/world-rule compatibility with semantic_rules

Output exactly one JSON object. Scores must be in [0, 1].
Do not explain. Do not include evidence. Return scores only.

Required schema:
{
  "vlm_style_score": 0.0,
  "semantic_score": 0.0,
  "compatible_score": 0.0,
  "final_label": "compatible / partially_compatible / incompatible"
}

Reference images provided: %d

Target world profile:
%s
""".strip() % (
        num_refs,
        json.dumps(anonymous_card, ensure_ascii=False, indent=2),
    )
    return prepend_prompt_protocol(prompt_text, prompt)


def mock_joint_score(query: Dict[str, Any], card: Dict[str, Any]) -> Dict[str, Any]:
    query_text = normalize_text(" ".join(query.get("image_paths", [])) + " " + query.get("character_id", ""))
    card_text = normalize_text(json.dumps(card, ensure_ascii=False))
    token_hits = 0
    for token in ["school", "academy", "city", "electric", "dragon", "magic", "armor", "robot", "urban"]:
        if token in query_text and token in card_text:
            token_hits += 1
    style_score = clamp01(0.35 + 0.12 * token_hits)
    semantic_score = clamp01(0.35 + 0.14 * token_hits)
    compatible_score = clamp01(0.5 * style_score + 0.5 * semantic_score)
    if compatible_score >= 0.70:
        label = "compatible"
    elif compatible_score >= 0.45:
        label = "partially_compatible"
    else:
        label = "incompatible"
    return {
        "vlm_style_score": style_score,
        "semantic_score": semantic_score,
        "compatible_score": compatible_score,
        "final_label": label,
        "parse_warning": "",
        "raw_response": "",
        "schema_version": JOINT_OUTPUT_SCHEMA_VERSION,
    }


def normalize_joint_result(result: Dict[str, Any]) -> Dict[str, Any]:
    score = clamp01(result.get("compatible_score"))
    label = str(result.get("final_label", "")).strip()
    if label not in {"compatible", "partially_compatible", "incompatible"}:
        label = "compatible" if score >= 0.7 else "partially_compatible" if score >= 0.45 else "incompatible"
    return {
        "vlm_style_score": clamp01(result.get("vlm_style_score")),
        "semantic_score": clamp01(result.get("semantic_score")),
        "compatible_score": score,
        "final_label": label,
        "raw_response": result.get("raw_response", ""),
        "parse_warning": str(result.get("parse_warning", "")),
        "schema_version": JOINT_OUTPUT_SCHEMA_VERSION,
    }


def call_joint_vlm(
    query: Dict[str, Any],
    card: Dict[str, Any],
    refs: List[str],
    args: argparse.Namespace,
    cache: Dict[str, Any],
) -> Dict[str, Any]:
    prompt_text = getattr(args, "prompt_text", "")
    cache_key = stable_cache_key(
        "joint_vlm",
        args.provider,
        args.model,
        args.prompt_protocol,
        JOINT_OUTPUT_SCHEMA_VERSION,
        prompt_text,
        args.max_query_images,
        query.get("character_id"),
        select_query_images(query, args.max_query_images),
        card,
        refs,
    )
    if cache_key in cache:
        cached = dict(cache[cache_key])
        if cached.get("schema_version") == JOINT_OUTPUT_SCHEMA_VERSION and not str(cached.get("parse_warning", "")).startswith("VLM parse failed"):
            return cached
    if args.provider == "mock":
        result = mock_joint_score(query, card)
        cache[cache_key] = result
        return result
    if args.provider != "openai_compatible":
        raise ValueError(f"Unsupported provider: {args.provider}")
    if getattr(args, "server_unavailable", False):
        parsed = mock_joint_score(query, card)
        parsed["compatible_score"] = 0.0
        parsed["vlm_style_score"] = 0.0
        parsed["semantic_score"] = 0.0
        parsed["final_label"] = "incompatible"
        parsed["parse_warning"] = "VLM server unavailable at startup; wrote zero fallback and continued."
        parsed["raw_response"] = ""
        parsed["schema_version"] = JOINT_OUTPUT_SCHEMA_VERSION
        cache[cache_key] = parsed
        return parsed

    api_key = os.environ.get(args.api_key_env, "")
    parsed_base_url = urlparse(args.base_url)
    if not api_key and parsed_base_url.hostname in {"127.0.0.1", "localhost"}:
        api_key = "EMPTY"
    if not api_key:
        raise ValueError(f"Environment variable {args.api_key_env} is required for openai_compatible provider.")

    attempts: List[List[str]] = [refs]
    if refs:
        attempts.append([])
    last_error = ""
    raw = ""
    for attempt_idx, attempt_refs in enumerate(attempts, start=1):
        content: List[Dict[str, Any]] = [{"type": "text", "text": build_joint_prompt(card, len(attempt_refs), prompt_text)}]
        for image_path in select_query_images(query, args.max_query_images):
            if os.path.exists(image_path):
                content.append({"type": "image_url", "image_url": {"url": image_to_data_url(image_path)}})
        for ref in attempt_refs:
            if os.path.exists(ref):
                content.append({"type": "image_url", "image_url": {"url": image_to_data_url(ref)}})
        try:
            raw = openai_compatible_chat_completion(
                base_url=args.base_url,
                api_key=api_key,
                model=args.model,
                messages=[{"role": "user", "content": content}],
                max_tokens=args.max_tokens,
                timeout=args.request_timeout,
            )
            break
        except RuntimeError as exc:
            last_error = str(exc)
            if attempt_idx < len(attempts):
                print(
                    f"VLM request failed for character={query.get('character_id')} world={card.get('world_id')}; retrying without reference images. {last_error}",
                    flush=True,
                )
                time.sleep(2)
            else:
                parsed = mock_joint_score(query, card)
                parsed["compatible_score"] = 0.0
                parsed["vlm_style_score"] = 0.0
                parsed["semantic_score"] = 0.0
                parsed["final_label"] = "incompatible"
                parsed["parse_warning"] = f"VLM request failed; wrote zero fallback and continued. {last_error}"
                parsed["raw_response"] = ""
                parsed["schema_version"] = JOINT_OUTPUT_SCHEMA_VERSION
                cache[cache_key] = parsed
                return parsed

    parsed, warning = parse_json_object(raw)
    if parsed is None:
        parsed = mock_joint_score(query, card)
        parsed["parse_warning"] = f"VLM parse failed; fell back to mock-like score. {warning}"
    parsed["raw_response"] = raw
    parsed["schema_version"] = JOINT_OUTPUT_SCHEMA_VERSION
    cache[cache_key] = parsed
    return parsed


def openai_server_available(base_url: str, timeout: int = 5) -> bool:
    if not base_url:
        return False
    endpoint = base_url.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(endpoint, timeout=timeout) as response:
            return 200 <= int(response.status) < 300
    except Exception:
        return False


def run(args: argparse.Namespace) -> None:
    queries = load_queries(args.queries_json, args.limit_queries)
    cards = load_world_cards(args.world_cards_json)
    worlds_map = load_worlds_map(args.worlds_json)
    cache = load_optional_cache(args.cache_json)
    args.prompt_protocol, args.prompt_file = normalize_prompt_protocol_args(
        prompt_protocol=args.prompt_protocol,
        prompt_file=args.prompt_file,
    )
    if not args.prompt_file and args.prompt_protocol in PROMPT_PROTOCOL_FILES:
        args.prompt_file = os.path.join(ROOT, PROMPT_PROTOCOL_FILES[args.prompt_protocol])
    args.prompt_text = resolve_prompt_protocol_text(
        root=ROOT,
        prompt_protocol=args.prompt_protocol,
        prompt_file=args.prompt_file,
        default_files=PROMPT_PROTOCOL_FILES,
    )
    args.server_unavailable = False
    if args.provider == "openai_compatible" and not openai_server_available(args.base_url):
        args.server_unavailable = True
        print(f"VLM server is not reachable at {args.base_url}; writing zero fallback scores for all pairs.", flush=True)
    csv_rows: List[Dict[str, Any]] = []
    json_rows: List[Dict[str, Any]] = []

    total = len(queries) * len(cards)
    done = 0
    for query in queries:
        for card in cards:
            done += 1
            print(
                f"[{done}/{total}] joint judge character={query['character_id']} world={card['world_id']} refs={args.num_reference_images} query_images={args.max_query_images}",
                flush=True,
            )
            refs = choose_reference_images(worlds_map.get(card["world_id"], {}), args.num_reference_images)
            result = normalize_joint_result(call_joint_vlm(query, card, refs, args, cache))
            query_images_used = select_query_images(query, args.max_query_images)
            row = {
                "character_id": query["character_id"],
                "world_id": card["world_id"],
                "prompt_protocol": args.prompt_protocol,
                "prompt_file": args.prompt_file,
                "max_query_images": args.max_query_images,
                "vlm_style_score": result["vlm_style_score"],
                "semantic_score": result["semantic_score"],
                "compatible_score": result["compatible_score"],
                "final_label": result["final_label"],
            }
            csv_rows.append(row)
            json_rows.append(
                {
                    **row,
                    "query": query,
                    "query_images_used": query_images_used,
                    "world_card": card,
                    "reference_images": refs,
                    "raw_response": result["raw_response"],
                    "parse_warning": result["parse_warning"],
                    "schema_version": result["schema_version"],
                }
            )
            save_optional_cache(args.cache_json, cache)
            write_csv_utf8(args.output_csv, csv_rows, CSV_FIELDS)
            if args.output_json:
                save_json_utf8(args.output_json, json_rows)

    write_csv_utf8(args.output_csv, csv_rows, CSV_FIELDS)
    if args.output_json:
        save_json_utf8(args.output_json, json_rows)
    save_optional_cache(args.cache_json, cache)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VLM joint style+semantic world judge.")
    parser.add_argument("--queries_json", required=True)
    parser.add_argument("--world_cards_json", required=True)
    parser.add_argument("--worlds_json", default="")
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--output_json", default="")
    parser.add_argument("--provider", default="mock", choices=["mock", "openai_compatible"])
    parser.add_argument("--model", default=os.environ.get("VLM_MODEL", "Qwen/Qwen3-VL-8B-Instruct"))
    parser.add_argument("--api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--base_url", default=os.environ.get("VLM_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--num_reference_images", type=int, default=3)
    parser.add_argument("--max_query_images", type=int, default=3)
    parser.add_argument("--max_tokens", type=int, default=300)
    parser.add_argument("--request_timeout", type=int, default=300)
    parser.add_argument("--cache_json", default="")
    parser.add_argument("--limit_queries", type=int, default=None)
    parser.add_argument(
        "--prompt_protocol",
        default="strict_structured_prompt_v3",
        choices=[
            "simple_prompt_baseline",
            "structured_prompt_v1",
            "strict_structured_prompt_v2",
            "strict_structured_prompt_v3",
        ],
    )
    parser.add_argument("--prompt_file", default="")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
