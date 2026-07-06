from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from worlddiffsim.worldcompat_utils import (
    as_list,
    image_to_data_url,
    load_optional_cache,
    load_queries,
    merge_attribute_dicts,
    normalize_prompt_protocol_args,
    openai_compatible_chat_completion,
    parse_json_object,
    prepend_prompt_protocol,
    resolve_prompt_protocol_text,
    save_json_utf8,
    save_optional_cache,
    stable_cache_key,
    write_csv_utf8,
    write_jsonl_utf8,
)


PROMPT_PROTOCOL_FILES = {
    "structured_prompt_v1": "vlm_prompts/attribute_extraction_v1.md",
    "strict_structured_prompt_v2": "vlm_prompts/attribute_extraction_v2.md",
    "strict_structured_prompt_v3": "vlm_prompts/attribute_extraction_v3.md",
}


CSV_FIELDS = [
    "character_id",
    "image_path",
    "prompt_version",
    "prompt_protocol",
    "prompt_file",
    "attributes_json",
    "aggregated_attributes_json",
    "raw_response",
    "warnings_json",
]

FLAT_FIELDS = [
    "query_id",
    "world_name",
    "image_id",
    "image_path",
    "prompt_version",
    "prompt_protocol",
    "prompt_file",
    "extracted_attributes",
    "aggregated_attributes_ref",
]


def build_attribute_prompt(prompt_version: str) -> str:
    return f"""
You are extracting visible attributes from an anime character image for a benchmark.

Rules:
- Only describe visible content.
- Do not decide which anime/manga/franchise/world the image belongs to.
- Do not use specific work or character names.
- If something is not visible, use "none" or an empty list.
- Output exactly one JSON object.

JSON schema:
{{
  "character_type": "human student / warrior / robot / unknown",
  "clothing": ["..."],
  "weapon": ["none"],
  "body_features": ["..."],
  "accessories": ["..."],
  "power_effect": ["..."],
  "scene": ["..."],
  "technology_level": "ancient / medieval / modern / futuristic / unknown",
  "fantasy_level": "low / medium / high / unknown",
  "style_tags": ["..."],
  "semantic_tags": ["..."]
}}

Prompt version: {prompt_version}
""".strip()


def mock_attributes_for_image(image_path: str) -> Dict[str, Any]:
    text = image_path.replace("\\", "/").casefold()
    attrs = {
        "character_type": "human character",
        "clothing": ["anime outfit"],
        "weapon": ["none"],
        "body_features": [],
        "accessories": [],
        "power_effect": [],
        "scene": ["unknown"],
        "technology_level": "unknown",
        "fantasy_level": "unknown",
        "style_tags": ["anime"],
        "semantic_tags": ["character"],
    }
    if any(token in text for token in ["school", "student", "academy", "railgun", "city"]):
        attrs.update(
            {
                "character_type": "human student",
                "clothing": ["school uniform"],
                "power_effect": ["electricity"] if "electric" in text or "railgun" in text else [],
                "scene": ["modern city", "school"],
                "technology_level": "modern",
                "fantasy_level": "low",
                "style_tags": ["modern anime", "clean line art"],
                "semantic_tags": ["student", "academy", "urban", "science-based power"],
            }
        )
    elif any(token in text for token in ["dragon", "fantasy", "knight", "medieval"]):
        attrs.update(
            {
                "character_type": "fantasy warrior",
                "clothing": ["medieval armor"],
                "weapon": ["sword"],
                "power_effect": ["magic aura"],
                "scene": ["fantasy battlefield"],
                "technology_level": "medieval",
                "fantasy_level": "high",
                "style_tags": ["fantasy anime"],
                "semantic_tags": ["warrior", "fantasy", "magic", "dragon"],
            }
        )
    return attrs


def normalize_attributes(parsed: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "character_type": str(parsed.get("character_type", "unknown")),
        "clothing": as_list(parsed.get("clothing")),
        "weapon": as_list(parsed.get("weapon")),
        "body_features": as_list(parsed.get("body_features")),
        "accessories": as_list(parsed.get("accessories")),
        "power_effect": as_list(parsed.get("power_effect")),
        "scene": as_list(parsed.get("scene")),
        "technology_level": str(parsed.get("technology_level", "unknown")),
        "fantasy_level": str(parsed.get("fantasy_level", "unknown")),
        "style_tags": as_list(parsed.get("style_tags")),
        "semantic_tags": as_list(parsed.get("semantic_tags")),
    }


def extract_one_image(
    *,
    image_path: str,
    provider: str,
    model: str,
    api_key_env: str,
    base_url: str,
    prompt_version: str,
    prompt_text: str,
    cache: Dict[str, Any],
) -> Dict[str, Any]:
    cache_key = stable_cache_key("attribute_extract", provider, model, prompt_version, prompt_text, image_path)
    if cache_key in cache:
        return dict(cache[cache_key])

    warnings: List[str] = []
    prompt = prepend_prompt_protocol(prompt_text, build_attribute_prompt(prompt_version))
    raw_response = ""

    if provider == "mock":
        attributes = mock_attributes_for_image(image_path)
        raw_response = json.dumps(attributes, ensure_ascii=False)
    elif provider == "openai_compatible":
        api_key = os.environ.get(api_key_env, "")
        if not api_key:
            raise ValueError(f"Environment variable {api_key_env} is required for openai_compatible provider.")
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        if os.path.exists(image_path):
            content.append({"type": "image_url", "image_url": {"url": image_to_data_url(image_path)}})
        else:
            warnings.append(f"image not found: {image_path}")
        raw_response = openai_compatible_chat_completion(
            base_url=base_url,
            api_key=api_key,
            model=model,
            messages=[{"role": "user", "content": content}],
            max_tokens=900,
        )
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    parsed, parse_warning = parse_json_object(raw_response)
    if parsed is None:
        warnings.append(parse_warning)
        attributes = normalize_attributes({})
    else:
        attributes = normalize_attributes(parsed)

    result = {
        "image_path": image_path,
        "attributes": attributes,
        "raw_response": raw_response,
        "warnings": warnings,
    }
    cache[cache_key] = result
    return result


def run(args: argparse.Namespace) -> None:
    queries = load_queries(args.queries_json, args.limit_queries)
    cache = load_optional_cache(args.cache_json)
    prompt_protocol, prompt_file = normalize_prompt_protocol_args(
        prompt_protocol=args.prompt_protocol,
        prompt_file=args.prompt_file,
    )
    if not prompt_file and prompt_protocol in PROMPT_PROTOCOL_FILES:
        prompt_file = os.path.join(ROOT, PROMPT_PROTOCOL_FILES[prompt_protocol])
    prompt_text = resolve_prompt_protocol_text(
        root=ROOT,
        prompt_protocol=prompt_protocol,
        prompt_file=prompt_file,
        default_files=PROMPT_PROTOCOL_FILES,
    )
    results: List[Dict[str, Any]] = []
    csv_rows: List[Dict[str, Any]] = []
    flat_rows: List[Dict[str, Any]] = []

    for query in queries:
        image_results = []
        for image_path in query["image_paths"]:
            image_result = extract_one_image(
                image_path=image_path,
                provider=args.provider,
                model=args.model,
                api_key_env=args.api_key_env,
                base_url=args.base_url,
                prompt_version=args.prompt_version,
                prompt_text=prompt_text,
                cache=cache,
            )
            image_results.append(image_result)

        aggregated = merge_attribute_dicts([row["attributes"] for row in image_results])
        result = {
            "character_id": query["character_id"],
            "query_id": query.get("query_id", query["character_id"]),
            "gt_world_id": query.get("gt_world_id", ""),
            "prompt_version": args.prompt_version,
            "prompt_protocol": prompt_protocol,
            "prompt_file": prompt_file,
            "image_paths": query["image_paths"],
            "image_attributes": image_results,
            "aggregated_attributes": aggregated,
        }
        results.append(result)

        for image_result in image_results:
            image_id = os.path.splitext(os.path.basename(image_result["image_path"]))[0]
            flat_row = {
                "query_id": query.get("query_id", query["character_id"]),
                "world_name": query.get("world_name", query.get("gt_world_id", "")),
                "image_id": image_id,
                "image_path": image_result["image_path"],
                "prompt_version": args.prompt_version,
                "prompt_protocol": prompt_protocol,
                "prompt_file": prompt_file,
                "extracted_attributes": json.dumps(image_result["attributes"], ensure_ascii=False),
                "aggregated_attributes_ref": json.dumps(aggregated, ensure_ascii=False),
            }
            flat_rows.append(flat_row)
            csv_rows.append(
                {
                    "character_id": query["character_id"],
                    "image_path": image_result["image_path"],
                    "prompt_version": args.prompt_version,
                    "prompt_protocol": prompt_protocol,
                    "prompt_file": prompt_file,
                    "attributes_json": json.dumps(image_result["attributes"], ensure_ascii=False),
                    "aggregated_attributes_json": json.dumps(aggregated, ensure_ascii=False),
                    "raw_response": image_result["raw_response"],
                    "warnings_json": json.dumps(image_result["warnings"], ensure_ascii=False),
                }
            )

    save_json_utf8(args.output_json, results)
    if args.output_csv:
        write_csv_utf8(args.output_csv, csv_rows, CSV_FIELDS)
    if args.flat_output_csv:
        write_csv_utf8(args.flat_output_csv, flat_rows, FLAT_FIELDS)
    if args.flat_output_jsonl:
        jsonl_rows = [
            {
                **row,
                "extracted_attributes": json.loads(row["extracted_attributes"]),
                "aggregated_attributes_ref": json.loads(row["aggregated_attributes_ref"]),
            }
            for row in flat_rows
        ]
        write_jsonl_utf8(args.flat_output_jsonl, jsonl_rows)
    save_optional_cache(args.cache_json, cache)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract structured query attributes with a VLM.")
    parser.add_argument("--queries_json", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--output_csv", default="")
    parser.add_argument("--flat_output_csv", default="")
    parser.add_argument("--flat_output_jsonl", default="")
    parser.add_argument("--provider", default="mock", choices=["mock", "openai_compatible"])
    parser.add_argument("--model", default=os.environ.get("VLM_MODEL", ""))
    parser.add_argument("--api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--base_url", default=os.environ.get("VLM_BASE_URL", ""))
    parser.add_argument("--cache_json", default="")
    parser.add_argument("--limit_queries", type=int, default=None)
    parser.add_argument("--prompt_version", default="v1")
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
