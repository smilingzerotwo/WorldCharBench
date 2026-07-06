from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from typing import Any, Dict, List

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from worlddiffsim.world_cards import load_world_cards
from worlddiffsim.worldcompat_utils import (
    choose_reference_images,
    clamp01,
    image_to_data_url,
    load_json_list,
    load_optional_cache,
    load_queries,
    normalize_prompt_protocol_args,
    parse_json_object,
    prepend_prompt_protocol,
    resolve_prompt_protocol_text,
    read_text_utf8,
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
    "style_prompt_file",
    "semantic_prompt_file",
    "max_query_images",
    "vlm_style_score",
    "semantic_score",
    "decomposed_score",
    "final_label",
    "style_warning",
    "semantic_warning",
]

SCHEMA_VERSION = "vlm_decomposed_score_only_v1"
DEFAULT_STYLE_PROMPT_FILE = "vlm_prompts/decomposed_style_judge_v3.md"
DEFAULT_SEMANTIC_PROMPT_FILE = "vlm_prompts/decomposed_semantic_judge_v3.md"


def load_worlds_map(path: str) -> Dict[str, Dict[str, Any]]:
    if not path:
        return {}
    worlds = load_json_list(path, "worlds")
    by_id: Dict[str, Dict[str, Any]] = {}
    for world in worlds:
        if "reference_images" not in world and "ref_images" in world:
            world["reference_images"] = world["ref_images"]
        world_id = str(world.get("world_id", "")).strip()
        if world_id:
            by_id[world_id] = world
    return by_id


def limited_list(value: Any, n: int) -> List[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value[:n]]


def select_query_images(query: Dict[str, Any], max_query_images: int) -> List[str]:
    image_paths = query.get("image_paths", [])
    if not isinstance(image_paths, list):
        return []
    if max_query_images <= 0:
        return []
    return [str(path) for path in image_paths[:max_query_images]]


def compact_visual_profile(card: Dict[str, Any]) -> Dict[str, Any]:
    visual = card.get("visual_style", {}) if isinstance(card.get("visual_style"), dict) else {}
    return {
        "world_id": card.get("world_id", ""),
        "world_name": "anonymous target world",
        "visual_style": {
            "line_style": str(visual.get("line_style", ""))[:220],
            "color_palette": str(visual.get("color_palette", ""))[:220],
            "character_proportion": str(visual.get("character_proportion", ""))[:220],
            "common_visual_elements": limited_list(visual.get("common_visual_elements"), 10),
        },
    }


def compact_semantic_profile(card: Dict[str, Any]) -> Dict[str, Any]:
    rules = card.get("semantic_rules", {}) if isinstance(card.get("semantic_rules"), dict) else {}
    return {
        "world_id": card.get("world_id", ""),
        "world_name": "anonymous target world",
        "setting_summary": str(card.get("setting_summary", ""))[:700],
        "semantic_rules": {
            "allowed_attributes": limited_list(rules.get("allowed_attributes"), 12),
            "unlikely_attributes": limited_list(rules.get("unlikely_attributes"), 8),
            "forbidden_attributes": limited_list(rules.get("forbidden_attributes"), 8),
            "technology_level": str(rules.get("technology_level", ""))[:260],
            "power_system": str(rules.get("power_system", ""))[:260],
            "common_scenes": limited_list(rules.get("common_scenes"), 10),
        },
    }


def render_template(template: str, values: Dict[str, Any]) -> str:
    rendered = template
    for key, value in values.items():
        rendered = rendered.replace("{" + key + "}", str(value))
    return rendered.strip()


def build_style_prompt(card: Dict[str, Any], num_refs: int, prompt_text: str, style_prompt_text: str) -> str:
    prompt = render_template(
        style_prompt_text,
        {
            "num_refs": num_refs,
            "visual_profile_json": json.dumps(compact_visual_profile(card), ensure_ascii=False, indent=2),
        },
    )
    return prepend_prompt_protocol(prompt_text, prompt)


def build_semantic_prompt(card: Dict[str, Any], prompt_text: str, semantic_prompt_text: str) -> str:
    prompt = render_template(
        semantic_prompt_text,
        {
            "semantic_profile_json": json.dumps(compact_semantic_profile(card), ensure_ascii=False, indent=2),
        },
    )
    return prepend_prompt_protocol(prompt_text, prompt)


def openai_server_available(base_url: str, timeout: int = 5) -> bool:
    if not base_url:
        return False
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=timeout) as response:
            return 200 <= int(response.status) < 300
    except Exception:
        return False


def request_score(
    *,
    kind: str,
    query: Dict[str, Any],
    card: Dict[str, Any],
    refs: List[str],
    args: argparse.Namespace,
    cache: Dict[str, Any],
) -> Dict[str, Any]:
    cache_key = stable_cache_key(
        "decomposed_vlm",
        kind,
        args.provider,
        args.model,
        args.prompt_protocol,
        SCHEMA_VERSION,
        args.prompt_text,
        args.style_prompt_text,
        args.semantic_prompt_text,
        args.max_query_images,
        query.get("character_id"),
        select_query_images(query, args.max_query_images),
        card,
        refs if kind == "style" else [],
    )
    if cache_key in cache:
        return dict(cache[cache_key])

    if args.provider == "mock" or getattr(args, "server_unavailable", False):
        result = {
            "score": 0.0 if getattr(args, "server_unavailable", False) else 0.5,
            "final_label": "incompatible" if getattr(args, "server_unavailable", False) else "partially_compatible",
            "raw_response": "",
            "warning": "VLM server unavailable at startup; wrote zero fallback and continued."
            if getattr(args, "server_unavailable", False)
            else "",
            "schema_version": SCHEMA_VERSION,
        }
        cache[cache_key] = result
        return result

    parsed_base = args.base_url.lower()
    api_key = os.environ.get(args.api_key_env, "")
    if not api_key and ("127.0.0.1" in parsed_base or "localhost" in parsed_base):
        api_key = "EMPTY"
    if not api_key:
        raise ValueError(f"Environment variable {args.api_key_env} is required for openai_compatible provider.")

    from worlddiffsim.worldcompat_utils import openai_compatible_chat_completion

    attempt_refs = refs if kind == "style" else []
    prompt = (
        build_style_prompt(card, len(attempt_refs), args.prompt_text, args.style_prompt_text)
        if kind == "style"
        else build_semantic_prompt(card, args.prompt_text, args.semantic_prompt_text)
    )
    content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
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
    except RuntimeError as exc:
        result = {
            "score": 0.0,
            "final_label": "incompatible",
            "raw_response": "",
            "warning": f"VLM {kind} request failed; wrote zero fallback and continued. {exc}",
            "schema_version": SCHEMA_VERSION,
        }
        return result

    parsed, warning = parse_json_object(raw)
    if parsed is None:
        result = {
            "score": 0.0,
            "final_label": "incompatible",
            "raw_response": raw,
            "warning": f"VLM {kind} parse failed; wrote zero fallback. {warning}",
            "schema_version": SCHEMA_VERSION,
        }
        return result
    else:
        score = clamp01(parsed.get("score"))
        label = str(parsed.get("final_label", "")).strip()
        if label not in {"compatible", "partially_compatible", "incompatible"}:
            label = "compatible" if score >= 0.7 else "partially_compatible" if score >= 0.45 else "incompatible"
        result = {
            "score": score,
            "final_label": label,
            "raw_response": raw,
            "warning": warning,
            "schema_version": SCHEMA_VERSION,
        }
        cache[cache_key] = result
        return result


def label_from_score(score: float) -> str:
    if score >= 0.7:
        return "compatible"
    if score >= 0.45:
        return "partially_compatible"
    return "incompatible"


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
    if not args.style_prompt_file:
        args.style_prompt_file = os.path.join(ROOT, DEFAULT_STYLE_PROMPT_FILE)
    if not args.semantic_prompt_file:
        args.semantic_prompt_file = os.path.join(ROOT, DEFAULT_SEMANTIC_PROMPT_FILE)
    args.style_prompt_text = read_text_utf8(args.style_prompt_file).strip()
    args.semantic_prompt_text = read_text_utf8(args.semantic_prompt_file).strip()
    args.server_unavailable = False
    if args.provider == "openai_compatible" and not openai_server_available(args.base_url):
        args.server_unavailable = True
        print(f"VLM server is not reachable at {args.base_url}; writing zero fallback scores for all pairs.", flush=True)

    rows: List[Dict[str, Any]] = []
    json_rows: List[Dict[str, Any]] = []
    total = len(queries) * len(cards)
    done = 0
    for query in queries:
        for card in cards:
            done += 1
            refs = choose_reference_images(worlds_map.get(card["world_id"], {}), args.num_reference_images)
            print(
                f"[{done}/{total}] decomposed judge character={query['character_id']} world={card['world_id']} query_images={args.max_query_images}",
                flush=True,
            )
            style = request_score(kind="style", query=query, card=card, refs=refs, args=args, cache=cache)
            semantic = request_score(kind="semantic", query=query, card=card, refs=[], args=args, cache=cache)
            style_score = clamp01(style.get("score"))
            semantic_score = clamp01(semantic.get("score"))
            decomposed_score = clamp01(args.alpha * style_score + args.beta * semantic_score)
            row = {
                "character_id": query["character_id"],
                "world_id": card["world_id"],
                "prompt_protocol": args.prompt_protocol,
                "prompt_file": args.prompt_file,
                "style_prompt_file": args.style_prompt_file,
                "semantic_prompt_file": args.semantic_prompt_file,
                "max_query_images": args.max_query_images,
                "vlm_style_score": style_score,
                "semantic_score": semantic_score,
                "decomposed_score": decomposed_score,
                "final_label": label_from_score(decomposed_score),
                "style_warning": style.get("warning", ""),
                "semantic_warning": semantic.get("warning", ""),
            }
            rows.append(row)
            json_rows.append(
                {
                    **row,
                    "query": query,
                    "query_images_used": select_query_images(query, args.max_query_images),
                    "world_card": card,
                    "reference_images": refs,
                    "style_raw_response": style.get("raw_response", ""),
                    "semantic_raw_response": semantic.get("raw_response", ""),
                    "schema_version": SCHEMA_VERSION,
                }
            )
            save_optional_cache(args.cache_json, cache)
            write_csv_utf8(args.output_csv, rows, CSV_FIELDS)
            if args.output_json:
                save_json_utf8(args.output_json, json_rows)

    write_csv_utf8(args.output_csv, rows, CSV_FIELDS)
    if args.output_json:
        save_json_utf8(args.output_json, json_rows)
    save_optional_cache(args.cache_json, cache)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VLM decomposed style-only and semantic-only world judge.")
    parser.add_argument("--queries_json", required=True)
    parser.add_argument("--world_cards_json", required=True)
    parser.add_argument("--worlds_json", default="")
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--output_json", default="")
    parser.add_argument("--provider", default="mock", choices=["mock", "openai_compatible"])
    parser.add_argument("--model", default=os.environ.get("VLM_MODEL", "Qwen/Qwen3-VL-8B-Instruct"))
    parser.add_argument("--api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--base_url", default=os.environ.get("VLM_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--num_reference_images", type=int, default=1)
    parser.add_argument("--max_query_images", type=int, default=3)
    parser.add_argument("--max_tokens", type=int, default=80)
    parser.add_argument("--request_timeout", type=int, default=300)
    parser.add_argument("--cache_json", default="")
    parser.add_argument("--limit_queries", type=int, default=None)
    parser.add_argument("--prompt_protocol", default="strict_structured_prompt_v3")
    parser.add_argument("--prompt_file", default="")
    parser.add_argument("--style_prompt_file", default="")
    parser.add_argument("--semantic_prompt_file", default="")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=0.5)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
