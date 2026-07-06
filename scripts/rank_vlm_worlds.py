from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from worlddiffsim.world_cards import load_world_cards_dir
from worlddiffsim.worldcompat_utils import (
    as_list,
    clamp01,
    image_to_data_url,
    load_optional_cache,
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
    write_jsonl_utf8,
)


PROMPT_PROTOCOL_FILES = {
    "structured_prompt_v1": "vlm_prompts/semantic_world_judge_v1.md",
    "strict_structured_prompt_v2": "vlm_prompts/semantic_world_judge_v2.md",
    "strict_structured_prompt_v3": "vlm_prompts/semantic_world_judge_v3.md",
}


CSV_FIELDS = [
    "candidate_id",
    "image_path",
    "world_id",
    "world_name",
    "prompt_protocol",
    "prompt_file",
    "vlm_score",
    "final_label",
    "matched_evidence",
    "conflicting_evidence",
    "reason",
    "raw_response",
]


def build_prompt(card: Dict[str, Any], prompt_text: str = "") -> str:
    anonymous = dict(card)
    anonymous["world_name"] = "anonymous target world"
    prompt = """
You are judging whether a candidate anime character image is compatible with an anonymous target world.
Use only visible image content and the target world card.
Do not identify or rely on known franchise names.
Return exactly one valid JSON object and no markdown.

Score:
- vlm_score must be in [0, 1].
- final_label must be compatible, partially_compatible, or incompatible.

Schema:
{
  "vlm_score": 0.0,
  "final_label": "compatible / partially_compatible / incompatible",
  "matched_evidence": [],
  "conflicting_evidence": [],
  "reason": "..."
}

Target world card:
%s
""".strip() % json.dumps(anonymous, ensure_ascii=False, indent=2)
    return prepend_prompt_protocol(prompt_text, prompt)


def mock_score(image_path: str, card: Dict[str, Any]) -> Dict[str, Any]:
    image_text = normalize_text(image_path)
    card_text = normalize_text(json.dumps(card, ensure_ascii=False))
    hits = 0
    for token in ["school", "academy", "city", "electric", "dragon", "magic", "armor", "student", "urban"]:
        if token in image_text and token in card_text:
            hits += 1
    score = clamp01(0.30 + 0.14 * hits)
    label = "compatible" if score >= 0.70 else "partially_compatible" if score >= 0.45 else "incompatible"
    return {
        "vlm_score": score,
        "final_label": label,
        "matched_evidence": [f"mock token overlap count: {hits}"],
        "conflicting_evidence": [] if hits else ["mock found no obvious overlap"],
        "reason": "Mock VLM score uses filename/world-card token overlap.",
        "raw_response": "",
    }


def normalize_result(result: Dict[str, Any]) -> Dict[str, Any]:
    score = clamp01(result.get("vlm_score", result.get("compatible_score", 0.0)))
    label = str(result.get("final_label", "")).strip()
    if label not in {"compatible", "partially_compatible", "incompatible"}:
        label = "compatible" if score >= 0.70 else "partially_compatible" if score >= 0.45 else "incompatible"
    return {
        "vlm_score": score,
        "final_label": label,
        "matched_evidence": as_list(result.get("matched_evidence")),
        "conflicting_evidence": as_list(result.get("conflicting_evidence")),
        "reason": str(result.get("reason", "")),
        "raw_response": result.get("raw_response", ""),
    }


def judge_world(image_path: str, card: Dict[str, Any], args: argparse.Namespace, cache: Dict[str, Any]) -> Dict[str, Any]:
    prompt_text = getattr(args, "prompt_text", "")
    cache_key = stable_cache_key(
        "rank_vlm_worlds",
        args.provider,
        args.model,
        args.prompt_protocol,
        prompt_text,
        image_path,
        card,
    )
    if cache_key in cache:
        return dict(cache[cache_key])
    if args.provider == "mock":
        result = mock_score(image_path, card)
        cache[cache_key] = result
        return result
    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise ValueError(f"Missing environment variable: {args.api_key_env}")
    if not args.base_url:
        raise ValueError("--base_url is required for openai_compatible provider.")
    if not args.model:
        raise ValueError("--model is required for openai_compatible provider.")
    raw = openai_compatible_chat_completion(
        base_url=args.base_url,
        api_key=api_key,
        model=args.model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": build_prompt(card, prompt_text)},
                    {"type": "image_url", "image_url": {"url": image_to_data_url(image_path)}},
                ],
            }
        ],
        max_tokens=args.max_tokens,
    )
    parsed, warning = parse_json_object(raw)
    if parsed is None:
        parsed = {
            "vlm_score": 0.0,
            "final_label": "incompatible",
            "matched_evidence": [],
            "conflicting_evidence": [warning],
            "reason": "VLM output could not be parsed as JSON.",
        }
    parsed["raw_response"] = raw
    cache[cache_key] = parsed
    return parsed


def run(args: argparse.Namespace) -> None:
    if not os.path.exists(args.image_path):
        raise FileNotFoundError(f"image_path not found: {args.image_path}")
    cards = load_world_cards_dir(args.world_cards_dir)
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
    candidate_id = args.candidate_id or os.path.splitext(os.path.basename(args.image_path))[0]

    rows: List[Dict[str, Any]] = []
    for card in cards:
        result = normalize_result(judge_world(args.image_path, card, args, cache))
        rows.append(
            {
                "candidate_id": candidate_id,
                "image_path": args.image_path,
                "world_id": card["world_id"],
                "world_name": card.get("world_name", card["world_id"]),
                "prompt_protocol": args.prompt_protocol,
                "prompt_file": args.prompt_file,
                "vlm_score": result["vlm_score"],
                "final_label": result["final_label"],
                "matched_evidence": result["matched_evidence"],
                "conflicting_evidence": result["conflicting_evidence"],
                "reason": result["reason"],
                "raw_response": result["raw_response"],
            }
        )
    rows.sort(key=lambda row: float(row["vlm_score"]), reverse=True)

    save_json_utf8(args.output_json, rows)
    csv_rows = [
        {
            **row,
            "matched_evidence": json.dumps(row["matched_evidence"], ensure_ascii=False),
            "conflicting_evidence": json.dumps(row["conflicting_evidence"], ensure_ascii=False),
        }
        for row in rows
    ]
    if args.output_csv:
        write_csv_utf8(args.output_csv, csv_rows, CSV_FIELDS)
    if args.output_jsonl:
        write_jsonl_utf8(args.output_jsonl, rows)
    save_optional_cache(args.cache_json, cache)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rank world cards for one candidate image using a VLM judge.")
    parser.add_argument("--image_path", required=True)
    parser.add_argument("--world_cards_dir", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--output_csv", default="")
    parser.add_argument("--output_jsonl", default="")
    parser.add_argument("--candidate_id", default="")
    parser.add_argument("--provider", default="openai_compatible", choices=["openai_compatible", "mock"])
    parser.add_argument("--model", default=os.environ.get("VLM_MODEL", ""))
    parser.add_argument("--api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--base_url", default=os.environ.get("VLM_BASE_URL", ""))
    parser.add_argument("--cache_json", default="")
    parser.add_argument("--max_tokens", type=int, default=900)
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
