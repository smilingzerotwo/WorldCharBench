from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from worlddiffsim.world_cards import load_world_card_file
from worlddiffsim.worldcompat_utils import (
    image_to_data_url,
    normalize_prompt_protocol_args,
    openai_compatible_chat_completion,
    parse_json_object,
    prepend_prompt_protocol,
    resolve_prompt_protocol_text,
)


PROMPT_PROTOCOL_FILES = {
    "structured_prompt_v1": "vlm_prompts/semantic_world_judge_v1.md",
    "strict_structured_prompt_v2": "vlm_prompts/semantic_world_judge_v2.md",
    "strict_structured_prompt_v3": "vlm_prompts/semantic_world_judge_v3.md",
}


def build_prompt(world_card: Dict[str, Any], prompt_text: str = "") -> str:
    anonymous = dict(world_card)
    anonymous["world_name"] = "anonymous target world"
    prompt = """
You are testing a VLM API for an anime character world-compatibility benchmark.
Use only the image and anonymous world card below.
Return exactly one valid JSON object and no markdown.

Schema:
{
  "world_name": "anonymous target world",
  "vlm_score": 0.0,
  "final_label": "compatible / partially_compatible / incompatible",
  "matched_evidence": [],
  "conflicting_evidence": [],
  "reason": "..."
}

Anonymous world card:
%s
""".strip() % json.dumps(anonymous, ensure_ascii=False, indent=2)
    return prepend_prompt_protocol(prompt_text, prompt)


def require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"Missing environment variable: {name}")
    return value


def run(args: argparse.Namespace) -> None:
    if not os.path.exists(args.image_path):
        raise FileNotFoundError(f"image_path not found: {args.image_path}")
    cards = load_world_card_file(args.world_card)
    if len(cards) != 1:
        raise ValueError(f"--world_card must contain exactly one world card for this test, got {len(cards)}")

    api_key = require_env("OPENAI_API_KEY")
    base_url = require_env("VLM_BASE_URL")
    model = require_env("VLM_MODEL")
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

    content: List[Dict[str, Any]] = [
        {"type": "text", "text": build_prompt(cards[0], prompt_text)},
        {"type": "image_url", "image_url": {"url": image_to_data_url(args.image_path)}},
    ]
    raw = openai_compatible_chat_completion(
        base_url=base_url,
        api_key=api_key,
        model=model,
        messages=[{"role": "user", "content": content}],
        max_tokens=args.max_tokens,
    )
    parsed, warning = parse_json_object(raw)
    print("=== RAW RESPONSE ===")
    print(raw)
    print("=== PARSED JSON ===")
    if parsed is None:
        print(json.dumps({"error": warning}, ensure_ascii=False, indent=2))
        raise SystemExit(2)
    print(json.dumps(parsed, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal real VLM API test using OpenAI-compatible chat completions.")
    parser.add_argument("--image_path", required=True)
    parser.add_argument("--world_card", required=True)
    parser.add_argument("--max_tokens", type=int, default=800)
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
