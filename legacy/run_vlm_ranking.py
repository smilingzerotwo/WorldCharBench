from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HOME", os.path.join(ROOT, "cache", "huggingface"))
os.makedirs(os.environ["HF_HOME"], exist_ok=True)

from modules.vlm_semantic_judge import (
    DEFAULT_MODEL_NAME,
    load_model_and_processor,
    rank_image_against_world_cards,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run VLM semantic world-compatibility ranking.")
    parser.add_argument("--image_path", required=True)
    parser.add_argument("--world_cards_dir", required=True)
    parser.add_argument("--output_path", default="outputs/vlm_results.json")
    parser.add_argument("--model_name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--device_map", default="auto")
    parser.add_argument("--torch_dtype", default="auto")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, processor = load_model_and_processor(
        model_name=args.model_name,
        device_map=args.device_map,
        torch_dtype=args.torch_dtype,
    )
    results = rank_image_against_world_cards(
        image_path=args.image_path,
        world_cards_dir=args.world_cards_dir,
        output_path=args.output_path,
        model=model,
        processor=processor,
        max_new_tokens=args.max_new_tokens,
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"Saved VLM ranking to: {args.output_path}")


if __name__ == "__main__":
    main()
