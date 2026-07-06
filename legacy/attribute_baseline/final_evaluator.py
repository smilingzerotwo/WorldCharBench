import argparse
import json
from typing import Any, Dict, List, Optional

from attribute_score import compute_attribute_score
from world_rule_score import compute_world_rule_score
from style_score import compute_style_score


def _load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _find_world(worlds: List[Dict[str, Any]], world_id: str) -> Dict[str, Any]:
    for w in worlds:
        if w.get("world_id") == world_id:
            return w
    raise ValueError(f"world_id not found: {world_id}")


def _find_sample(samples: List[Dict[str, Any]], sample_id: str) -> Dict[str, Any]:
    for s in samples:
        if s.get("sample_id") == sample_id:
            return s
    raise ValueError(f"sample_id not found: {sample_id}")


def evaluate_one(
    sample: Dict[str, Any],
    world: Dict[str, Any],
    cfg: Dict[str, Any],
    *,
    style_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    style_kwargs = style_kwargs or {}

    style_out = compute_style_score(
        query_image_path=sample["query_image_path"],
        reference_image_paths=sample["reference_image_paths"],
        topk=int(cfg.get("topk_for_style", 5)),
        **style_kwargs,
    )
    style_score = float(style_out["style_score"])

    attribute_score, attribute_details = compute_attribute_score(
        character_description=sample["character_description"],
        attribute_constraints=world.get("attribute_constraints", {}),
    )

    world_rule_score, world_rule_details = compute_world_rule_score(
        character_description=sample["character_description"],
        world_rules=world.get("world_rules", {}),
        world_background=world.get("world_background", ""),
    )

    w_style = float(cfg.get("style_weight", 0.4))
    w_attr = float(cfg.get("attribute_weight", 0.3))
    w_rule = float(cfg.get("world_rule_weight", 0.3))
    w_sum = w_style + w_attr + w_rule
    if w_sum <= 0:
        raise ValueError("Invalid weights: sum must be > 0")

    w_style, w_attr, w_rule = w_style / w_sum, w_attr / w_sum, w_rule / w_sum

    final_score = (
        w_style * style_score
        + w_attr * float(attribute_score)
        + w_rule * float(world_rule_score)
    )

    threshold = float(cfg.get("final_threshold", 0.7))
    final_label = "符合世界观" if final_score >= threshold else "不符合世界观"

    return {
        "sample_id": sample["sample_id"],
        "world_id": sample["world_id"],
        "world_name": world.get("world_name"),
        "expected_label": sample.get("expected_label"),
        "scores": {
            "style_score": round(style_score, 4),
            "attribute_score": round(float(attribute_score), 4),
            "world_rule_score": round(float(world_rule_score), 4),
            "final_score": round(float(final_score), 4),
        },
        "weights": {
            "style_weight": round(w_style, 4),
            "attribute_weight": round(w_attr, 4),
            "world_rule_weight": round(w_rule, 4),
        },
        "threshold": threshold,
        "final_label": final_label,
        "details": {
            "style": style_out,
            "attribute": attribute_details,
            "world_rule": world_rule_details,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds_path", type=str, default="worlds.json")
    parser.add_argument("--characters_path", type=str, default="characters.json")
    parser.add_argument("--config_path", type=str, default="config.json")
    parser.add_argument("--sample_id", type=str, default=None)
    parser.add_argument("--save_path", type=str, default="final_eval_result.json")

    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--target_block", type=str, default="up_blocks")
    parser.add_argument("--target_layer", type=int, nargs="+", default=[0])
    parser.add_argument("--target_step", type=int, default=900)
    parser.add_argument("--similarity", type=str, default="cosine")
    parser.add_argument("--seed", type=int, default=2334)
    parser.add_argument("--prompt", type=str, default="High quality image")

    args = parser.parse_args()

    worlds = _load_json(args.worlds_path)
    samples = _load_json(args.characters_path)
    cfg = _load_json(args.config_path)

    style_kwargs = {
        "img_size": args.image_size,
        "target_block": args.target_block,
        "target_layer": args.target_layer,
        "target_step": args.target_step,
        "similarity": args.similarity,
        "seed": args.seed,
        "prompt": args.prompt,
    }

    selected_samples = samples
    if args.sample_id:
        selected_samples = [_find_sample(samples, args.sample_id)]

    results = []
    for sample in selected_samples:
        world = _find_world(worlds, sample["world_id"])
        results.append(evaluate_one(sample, world, cfg, style_kwargs=style_kwargs))

    output = results[0] if len(results) == 1 else {"results": results}

    with open(args.save_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(json.dumps(output, ensure_ascii=False, indent=2))
    print(f"Saved to: {args.save_path}")


if __name__ == "__main__":
    main()
