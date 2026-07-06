from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List


DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-VL-7B-Instruct"

REQUIRED_WORLD_CARD_FIELDS = [
    "world_name",
    "visual_style",
    "allowed_elements",
    "forbidden_or_unlikely_elements",
    "core_rules",
]


def load_world_card(world_card_path: str) -> Dict[str, Any]:
    """Load and validate a world-card JSON file."""
    if not os.path.exists(world_card_path):
        raise FileNotFoundError(f"World card not found: {world_card_path}")

    try:
        with open(world_card_path, "r", encoding="utf-8-sig") as f:
            world_card = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid world card JSON: {world_card_path}: {exc}") from exc

    if not isinstance(world_card, dict):
        raise ValueError(f"World card must be a JSON object: {world_card_path}")

    missing = [field for field in REQUIRED_WORLD_CARD_FIELDS if field not in world_card]
    if missing:
        raise ValueError(f"World card {world_card_path} missing required fields: {missing}")

    list_like_fields = [
        "allowed_elements",
        "forbidden_or_unlikely_elements",
        "core_rules",
    ]
    for field in list_like_fields:
        if not isinstance(world_card[field], (list, tuple, dict, str)):
            raise ValueError(
                f"World card field {field!r} must be a list, object, or string: {world_card_path}"
            )

    if not isinstance(world_card["world_name"], str) or not world_card["world_name"].strip():
        raise ValueError(f"World card field 'world_name' must be a non-empty string: {world_card_path}")

    return world_card


def _format_field(value: Any) -> str:
    if isinstance(value, list):
        return "\n".join(f"- {item}" for item in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, indent=2)
    return str(value)


def build_prompt(world_card: Dict[str, Any]) -> str:
    """Build a strict JSON-only VLM prompt from a world-card object."""
    world_name = world_card["world_name"]
    visual_style = _format_field(world_card["visual_style"])
    allowed_elements = _format_field(world_card["allowed_elements"])
    forbidden = _format_field(world_card["forbidden_or_unlikely_elements"])
    core_rules = _format_field(world_card["core_rules"])

    return f"""
You are an expert AIGC benchmark judge for anime and manga world compatibility.

Task:
Judge whether the character in the input image is compatible with the target anime/manga world.

Target world:
{world_name}

Visual style:
{visual_style}

Allowed or expected elements:
{allowed_elements}

Forbidden or unlikely elements:
{forbidden}

Core world rules:
{core_rules}

Scoring:
- 0 means completely incompatible.
- 100 means highly compatible.
- Judge both visual style and semantic/world-rule consistency.
- Do not reward generic anime appearance alone.
- Penalize elements that violate forbidden elements or core world rules.

Output requirements:
- Output only one valid JSON object.
- Do not include markdown fences.
- Do not include extra explanation outside the JSON.
- final_label must be exactly one of:
  compatible, partially_compatible, incompatible

JSON schema:
{{
  "world_name": "{world_name}",
  "compatible_score": 0,
  "matched_evidence": ["..."],
  "conflicting_evidence": ["..."],
  "reason": "...",
  "final_label": "compatible"
}}
""".strip()


def load_model_and_processor(
    model_name: str = DEFAULT_MODEL_NAME,
    device_map: str = "auto",
    torch_dtype: str = "auto",
) -> tuple[Any, Any]:
    """Load Qwen2.5-VL model and processor."""
    try:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    except ImportError as exc:
        raise ImportError(
            "Missing VLM dependencies. Install compatible versions of transformers, torch, "
            "and qwen-vl-utils before running this module."
        ) from exc

    dtype: Any = torch_dtype
    if torch_dtype == "auto":
        dtype = "auto"
    elif hasattr(torch, torch_dtype):
        dtype = getattr(torch, torch_dtype)
    else:
        raise ValueError(
            f"Unsupported torch_dtype {torch_dtype!r}. Use 'auto' or a torch dtype name such as 'float16'."
        )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map=device_map,
    )
    processor = AutoProcessor.from_pretrained(model_name)
    return model, processor


def parse_json_output(text: str) -> Dict[str, Any]:
    """Parse strict JSON; if needed, extract the first JSON object from text."""
    text = (text or "").strip()
    if not text:
        raise ValueError("VLM output is empty.")

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        candidate = text[match.start() :]
        try:
            parsed, _ = decoder.raw_decode(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed

    raise ValueError(f"VLM output is not valid JSON and no JSON object could be extracted:\n{text}")


def _validate_result(result: Dict[str, Any], world_name: str) -> Dict[str, Any]:
    required = [
        "world_name",
        "compatible_score",
        "matched_evidence",
        "conflicting_evidence",
        "reason",
        "final_label",
    ]
    missing = [field for field in required if field not in result]
    if missing:
        raise ValueError(f"Parsed VLM JSON missing required fields: {missing}")

    try:
        score = float(result["compatible_score"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"compatible_score must be numeric: {result.get('compatible_score')!r}") from exc

    result["compatible_score"] = max(0.0, min(100.0, score))
    result["world_name"] = str(result.get("world_name") or world_name)

    if result["final_label"] not in {"compatible", "partially_compatible", "incompatible"}:
        score_value = result["compatible_score"]
        if score_value >= 75:
            result["final_label"] = "compatible"
        elif score_value >= 40:
            result["final_label"] = "partially_compatible"
        else:
            result["final_label"] = "incompatible"

    if not isinstance(result["matched_evidence"], list):
        result["matched_evidence"] = [str(result["matched_evidence"])]
    if not isinstance(result["conflicting_evidence"], list):
        result["conflicting_evidence"] = [str(result["conflicting_evidence"])]
    result["matched_evidence"] = [str(item) for item in result["matched_evidence"]]
    result["conflicting_evidence"] = [str(item) for item in result["conflicting_evidence"]]
    result["reason"] = str(result["reason"])

    return result


def judge_image_world_compatibility(
    image_path: str,
    world_card_path: str,
    model: Any,
    processor: Any,
    max_new_tokens: int = 512,
) -> Dict[str, Any]:
    """Judge one image against one world card with Qwen2.5-VL."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    world_card = load_world_card(world_card_path)
    prompt = build_prompt(world_card)

    try:
        from qwen_vl_utils import process_vision_info
    except ImportError as exc:
        raise ImportError("Missing qwen-vl-utils. Install it before running VLM judging.") from exc

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )

    model_device = getattr(model, "device", None)
    if model_device is None:
        try:
            model_device = next(model.parameters()).device
        except StopIteration:
            model_device = None
    if model_device is not None:
        inputs = inputs.to(model_device)

    try:
        import torch
    except ImportError as exc:
        raise ImportError("Missing torch. Install it before running VLM judging.") from exc

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    generated_ids_trimmed = [
        output_ids[len(input_ids) :]
        for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    parsed = parse_json_output(output_text)
    parsed = _validate_result(parsed, str(world_card["world_name"]))
    parsed["image_path"] = image_path
    parsed["world_card_path"] = world_card_path
    return parsed


def find_world_card_files(world_cards_dir: str) -> List[str]:
    if not os.path.isdir(world_cards_dir):
        raise NotADirectoryError(f"world_cards_dir not found: {world_cards_dir}")

    paths = sorted(str(path) for path in Path(world_cards_dir).rglob("*.json") if path.is_file())
    if not paths:
        raise FileNotFoundError(f"No JSON world cards found under: {world_cards_dir}")
    return paths


def rank_image_against_world_cards(
    image_path: str,
    world_cards_dir: str,
    output_path: str,
    model: Any,
    processor: Any,
    max_new_tokens: int = 512,
) -> List[Dict[str, Any]]:
    """Judge one image against every world card under a directory and save ranking JSON."""
    results: List[Dict[str, Any]] = []
    for world_card_path in find_world_card_files(world_cards_dir):
        result = judge_image_world_compatibility(
            image_path=image_path,
            world_card_path=world_card_path,
            model=model,
            processor=processor,
            max_new_tokens=max_new_tokens,
        )
        results.append(result)

    results.sort(key=lambda row: float(row["compatible_score"]), reverse=True)

    output_dir = os.path.dirname(os.path.abspath(output_path))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    return results
