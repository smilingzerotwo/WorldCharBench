from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def ensure_dir_for_file(path: str) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)


def load_json_utf8(path: str) -> Any:
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def read_text_utf8(path: str) -> str:
    with open(path, "r", encoding="utf-8-sig") as f:
        return f.read()


def resolve_prompt_protocol_text(
    *,
    root: str,
    prompt_protocol: str,
    prompt_file: str,
    default_files: Dict[str, str],
) -> str:
    if prompt_file:
        return read_text_utf8(prompt_file).strip()
    if prompt_protocol == "simple_prompt_baseline":
        return ""
    if prompt_protocol not in default_files:
        raise ValueError(
            f"Unsupported prompt_protocol {prompt_protocol!r}. "
            f"Expected one of: simple_prompt_baseline, {', '.join(default_files)}"
        )
    return read_text_utf8(os.path.join(root, default_files[prompt_protocol])).strip()


def prepend_prompt_protocol(prompt_text: str, prompt: str) -> str:
    if not prompt_text:
        return prompt
    return f"{prompt_text.strip()}\n\n---\n\n{prompt.strip()}"


def normalize_prompt_protocol_args(
    *,
    prompt_protocol: str,
    prompt_file: str,
) -> Tuple[str, str]:
    return prompt_protocol, prompt_file


def save_json_utf8(path: str, data: Any) -> None:
    ensure_dir_for_file(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def read_csv_utf8(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_utf8(path: str, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    ensure_dir_for_file(path)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def write_jsonl_utf8(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    ensure_dir_for_file(path)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_json_list(path: str, key: str) -> List[Dict[str, Any]]:
    data = load_json_utf8(path)
    if isinstance(data, dict) and key in data:
        data = data[key]
    if not isinstance(data, list):
        raise ValueError(f"{path} must be a JSON list or contain a '{key}' list.")
    return [dict(row) for row in data]


def load_queries(path: str, limit_queries: Optional[int] = None) -> List[Dict[str, Any]]:
    rows = load_json_list(path, "queries")
    queries: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        character_id = str(row.get("character_id", row.get("query_id", f"query_{idx}"))).strip()
        image_paths = row.get("image_paths", [])
        if not isinstance(image_paths, list):
            raise ValueError(f"queries[{idx}] {character_id}: image_paths must be a list.")
        queries.append(
            {
                **row,
                "character_id": character_id,
                "query_id": str(row.get("query_id", character_id)),
                "gt_world_id": str(row.get("gt_world_id", row.get("target_world_id", row.get("world_id", "")))),
                "gt_label": str(row.get("gt_label", "")),
                "mismatch_type": str(row.get("mismatch_type", "")),
                "image_paths": [str(path) for path in image_paths if str(path).strip()],
            }
        )
    if limit_queries is not None:
        queries = queries[: max(0, limit_queries)]
    return queries


def load_optional_cache(path: str | None) -> Dict[str, Any]:
    if not path or not os.path.exists(path):
        return {}
    data = load_json_utf8(path)
    if not isinstance(data, dict):
        raise ValueError(f"cache_json must contain an object: {path}")
    return data


def save_optional_cache(path: str | None, cache: Dict[str, Any]) -> None:
    if path:
        save_json_utf8(path, cache)


def stable_cache_key(*parts: Any) -> str:
    text = json.dumps(parts, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_json_object(text: str) -> Tuple[Optional[Dict[str, Any]], str]:
    raw = (text or "").strip()
    if not raw:
        return None, "empty response"
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed, ""
    except json.JSONDecodeError:
        pass

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL)
    if fenced:
        try:
            parsed = json.loads(fenced.group(1))
            if isinstance(parsed, dict):
                return parsed, ""
        except json.JSONDecodeError as exc:
            return None, f"failed to parse fenced JSON: {exc}"

    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", raw):
        try:
            parsed, _ = decoder.raw_decode(raw[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed, ""
    return None, "no JSON object found in response"


def clamp01(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    return max(0.0, min(1.0, number))


def as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    return [str(value)] if str(value).strip() else []


def normalize_text(text: str) -> str:
    text = text.casefold()
    text = re.sub(r"[_\-]+", " ", text)
    text = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def flatten_attribute_terms(attributes: Dict[str, Any]) -> List[str]:
    terms: List[str] = []
    for key, value in attributes.items():
        if isinstance(value, list):
            terms.extend(str(item) for item in value)
        elif isinstance(value, dict):
            terms.extend(flatten_attribute_terms(value))
        elif value is not None:
            terms.append(str(value))
    return [term for term in terms if term.strip()]


def merge_attribute_dicts(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    scalar_keys = ["character_type", "technology_level", "fantasy_level"]
    list_keys = [
        "clothing",
        "weapon",
        "power_effect",
        "scene",
        "style_tags",
        "semantic_tags",
        "body_features",
        "accessories",
    ]
    for key in list_keys:
        seen: set[str] = set()
        values: List[str] = []
        for item in items:
            for value in as_list(item.get(key)):
                norm = normalize_text(value)
                if norm and norm not in seen:
                    seen.add(norm)
                    values.append(value)
        merged[key] = values
    for key in scalar_keys:
        values = [str(item.get(key, "")).strip() for item in items if str(item.get(key, "")).strip()]
        merged[key] = values[0] if values else ""
    return merged


def image_to_data_url(path: str, max_side: int = 512, quality: int = 80) -> str:
    """Encode an image as a compact data URL for VLM requests.

    Large anime reference images can make local VLM inference exceed a 24GB GPU
    budget. Resize on the client side before sending the request; if Pillow is
    unavailable or decoding fails, fall back to the original file bytes.
    """
    suffix = Path(path).suffix.lower()
    try:
        from PIL import Image

        with Image.open(path) as image:
            image = image.convert("RGB")
            width, height = image.size
            scale = min(1.0, float(max_side) / float(max(width, height)))
            if scale < 1.0:
                new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
                image = image.resize(new_size, Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=quality, optimize=True)
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"
    except Exception:
        mime = "image/png" if suffix == ".png" else "image/jpeg"
        with open(path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("ascii")
        return f"data:{mime};base64,{encoded}"


def openai_compatible_chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, Any]],
    temperature: float = 0.0,
    max_tokens: int = 800,
    timeout: int = 300,
) -> str:
    if not base_url:
        raise ValueError("--base_url is required for openai_compatible provider.")
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = endpoint + "/chat/completions"

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI-compatible request failed: HTTP {exc.code}: {body}") from exc
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"OpenAI-compatible request failed: {type(exc).__name__}: {exc}") from exc
    return str(data["choices"][0]["message"]["content"])


def choose_reference_images(world: Dict[str, Any], count: int) -> List[str]:
    refs = world.get("reference_images", world.get("ref_images", []))
    if not isinstance(refs, list):
        return []
    return [str(path) for path in refs if str(path).strip()][: max(0, count)]
