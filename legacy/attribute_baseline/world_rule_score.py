import argparse
import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except Exception:  # pragma: no cover - optional dependency
    TfidfVectorizer = None
    cosine_similarity = None

DEFAULT_ONTOLOGY_PATH = Path(__file__).with_name("attribute_ontology.json")
SLOTS = [
    "clothing",
    "weapon",
    "material",
    "race_features",
    "profession_symbols",
    "decoration",
    "background_elements",
]
RULE_TARGET_TO_SLOT = {
    "weapon_types": "weapon",
    "clothing_types": "clothing",
    "material_types": "material",
    "race_feature_types": "race_features",
    "profession_symbol_types": "profession_symbols",
    "decoration_types": "decoration",
    "background_types": "background_elements",
}


def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_attribute_ontology(path: Optional[str] = None) -> Dict[str, Any]:
    ontology_path = Path(path) if path else DEFAULT_ONTOLOGY_PATH
    return _load_json(str(ontology_path))


def _norm(text: str) -> str:
    text = text.casefold()
    text = re.sub(r"[_\-]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _dedupe(items: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        if item and item not in seen:
            out.append(item)
            seen.add(item)
    return out


def _iter_entry_variants(entry: Dict[str, Any]) -> List[str]:
    return _dedupe([str(entry.get("term", ""))] + [str(x) for x in entry.get("synonyms", [])])


def _contains_phrase(text: str, phrase: str) -> bool:
    if not phrase:
        return False
    if re.search(r"[a-zA-Z0-9]", phrase):
        pattern = r"(?<![a-zA-Z0-9])" + re.escape(phrase) + r"(?![a-zA-Z0-9])"
        return re.search(pattern, text) is not None
    return phrase in text


def _split_candidates(text: str) -> List[str]:
    chunks = re.split(r"[，。；;、,.!?\n]+| with | and | wearing | carrying | featuring | background | 背景是 | 穿着 | 手持 | 配有 | 带有 ", text)
    chunks = [_norm(chunk) for chunk in chunks if _norm(chunk)]

    latin_tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9_+-]*", text.casefold())
    ngrams: List[str] = []
    for size in range(1, 5):
        for idx in range(0, max(0, len(latin_tokens) - size + 1)):
            ngrams.append(" ".join(latin_tokens[idx: idx + size]))

    return _dedupe(chunks + ngrams + [_norm(text)])


def _sequence_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def _tfidf_similarity(a: str, b: str) -> float:
    if not TfidfVectorizer or not cosine_similarity:
        return 0.0
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
    matrix = vectorizer.fit_transform([a, b])
    return float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])


def _semantic_similarity(a: str, b: str) -> float:
    return max(_sequence_similarity(a, b), _tfidf_similarity(a, b))


def map_attribute_to_category(
    candidate: str,
    slot: str,
    attribute_ontology: Dict[str, Any],
    *,
    fuzzy_threshold: float = 0.86,
    semantic_threshold: float = 0.66,
) -> Optional[Dict[str, Any]]:
    candidate_norm = _norm(candidate)
    if not candidate_norm:
        return None

    best_match: Optional[Dict[str, Any]] = None
    best_score = 0.0

    for entry in attribute_ontology.get("slots", {}).get(slot, []):
        variants = [_norm(v) for v in _iter_entry_variants(entry)]
        canonical = str(entry.get("term", ""))

        for idx, variant in enumerate(variants):
            if not variant:
                continue
            if _contains_phrase(candidate_norm, variant) or _contains_phrase(variant, candidate_norm):
                return {
                    "surface": candidate,
                    "canonical_term": canonical,
                    "category": entry.get("category"),
                    "match_method": "explicit" if idx == 0 else "synonym",
                    "similarity": 1.0,
                }

            seq_score = _sequence_similarity(candidate_norm, variant)
            if seq_score >= fuzzy_threshold and seq_score > best_score:
                best_score = seq_score
                best_match = {
                    "surface": candidate,
                    "canonical_term": canonical,
                    "category": entry.get("category"),
                    "match_method": "fuzzy",
                    "similarity": round(seq_score, 4),
                }

            sem_score = _semantic_similarity(candidate_norm, variant)
            if sem_score >= semantic_threshold and sem_score > best_score:
                best_score = sem_score
                best_match = {
                    "surface": candidate,
                    "canonical_term": canonical,
                    "category": entry.get("category"),
                    "match_method": "semantic",
                    "similarity": round(sem_score, 4),
                }

    return best_match


def extract_attributes(
    character_description: str,
    attribute_ontology: Dict[str, Any],
    *,
    slots: Optional[Sequence[str]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    slot_names = list(slots or SLOTS)
    candidates = _split_candidates(character_description)
    text_norm = _norm(character_description)

    extracted: Dict[str, List[Dict[str, Any]]] = {slot: [] for slot in slot_names}
    seen_keys = set()

    for slot in slot_names:
        for entry in attribute_ontology.get("slots", {}).get(slot, []):
            for idx, variant in enumerate(_iter_entry_variants(entry)):
                variant_norm = _norm(variant)
                if variant_norm and _contains_phrase(text_norm, variant_norm):
                    key = (slot, entry.get("category"), entry.get("term"))
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    extracted[slot].append({
                        "surface": variant,
                        "canonical_term": entry.get("term"),
                        "category": entry.get("category"),
                        "match_method": "explicit" if idx == 0 else "synonym",
                        "similarity": 1.0,
                    })
                    break

        for candidate in candidates:
            mapped = map_attribute_to_category(candidate, slot, attribute_ontology)
            if not mapped:
                continue
            key = (slot, mapped["category"], mapped["canonical_term"])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            extracted[slot].append(mapped)

    return extracted


def infer_style_tags(
    character_description: str,
    world_background: str,
    attribute_ontology: Dict[str, Any],
) -> List[str]:
    combined = _norm(f"{character_description} {world_background}")
    tags: List[str] = []
    for tag, keywords in attribute_ontology.get("rule_tag_keywords", {}).items():
        for keyword in keywords:
            if _contains_phrase(combined, _norm(str(keyword))):
                tags.append(tag)
                break
    return _dedupe(tags)


def _flatten_categories(extracted_attributes: Dict[str, List[Dict[str, Any]]]) -> List[str]:
    categories: List[str] = []
    for items in extracted_attributes.values():
        categories.extend([str(item["category"]) for item in items if item.get("category")])
    return _dedupe(categories)


def _normalize_rule_values(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return _dedupe([str(x) for x in value])
    return [str(value)]


def _coverage(actual: Sequence[str], expected: Sequence[str]) -> float:
    if not expected:
        return 0.0
    return len(set(actual).intersection(expected)) / float(len(expected))


def _build_rule_category_view(
    extracted_attributes: Dict[str, List[Dict[str, Any]]],
    style_tags: List[str],
) -> Dict[str, List[str]]:
    mapped_rule_categories: Dict[str, List[str]] = {}
    for target, slot in RULE_TARGET_TO_SLOT.items():
        mapped_rule_categories[target] = _dedupe(
            [item["category"] for item in extracted_attributes.get(slot, []) if item.get("category")]
        )
    mapped_rule_categories["style_tags"] = style_tags
    mapped_rule_categories["all_categories"] = _flatten_categories(extracted_attributes)
    return mapped_rule_categories


def _resolve_actual_values(
    target_name: str,
    mapped_rule_categories: Dict[str, List[str]],
    extracted_attributes: Dict[str, List[Dict[str, Any]]],
) -> List[str]:
    if target_name in mapped_rule_categories:
        return mapped_rule_categories[target_name]
    if target_name in extracted_attributes:
        return _dedupe([item["canonical_term"] for item in extracted_attributes[target_name]])
    return mapped_rule_categories.get("all_categories", [])


def compute_world_rule_score(
    character_description: str,
    world_rules: Dict[str, Any],
    world_background: str = "",
    attribute_ontology: Optional[Dict[str, Any]] = None,
    ontology_path: Optional[str] = None,
) -> Tuple[float, Dict[str, Any]]:
    ontology = attribute_ontology or load_attribute_ontology(ontology_path)
    extracted_attributes = extract_attributes(character_description, ontology, slots=SLOTS)
    style_tags = infer_style_tags(character_description, world_background, ontology)
    mapped_rule_categories = _build_rule_category_view(extracted_attributes, style_tags)

    rule_match_details: Dict[str, Any] = {}
    bonus = 0.0
    penalty = 0.0

    for rule_key, rule_value in world_rules.items():
        expected = _normalize_rule_values(rule_value)

        if rule_key in {"allowed", "preferred", "required", "forbidden"}:
            actual = mapped_rule_categories.get("all_categories", []) + mapped_rule_categories.get("style_tags", [])
            target_name = "all_categories_plus_style_tags"
            rule_kind = rule_key
        else:
            parts = rule_key.split("_", 1)
            if len(parts) != 2:
                continue
            rule_kind, target_name = parts[0], parts[1]
            actual = _resolve_actual_values(target_name, mapped_rule_categories, extracted_attributes)

        matched = sorted(set(actual).intersection(expected))
        missing = [item for item in expected if item not in matched]

        if rule_kind == "forbidden":
            penalty += min(0.75, 0.45 * (len(matched) / max(1, len(expected))))
        elif rule_kind == "required":
            penalty += 0.35 * (len(missing) / max(1, len(expected)))
        elif rule_kind == "preferred":
            bonus += 0.18 * _coverage(actual, expected)
        elif rule_kind == "allowed":
            bonus += 0.1 * _coverage(actual, expected)

        rule_match_details[rule_key] = {
            "rule_kind": rule_kind,
            "target_name": target_name,
            "expected": expected,
            "actual": actual,
            "matched": matched,
            "missing": missing if rule_kind == "required" else [],
            "forbidden_hits": matched if rule_kind == "forbidden" else [],
        }

    score = 0.78 + bonus - penalty
    score = max(0.0, min(1.0, score))

    details = {
        "extracted_rule_relevant_attributes": extracted_attributes,
        "mapped_rule_categories": mapped_rule_categories,
        "rule_match_details": rule_match_details,
        "world_background": world_background,
    }
    return round(score, 4), details


def _load_world(worlds_path: str, world_id: str) -> Dict[str, Any]:
    worlds = _load_json(worlds_path)
    for world in worlds:
        if world.get("world_id") == world_id:
            return world
    raise ValueError(f"world_id not found: {world_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute text-based world rule compatibility score.")
    parser.add_argument("--character_description", type=str, required=True)
    parser.add_argument("--world_id", type=str, default=None)
    parser.add_argument("--worlds_path", type=str, default="worlds.json")
    parser.add_argument("--ontology_path", type=str, default=str(DEFAULT_ONTOLOGY_PATH))
    parser.add_argument("--save_path", type=str, default="world_rule_score_result.json")
    args = parser.parse_args()

    ontology = load_attribute_ontology(args.ontology_path)
    world_meta: Dict[str, Any] = {}
    world_rules: Dict[str, Any] = {}
    world_background = ""
    if args.world_id:
        world_meta = _load_world(args.worlds_path, args.world_id)
        world_rules = world_meta.get("world_rules", {})
        world_background = str(world_meta.get("world_background", ""))

    world_rule_score, details = compute_world_rule_score(
        character_description=args.character_description,
        world_rules=world_rules,
        world_background=world_background,
        attribute_ontology=ontology,
    )

    output = {
        "world_id": world_meta.get("world_id"),
        "world_name": world_meta.get("world_name"),
        "world_rule_score": world_rule_score,
        **details,
    }

    with open(args.save_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(json.dumps(output, ensure_ascii=False, indent=2))
    print(f"Saved to: {args.save_path}")


if __name__ == "__main__":
    main()
