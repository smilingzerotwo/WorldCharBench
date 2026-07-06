import argparse
import json
import os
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
    seq_score = _sequence_similarity(a, b)
    tfidf_score = _tfidf_similarity(a, b)
    return max(seq_score, tfidf_score)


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
        slot_entries = attribute_ontology.get("slots", {}).get(slot, [])

        for entry in slot_entries:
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


def _constraint_values(config: Dict[str, Any], *keys: str) -> List[str]:
    values: List[str] = []
    for key in keys:
        current = config.get(key)
        if current is None:
            continue
        if isinstance(current, list):
            values.extend(str(x) for x in current)
        else:
            values.append(str(current))
    return _dedupe(values)


def _coverage(actual: Sequence[str], expected: Sequence[str]) -> float:
    if not expected:
        return 0.0
    return len(set(actual).intersection(expected)) / float(len(expected))


def compute_attribute_score(
    character_description: str,
    attribute_constraints: Dict[str, Any],
    attribute_ontology: Optional[Dict[str, Any]] = None,
    ontology_path: Optional[str] = None,
) -> Tuple[float, Dict[str, Any]]:
    ontology = attribute_ontology or load_attribute_ontology(ontology_path)
    slot_names = list(dict.fromkeys(SLOTS + list(attribute_constraints.keys())))

    extracted_attributes = extract_attributes(
        character_description=character_description,
        attribute_ontology=ontology,
        slots=slot_names,
    )

    mapped_categories = {
        slot: _dedupe([item["category"] for item in items if item.get("category")])
        for slot, items in extracted_attributes.items()
    }

    attribute_match_details: Dict[str, Any] = {}
    slot_scores: List[float] = []

    for slot in slot_names:
        cfg = attribute_constraints.get(slot, {}) or {}
        actual_categories = mapped_categories.get(slot, [])

        allowed = _constraint_values(cfg, "allowed_categories", "allowed")
        preferred = _constraint_values(cfg, "preferred_categories", "preferred")
        forbidden = _constraint_values(cfg, "forbidden_categories", "forbidden")
        required = _constraint_values(cfg, "required_categories", "required")

        matched_allowed = sorted(set(actual_categories).intersection(allowed))
        matched_preferred = sorted(set(actual_categories).intersection(preferred))
        matched_forbidden = sorted(set(actual_categories).intersection(forbidden))
        matched_required = sorted(set(actual_categories).intersection(required))
        missing_required = [item for item in required if item not in matched_required]

        score = 0.55
        if allowed:
            score += 0.2 * _coverage(actual_categories, allowed)
        if preferred:
            score += 0.15 * _coverage(actual_categories, preferred)
        if required:
            score += 0.15 * _coverage(actual_categories, required)
            if missing_required:
                score -= 0.2 * (len(missing_required) / len(required))
        if matched_forbidden:
            score -= min(0.55, 0.35 * (len(matched_forbidden) / max(1, len(forbidden))))
        if not any([allowed, preferred, forbidden, required]):
            score = 0.5 if actual_categories else 0.6

        score = max(0.0, min(1.0, score))
        slot_scores.append(score)

        attribute_match_details[slot] = {
            "slot_score": round(score, 4),
            "extracted_attributes": extracted_attributes.get(slot, []),
            "mapped_categories": actual_categories,
            "matched_allowed_categories": matched_allowed,
            "matched_preferred_categories": matched_preferred,
            "matched_required_categories": matched_required,
            "missing_required_categories": missing_required,
            "forbidden_category_hits": matched_forbidden,
            "constraint_summary": {
                "allowed_categories": allowed,
                "preferred_categories": preferred,
                "required_categories": required,
                "forbidden_categories": forbidden,
            },
        }

    final_score = sum(slot_scores) / len(slot_scores) if slot_scores else 0.0
    details = {
        "extracted_attributes": extracted_attributes,
        "mapped_categories": mapped_categories,
        "attribute_match_details": attribute_match_details,
    }
    return round(final_score, 4), details


def _load_world(worlds_path: str, world_id: str) -> Dict[str, Any]:
    worlds = _load_json(worlds_path)
    for world in worlds:
        if world.get("world_id") == world_id:
            return world
    raise ValueError(f"world_id not found: {world_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute text-based attribute compatibility score.")
    parser.add_argument("--character_description", type=str, required=True)
    parser.add_argument("--world_id", type=str, default=None)
    parser.add_argument("--worlds_path", type=str, default="worlds.json")
    parser.add_argument("--ontology_path", type=str, default=str(DEFAULT_ONTOLOGY_PATH))
    parser.add_argument("--save_path", type=str, default="attribute_score_result.json")
    args = parser.parse_args()

    ontology = load_attribute_ontology(args.ontology_path)
    attribute_constraints: Dict[str, Any] = {}
    world_meta: Dict[str, Any] = {}
    if args.world_id:
        world_meta = _load_world(args.worlds_path, args.world_id)
        attribute_constraints = world_meta.get("attribute_constraints", {})

    attribute_score, details = compute_attribute_score(
        character_description=args.character_description,
        attribute_constraints=attribute_constraints,
        attribute_ontology=ontology,
    )

    output = {
        "world_id": world_meta.get("world_id"),
        "world_name": world_meta.get("world_name"),
        "attribute_score": attribute_score,
        **details,
    }

    with open(args.save_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(json.dumps(output, ensure_ascii=False, indent=2))
    print(f"Saved to: {args.save_path}")


if __name__ == "__main__":
    main()
