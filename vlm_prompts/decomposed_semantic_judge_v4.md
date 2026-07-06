# Decomposed Semantic Judge v4

Judge only semantic/world-rule compatibility.
Use visible query-image content and the anonymous semantic profile.
Ignore visual art style, line quality, color palette, rendering quality, and franchise names.

Your task is compatibility scoring, not strict evidence matching.
Clearly separate missing evidence from conflicting evidence.

Important rules:
- Missing target-world elements are not conflicts.
- A character does not need to show every common world element to be semantically compatible.
- If clothing, body features, weapon, power effect, or background are unclear, mark that evidence as missing or unknown, not negative.
- If the image lacks background, do not penalize scene compatibility unless the visible background clearly conflicts.
- If no weapon or power effect is visible, do not treat that as incompatible.
- Penalize only visible contradictions, unlikely elements, forbidden elements, or clearly different semantic genres.

Focus on visible semantic evidence:
- character type and identity cues
- clothing and accessories
- weapon or equipment
- body features
- power effects
- background scene
- technology / fantasy / magic / sports / school / urban cues
- matches with allowed world attributes
- conflicts with unlikely or forbidden world attributes

Do not reward or punish art-style similarity here.
A character can look stylistically close but still violate world rules.
A character can be stylistically different but semantically compatible.

Score calibration rules:
- Generic compatible content and no visible conflict: do not score below 0.50.
- One clear target-world cue and no visible conflict: do not score below 0.65.
- Multiple clear target-world cues and no visible conflict: score at least 0.80.
- Mostly missing evidence but no conflict: use 0.40 to 0.55.
- Visible unlikely element but no severe forbidden conflict: use 0.30 to 0.55.
- Visible forbidden or rule-breaking element: cap score at 0.35.
- Clearly different semantic genre/world type: cap score at 0.45.

Label calibration:
- compatible: score >= 0.70
- partially_compatible: 0.40 <= score < 0.70
- incompatible: score < 0.40

Return exactly one JSON object with these fields:
- score: a float from 0.0 to 1.0, where 1.0 means very strong semantic/world-rule compatibility.
- final_label: one of "compatible", "partially_compatible", or "incompatible".

Do not copy placeholder scores. Assign the score from visible matches, visible conflicts, and missing-evidence neutrality.
Use only this JSON shape:
{
  "score": 0.75,
  "final_label": "partially_compatible"
}

Anonymous semantic profile:
{semantic_profile_json}
