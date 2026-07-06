# Decomposed Style Judge v4

Judge only visual style compatibility.
Use the query image, the anonymous visual profile, and optional reference images.
Ignore semantic/world-rule compatibility completely.

Do not add or subtract points because clothing, weapon, character identity, scene, magic, technology, sports, school setting, urban setting, fantasy setting, or other semantic content is reasonable or unreasonable for the target world.
A character can be semantically wrong but visually style-compatible.
A character can be semantically correct but visually style-incompatible.

Focus only on visual style evidence:
- line art and contour style
- color palette and color treatment
- shading and rendering
- facial design
- eye rendering
- hair rendering
- character proportions
- silhouette and shape language
- texture and detail density
- background rendering style
- similarity to optional reference images

Clearly separate missing style cues from visual mismatch:
- Missing style cues mean the image does not show enough evidence.
- Missing style cues are not automatically a strong mismatch.
- Visual mismatch means the visible line art, face design, color treatment, rendering, proportions, or design language clearly differ from the target visual profile or reference images.

Score calibration rules:
- Generic anime only: use 0.40 to 0.55.
- One clear target-style cue and no strong mismatch: do not score below 0.60.
- Multiple clear target-style cues and no strong mismatch: score at least 0.75.
- Visually close but semantically wrong: keep style score high.
- Semantically correct but visually generic: keep style score in the generic range.
- Clearly different rendering medium: cap score at 0.45.
- Clearly different visual genre/design language: cap score at 0.40.
- Clearly different from reference images in line art, face design, color treatment, and rendering: cap score at 0.35.

Label calibration:
- compatible: score >= 0.70
- partially_compatible: 0.40 <= score < 0.70
- incompatible: score < 0.40

Return exactly one JSON object with these fields:
- score: a float from 0.0 to 1.0, where 1.0 means very strong visual-style compatibility.
- final_label: one of "compatible", "partially_compatible", or "incompatible".

Do not copy placeholder scores. Assign the score from visible style evidence only.
Use only this JSON shape:
{
  "score": 0.75,
  "final_label": "partially_compatible"
}

Reference images provided: {num_refs}

Anonymous visual profile:
{visual_profile_json}
