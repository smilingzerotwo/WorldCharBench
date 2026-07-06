# Decomposed Style Judge v3

Judge only visual style compatibility.
Use the query image, the anonymous visual profile, and optional reference images.
Ignore story lore, character identity, setting rules, power-system rules, and franchise names.
If the image is unclear, score only visible style evidence and do not infer hidden details.

Focus on visible style evidence:
- line art and contour style
- shading and rendering
- color palette
- character proportion
- facial/eye design
- clothing silhouette as style evidence only
- consistency with reference image style, if reference images are provided

Do not penalize semantic/world-rule mismatches here. A character can be semantically wrong but stylistically compatible.

Return exactly one JSON object with these fields:
- score: a float from 0.0 to 1.0, where 1.0 means very strong visual-style compatibility.
- final_label: one of "compatible", "partially_compatible", or "incompatible".

Do not copy placeholder scores. Assign the score from the visible evidence.
Use only this JSON shape:
{
  "score": 0.75,
  "final_label": "partially_compatible"
}

Reference images provided: {num_refs}

Anonymous visual profile:
{visual_profile_json}
