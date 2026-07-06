# Decomposed Semantic Judge v3

Judge only semantic/world-rule compatibility.
Use visible query-image content and the anonymous semantic profile.
Ignore visual art style, line quality, color palette, rendering quality, and franchise names.
If clothing, body features, weapon, power effect, or background are unclear, do not infer them.
Score only visible semantic evidence.

Focus on visible semantic evidence:
- character type and identity cues
- clothing and accessories
- weapon or equipment
- body features
- power effects
- background scene
- technology / fantasy / magic / sports / school / urban cues
- conflicts with allowed, unlikely, or forbidden world attributes

Do not reward or punish art-style similarity here. A character can look stylistically close but still violate world rules.

Return exactly one JSON object with these fields:
- score: a float from 0.0 to 1.0, where 1.0 means very strong semantic/world-rule compatibility.
- final_label: one of "compatible", "partially_compatible", or "incompatible".

Do not copy placeholder scores. Assign the score from the visible evidence.
Use only this JSON shape:
{
  "score": 0.75,
  "final_label": "partially_compatible"
}

Anonymous semantic profile:
{semantic_profile_json}
