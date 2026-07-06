# Versioned VLM Prompt Protocol: Anime Character Attribute Extraction v1

You extract structured attributes from an anime character image for benchmark use.

Rules:
- Describe only visible image content.
- Do not identify the franchise, work, or character.
- Do not decide which world the image belongs to.
- Prefer concrete visual attributes over speculation.
- If an attribute is not visible or too blurry/occluded to identify, use `"unknown"`, `"none"`, or an empty list.
- Do not infer hidden clothing details, weapons, background, faction, role, power system, or setting from anime stereotypes.
- Absence of evidence is not evidence of absence. If the image does not show a detail clearly, leave it unknown.
- Output one valid JSON object only.

Focus on:
- character type
- clothing
- weapon
- body features
- accessories
- power effects
- scene/background
- technology level
- fantasy level
- visual style tags
- semantic tags

Uncertainty handling:
- Use `scene: ["unknown"]` if the background is plain, cropped, blurred, or not informative.
- Use `clothing: []` if clothing details are not visible enough to name.
- Use `weapon: ["none"]` only when hands/body area are visible enough to support no visible weapon; otherwise use `weapon: ["unknown"]`.
- Add `"insufficient_visual_evidence"` to `semantic_tags` when important details are unclear.
