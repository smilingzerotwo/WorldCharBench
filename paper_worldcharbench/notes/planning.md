# WorldCharBench Paper Plan

Working title:

WorldCharBench: A Benchmark for Visual Compatibility of AIGC Characters in Anime and Manga Worlds

Positioning:

This thesis should be framed as a pilot benchmark and diagnostic evaluation framework, not a large-scale benchmark paper. The central research story is that image similarity and style metrics can capture visual style, but anime/manga world compatibility also depends on character attributes, scene consistency, fictional world rules, and open-world rejection.

Confirmed Contributions:

1. Define anime/manga world compatibility evaluation for AIGC character images, where a query character is judged against a target fictional world or ranked over candidate worlds.
2. Introduce a diagnostic query taxonomy that decomposes compatibility failures into style_mismatch, attribute_mismatch, scene_mismatch, rule_mismatch, and open_world cases.
3. Construct a pilot benchmark with 10 candidate worlds, 293 reference images, and 10 diagnostic query cases, designed to test both known-world ranking and unknown rejection.
4. Evaluate WorldDiffSim as a style-only baseline and compare it with VLM-based joint judging, decomposed VLM judging, fusion, and reranking variants. The pilot results show that style-only similarity can capture visual compatibility but has limitations on semantic attributes, scene consistency, world rules, and open-world rejection.

Confirmed Benchmark Scale:

- Candidate worlds: 10
- Reference images: 293
- Reference images per world: 24 to 43, average 29.3
- Query cases: 10
- Query label distribution: compatible = 3, incompatible = 4, unknown = 3
- Mismatch distribution: none = 3, style_mismatch = 1, attribute_mismatch = 1, scene_mismatch = 1, rule_mismatch = 1, open_world = 3

Confirmed Data Source Statement:

The data are collected from anime screenshots, with some AI-generated images. TODO: specify which images are AI-generated if this becomes necessary for reproducibility or ethical discussion.

Confirmed Label Protocol:

Each query label is manually specified by the author. The target world is first determined, then the image is checked against the corresponding world card for visual style, character attributes, scene setting, and world rules. If all four aspects match, the query is labeled compatible. If the visual style does not match, it is labeled style_mismatch. If clothing, weapons, body traits, or other character attributes conflict, it is labeled attribute_mismatch. If the character may be plausible but the background scene does not belong to the target world, it is labeled scene_mismatch. If the image contains elements that violate basic world rules, it is labeled rule_mismatch. If the image should not belong to any candidate world, it is labeled open_world/unknown. After labeling, the author manually reviews each query again against the world card to confirm that the label matches the intended diagnostic design.

Confirmed Reportable Results:

| Method | Top-1 | Top-3 | Unknown rejection | AUROC |
|---|---:|---:|---:|---:|
| 01 WorldDiffSim style-only | 0.5714 | 0.7143 | 0.0000 | 0.9048 |
| 02 VLM joint | 0.5714 | 0.7143 | 0.6667 | 0.7619 |
| 03 VLM decomposed judge | 0.8571 | 0.8571 | 0.6667 | 0.6190 |
| 04 WorldDiffSim + VLM fusion | 0.8571 | 0.8571 | 0.6667 | 0.5476 |
| 05 strict VLM split prompt | 0.1429 | 0.5714 | 0.6667 | 0.7619 |
| 06 WorldDiffSim + strict semantic fusion | 0.1429 | 0.5714 | 0.6667 | 0.3810 |
| 07 WorldDiffSim Top-3 + 03 rerank | 0.7143 | 0.7143 | 1.0000 | 0.6667 |
| 08 WorldDiffSim Top-5 + 03 rerank | 0.8571 | 0.8571 | 1.0000 | 0.6667 |

Important Experiment Notes:

- 03 is the VLM decomposed judge result.
- 05 is the later strict split-prompt ablation.
- 05/06 should be treated as strict split-prompt ablations, not the current best method.
- The current recommended pipeline is 08: WorldDiffSim Top-5 candidate recall followed by 03 decomposed-score reranking with `unknown_threshold = 0.45`.
- Main failure case for 08: t2 is incorrectly rejected as unknown because its 03 decomposed score for `darling_in_the_franxx` is 0.18, below the threshold 0.45, even though the correct world is included in the WorldDiffSim Top-5 candidates.
- VLM experiments use multi-image queries, but each candidate world currently provides only a limited sampled reference set to the VLM. In the paper result manifest, `num_reference_images_for_vlm = 1`, so VLM judgments may be sensitive to reference-image sampling. This limitation is separate from WorldDiffSim, which uses the larger reference pool for pairwise style scoring.

Writing Boundary:

- Do not call this a large-scale benchmark.
- Do not overinterpret one-sample mismatch categories.
- Use pilot evidence, diagnostic observation, and preliminary result language.
- Do not invent dataset provenance, citation metadata, implementation details, or missing metrics.
