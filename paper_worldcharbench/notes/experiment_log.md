# Experiment Log

This file records experiment details for thesis writing.

## Data and Queries

Current manifests:

- `data/manifests/queries.json`
- `data/manifests/worlds.json`
- `data/manifests/world_cards.json`

Current output directory:

- `outputs/worldcompat_experiments/t1-t10`

Current query design:

| Query | Description |
|---|---|
| t1 | Compatible with Hunter X Hunter |
| t2 | Compatible with DARLING in the FRANXX |
| t3 | New compatible character for DARLING in the FRANXX |
| t4 | style_mismatch targeting Dragon Ball |
| t5 | attribute_mismatch targeting Jujutsu Kaisen; Fate is also acceptable |
| t6 | scene_mismatch targeting Steins Gate |
| t7 | rule_mismatch targeting Kuroko's Basketball |
| t8 | unknown/open-world |
| t9 | unknown/open-world |
| t10 | unknown/open-world |

## Prompt Files

- `vlm_prompts/joint_style_semantic_judge_v3.md`
- `vlm_prompts/decomposed_style_judge_v3.md`
- `vlm_prompts/decomposed_semantic_judge_v3.md`
- `vlm_prompts/decomposed_style_judge_v4.md`
- `vlm_prompts/decomposed_semantic_judge_v4.md`

## Important Experiment Notes

- 03 is the VLM decomposed judge result.
- 03 uses `decomposed_score = 0.4 * style_score + 0.6 * semantic_score`.
- 05 is the later strict split-prompt ablation.

## Correction: Multi-Image VLM Evaluation (2026-06-11)

The original VLM scripts only passed `image_paths[:1]` to the VLM even when a query contained three images. This has been corrected by adding `--max_query_images`; the corrected multi-image run uses `--max_query_images 3` and stores its outputs under:

`paper_worldcharbench/results/t1-t10-multiimage`

The original `outputs/worldcompat_experiments/t1-t10` files are kept unchanged for provenance. For paper writing, prefer the corrected multi-image results unless explicitly discussing the earlier single-image implementation.

Corrected multi-image summary:

| Method | Top-1 | Top-3 | Top-5 | Unknown reject | False accept | AUROC | Note |
|---|---:|---:|---:|---:|---:|---:|---|
| 01 WorldDiffSim style-only | 0.571 | 0.714 | 1.000 | 0.000 | 1.000 | 0.905 | Reused; WorldDiffSim already aggregates all query images |
| 02 VLM joint judge | 0.714 | 0.714 | 0.714 | 1.000 | 0.000 | 0.762 | Corrected to use three query images |
| 03 VLM decomposed judge | 0.000 | 0.714 | 0.714 | 0.667 | 0.333 | 0.429 | Multi-image decomposed prompt becomes over-conservative |
| 04 WorldDiffSim + decomposed semantic fusion | 0.000 | 0.571 | 0.857 | 0.333 | 0.667 | 0.286 | Inherits decomposed semantic-score weakness |
| 08 WorldDiffSim Top-5 + decomposed rerank | 0.000 | 0.857 | 1.000 | 1.000 | 0.000 | 0.571 | Rejects many known queries under threshold 0.45 |
| 09 WorldDiffSim Top-5 + joint VLM rerank | 0.714 | 0.857 | 1.000 | 1.000 | 0.000 | 0.762 | Recommended corrected reranking variant |
| 09 WorldDiffSim + joint VLM fusion | 0.857 | 0.857 | 1.000 | 0.000 | 1.000 | 0.714 | Good known-world ranking, poor unknown rejection |

Key diagnostic observations:

1. The t2 failure was caused by the single-image VLM implementation, not by the intended experimental design. In the corrected joint multi-image run, t2 is ranked as `darling_in_the_franxx`.
2. The decomposed multi-image semantic prompt assigns zero semantic score to t2 for all candidate worlds, so it should be treated as a diagnostic failure rather than the main recommended pipeline.
3. The corrected recommended pipeline is `WorldDiffSim Top-5 + joint VLM rerank`, because it keeps Top-5 known-world recall, correctly rejects all open-world queries in this pilot, and fixes t2.
4. Remaining failures are mostly diagnostic: t6 scene mismatch is ranked as `hunter_x_hunter`, and t7 rule mismatch is rejected as unknown under the 0.45 threshold.

## Method Summary

| ID | Method | Formula / Decision |
|---|---|---|
| 01 | WorldDiffSim style-only | `world_style_score = mean(topk(pairwise_style_scores))`, `topk = 3`, `query_agg = all_pairs_topk` |
| 02 | VLM joint judge | `ranking_score = compatible_score` |
| 03 | VLM decomposed judge | `decomposed_score = 0.4 * vlm_style_score + 0.6 * semantic_score` |
| 04 | WorldDiffSim + VLM fusion | `final_score = 0.2 * normalized_worlddiffsim_style_score + 0.8 * vlm_semantic_score` |
| 05 | strict VLM split prompt | `decomposed_score = 0.4 * vlm_style_score + 0.6 * semantic_score` |
| 06 | WorldDiffSim + strict semantic fusion | `final_score = 0.2 * normalized_worlddiffsim_style_score + 0.8 * strict_vlm_semantic_score` |
| 07 | WorldDiffSim Top-3 + 03 rerank | candidates = TopK(WorldDiffSim, k=3), rerank by 03 decomposed_score, unknown_threshold = 0.45 |
| 08 | WorldDiffSim Top-5 + 03 rerank | candidates = TopK(WorldDiffSim, k=5), rerank by 03 decomposed_score, unknown_threshold = 0.45 |

## Results

| ID | Top-1 | Top-3 | Top-5 | MRR | Unknown reject | False accept | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| 01 | 0.5714 | 0.7143 | 1.0000 | 0.7071 | 0.0000 | 1.0000 | Style-only baseline |
| 02 | 0.5714 | 0.7143 | 0.7143 | 0.6905 | 0.6667 | 0.3333 | Joint prompt |
| 03 | 0.8571 | 0.8571 | 0.8571 | 0.8750 | 0.6667 | 0.3333 | Decomposed VLM result |
| 04 | 0.8571 | 0.8571 | 0.8571 | 0.8810 | 0.6667 | 0.3333 | Fusion |
| 05 | 0.1429 | 0.5714 | 0.8571 | 0.5133 | 0.6667 | 0.3333 | Strict split-prompt ablation |
| 06 | 0.1429 | 0.5714 | 0.7143 | 0.3718 | 0.6667 | 0.3333 | Strict semantic fusion ablation |
| 07 | 0.7143 | 0.7143 | 0.7143 | 0.7857 | 1.0000 | 0.0000 | Top-3 recall bottleneck for t2 and t6 |
| 08 | 0.8571 | 0.8571 | 1.0000 | 0.8929 | 1.0000 | 0.0000 | Legacy single-image recommended pipeline, superseded by the corrected multi-image run |

## Legacy Single-Image Pipeline

Before the multi-image VLM implementation correction, the recommended pipeline was 08: WorldDiffSim Top-5 + 03 VLM rerank. This section is kept as a provenance note and should not be used as the main paper result.

Reasons:

1. WorldDiffSim provides style-based candidate recall.
2. Top-5 recall covers the correct world for t1--t7 in the current pilot.
3. 03 reranks within the recalled candidate set.
4. `unknown_threshold = 0.45` correctly rejects t8--t10.
5. It avoids the Top-3 recall bottleneck observed in 07.

## Main Legacy Failure Case

t2, DARLING in the FRANXX, is wrongly predicted as unknown by 08. The correct world enters the WorldDiffSim Top-5 candidate set, but the 03 decomposed score for `darling_in_the_franxx` is only 0.18, which is lower than the unknown threshold 0.45.

Need to inspect:

1. t2 query images.
2. `darling_in_the_franxx` world card.
3. reference images.
4. 03 style_score, semantic_score, and decomposed_score for t2 against each world.

## Commands

08 reranking command:

```powershell
.\.venv\Scripts\python.exe -B scripts\rerank_worlddiffsim_guided_vlm_semantic.py `
  --style_ranking_csv outputs\worldcompat_experiments\t1-t10\01_worlddiffsim_style_ranking.csv `
  --vlm_scores_csv outputs\worldcompat_experiments\t1-t10\03_vlm_decomposed_scores.csv `
  --queries_json data\manifests\queries.json `
  --output_csv outputs\worldcompat_experiments\t1-t10\08_worlddiffsim_top5_guided_vlm_reranking.csv `
  --output_json outputs\worldcompat_experiments\t1-t10\08_worlddiffsim_top5_guided_vlm_reranking.json `
  --topk 5 `
  --vlm_score_column decomposed_score `
  --unknown_threshold 0.45
```

08 evaluation command:

```powershell
.\.venv\Scripts\python.exe -B scripts\evaluate_worldcompat_benchmark.py `
  --ranking_csv outputs\worldcompat_experiments\t1-t10\08_worlddiffsim_top5_guided_vlm_reranking.csv `
  --queries_json data\manifests\queries.json `
  --output_json outputs\worldcompat_experiments\t1-t10\eval_08_worlddiffsim_top5_guided_vlm_reranking.json `
  --group_by_mismatch_type
```
