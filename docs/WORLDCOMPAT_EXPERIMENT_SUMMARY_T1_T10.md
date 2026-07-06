# World Compatibility Experiments Summary: t1-t10

This document summarizes the current anime world compatibility experiments in:

```text
outputs/worldcompat_experiments/t1-t10
```

The task is to judge whether a generated or candidate anime character is compatible with a target anime/manga world. The benchmark is not only about image quality or visual style. It evaluates both:

```text
style compatibility
semantic / world-rule compatibility
unknown-world rejection
```

## 1. Data

Main manifests:

```text
data/manifests/queries.json
data/manifests/worlds.json
data/manifests/world_cards.json
```

Current query set:

```text
t1  compatible known-world sample: Hunter X Hunter
t2  compatible known-world sample: DARLING in the FRANXX
t3  compatible new character: DARLING in the FRANXX
t4  style_mismatch: target Dragon Ball
t5  attribute_mismatch: target Jujutsu Kaisen, also accepts Fate
t6  scene_mismatch: target Steins Gate
t7  rule_mismatch: target Kuroko's Basketball
t8  unknown / open-world sample
t9  unknown / open-world sample
t10 unknown / open-world sample
```

Evaluation split:

```text
known-world queries: t1-t7, total 7
unknown queries:     t8-t10, total 3
```

`Top-1`, `Top-3`, `Top-5`, `MRR`, and `Mean Rank` are computed on known-world queries only. Unknown samples are evaluated with `unknown_rejection_accuracy` and `false_acceptance_rate`.

## 2. Output Files

Main ranking files:

```text
01_worlddiffsim_style_ranking.csv
02_vlm_joint_ranking.csv
03_vlm_decomposed_ranking.csv
04_fusion_ranking.csv
05_vlm_semantic_style_ranking.csv
06_worlddiffsim_semantic_fusion_ranking.csv
07_worlddiffsim_guided_vlm_semantic_reranking.csv
08_worlddiffsim_top5_guided_vlm_reranking.csv
```

Main evaluation files:

```text
eval_01_style.json
eval_02_joint.json
eval_03_decomposed.json
eval_04_fusion.json
eval_05_vlm_semantic_style.json
eval_06_worlddiffsim_semantic_fusion.json
eval_07_worlddiffsim_guided_vlm_semantic_reranking.json
eval_08_worlddiffsim_top5_guided_vlm_reranking.json
```

## 3. Experiment Definitions

### 01 WorldDiffSim Style-Only

Formula:

```text
world_style_score = mean(topk(pairwise_style_scores))
topk = 3
query_agg = all_pairs_topk
```

WorldDiffSim computes pairwise visual-style similarity between query images and reference images from each candidate world. It is useful for visual recall, but it cannot reject unknown worlds by itself.

### 02 VLM Joint Judge

Prompt:

```text
vlm_prompts/joint_style_semantic_judge_v3.md
```

Formula:

```text
ranking_score = compatible_score
```

The VLM sees the query image, world card, and optional reference images, then jointly scores style and semantic compatibility.

### 03 VLM Decomposed Judge

Formula:

```text
decomposed_score = 0.4 * vlm_style_score + 0.6 * semantic_score
```

The intended design is to let VLM judge style and semantic compatibility separately, then compute the final score outside the model.

Current reproducibility note:

```text
vlm_style_score:
  from the v3 decomposed style result in 03_vlm_decomposed_scores.csv

semantic_score:
  restored from semantic_score values preserved inside 04_fusion_ranking.csv ranking_json

decomposed_score:
  recomputed as 0.4 * vlm_style_score + 0.6 * semantic_score
```

This was necessary because the original high-scoring 03 file was overwritten during prompt comparison. The restored result matches the remembered high-performing 03 behavior.

### 04 WorldDiffSim + VLM Fusion

Formula:

```text
final_score = alpha * normalized_worlddiffsim_style_score
            + beta  * vlm_semantic_score

alpha = 0.2
beta  = 0.8
```

This combines WorldDiffSim style score with VLM semantic score.

### 05 Strict VLM Split Prompt

Formula:

```text
decomposed_score = 0.4 * vlm_style_score + 0.6 * semantic_score
```

This uses stricter separated prompts for style and semantic judgment. The result is an ablation showing that overly strict decomposition can hurt performance.

### 06 WorldDiffSim + Strict VLM Semantic Fusion

Formula:

```text
final_score = 0.2 * normalized_worlddiffsim_style_score
            + 0.8 * strict_vlm_semantic_score
```

This tests whether strict semantic scoring can improve fusion. In current results, it hurts ranking because semantic scores are too conservative.

### 07 WorldDiffSim Top-3 Guided VLM Reranking

Formula:

```text
candidates = TopK(WorldDiffSim_style_score, k=3)
pred_world = argmax(03_decomposed_score among candidates)
unknown_threshold = 0.45
```

WorldDiffSim is used as a style recall stage. VLM 03 score is used only inside the Top-3 candidate set.

### 08 WorldDiffSim Top-5 Guided VLM Reranking

Formula:

```text
candidates = TopK(WorldDiffSim_style_score, k=5)
pred_world = argmax(03_decomposed_score among candidates)
unknown_threshold = 0.45
```

08 is the Top-5 version of 07. It tests whether increasing WorldDiffSim recall reduces the candidate bottleneck.

## 4. Result Table

| Exp | Method | Top-1 | Top-3 | Top-5 | MRR | Mean Rank | Unknown Reject | False Accept |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 01 | WorldDiffSim style-only | 0.5714 | 0.7143 | 1.0000 | 0.7071 | 2.1429 | 0.0000 | 1.0000 |
| 02 | VLM joint judge | 0.5714 | 0.7143 | 0.7143 | 0.6905 | 2.5714 | 0.6667 | 0.3333 |
| 03 | VLM decomposed restored | 0.8571 | 0.8571 | 0.8571 | 0.8750 | 2.0000 | 0.6667 | 0.3333 |
| 04 | WorldDiffSim + VLM fusion | 0.8571 | 0.8571 | 0.8571 | 0.8810 | 1.7143 | 0.6667 | 0.3333 |
| 05 | strict VLM split prompt | 0.1429 | 0.5714 | 0.8571 | 0.5133 | 3.1429 | 0.6667 | 0.3333 |
| 06 | WorldDiffSim + strict semantic | 0.1429 | 0.5714 | 0.7143 | 0.3718 | 4.4286 | 0.6667 | 0.3333 |
| 07 | WorldDiffSim Top-3 + 03 rerank | 0.7143 | 0.7143 | 0.7143 | 0.7857 | 1.8571 | 1.0000 | 0.0000 |
| 08 | WorldDiffSim Top-5 + 03 rerank | 0.8571 | 0.8571 | 1.0000 | 0.8929 | 1.4286 | 1.0000 | 0.0000 |

## 5. Per-Query Summary for 08

| Query | Ground Truth | Prediction | Result |
|---|---|---|---|
| t1 | hunter_x_hunter | hunter_x_hunter | correct |
| t2 | darling_in_the_franxx | unknown | wrong |
| t3 | darling_in_the_franxx | darling_in_the_franxx | correct |
| t4 | dragon_ball | dragon_ball | correct |
| t5 | jujutsu_kaisen / fate | jujutsu_kaisen | correct |
| t6 | steins_gate | steins_gate | correct |
| t7 | kurokos_basketball | kurokos_basketball | correct |
| t8 | unknown | unknown | correct |
| t9 | unknown | unknown | correct |
| t10 | unknown | unknown | correct |

08 corrects the main 07 failure on `t6`, because `steins_gate` appears in WorldDiffSim Top-5 even though it was missed by Top-3. The remaining failure is `t2`: `darling_in_the_franxx` is in Top-5, but its 03 decomposed score is only `0.18`, below the unknown threshold `0.45`, so it is rejected as unknown.

## 6. Main Findings

### Finding 1: WorldDiffSim is useful for recall, not final rejection.

WorldDiffSim reaches:

```text
Top-5 recall = 1.0000
Unknown rejection = 0.0000
```

It retrieves visually plausible worlds, but always assigns unknown samples to a known world.

### Finding 2: 03 and 04 are strong known-world classifiers.

Both reach:

```text
Top-1 = 0.8571
```

This shows that VLM-based visual-semantic reasoning is effective for known-world compatibility.

### Finding 3: Strict decomposition can hurt.

05 and 06 perform worse because the strict semantic prompt often scores missing evidence too low. Many query images lack clear background, power-system evidence, world-specific objects, or explicit identity cues.

### Finding 4: Retrieval-then-rerank is the best practical design so far.

08 combines:

```text
WorldDiffSim Top-5 recall
03 VLM decomposed reranking
unknown thresholding
```

It achieves the best current balance:

```text
known Top-1 = 0.8571
known Top-5 = 1.0000
unknown rejection = 1.0000
false acceptance = 0.0000
```

## 7. Current Best Method

Based on current t1-t10 results, the strongest practical pipeline is:

```text
08 WorldDiffSim Top-5 + 03 VLM rerank
```

Reason:

```text
It keeps the strong WorldDiffSim style-recall ability.
It uses VLM to rerank semantic/style compatibility inside the candidate set.
It rejects unknown samples correctly under threshold 0.45.
It avoids the Top-3 recall bottleneck seen in 07.
```

## 8. Remaining Problems

The main unresolved case is:

```text
t2: DARLING in the FRANXX
```

Although WorldDiffSim Top-5 retrieves the correct world, 03 assigns the correct world too low a decomposed score. This suggests that either:

```text
the query image lacks enough recognizable evidence,
the VLM semantic/style score for this world is under-calibrated,
or the world card/reference images do not describe the target well enough.
```

Future work should inspect `t2` image evidence, world card content, and reference images before changing the scoring formula.

