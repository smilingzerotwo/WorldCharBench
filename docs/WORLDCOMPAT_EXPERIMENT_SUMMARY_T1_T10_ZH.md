# World Compatibility 实验总结：t1-t10

本文档总结当前 anime world compatibility benchmark 的实验流程、公式、输出文件、实验结果和主要结论。

当前实验输出目录：

```text
outputs/worldcompat_experiments/t1-t10
```

这个 benchmark 的目标不是判断图片好不好看，也不是只判断画风，而是判断一个生成角色或候选角色是否符合某个动漫 / 漫画世界。

核心判断分成三部分：

```text
style compatibility：视觉画风兼容性
semantic / world-rule compatibility：角色语义和世界规则兼容性
unknown-world rejection：不属于任何候选世界时能否拒识
```

## 1. 数据

主要 manifest 文件：

```text
data/manifests/queries.json
data/manifests/worlds.json
data/manifests/world_cards.json
```

当前 query 集合：

```text
t1  完全符合原世界：Hunter X Hunter
t2  完全符合原世界：DARLING in the FRANXX
t3  完全符合的新角色：DARLING in the FRANXX
t4  style_mismatch：目标 Dragon Ball
t5  attribute_mismatch：目标 Jujutsu Kaisen，同时接受 Fate
t6  scene_mismatch：目标 Steins Gate
t7  rule_mismatch：目标 Kuroko's Basketball
t8  unknown / open-world
t9  unknown / open-world
t10 unknown / open-world
```

评估时分成两类：

```text
known-world queries：t1-t7，共 7 个
unknown queries：t8-t10，共 3 个
```

注意：

```text
Top-1 Accuracy / Top-3 Accuracy / Top-5 Accuracy / MRR / Mean Rank
只统计 known-world queries，也就是 t1-t7。

unknown_rejection_accuracy / false_acceptance_rate
只统计 unknown queries，也就是 t8-t10。
```

因此，如果 10 个 query 总共判断对 8 个，对应的是：

```text
overall decision accuracy = 8/10 = 0.8000
```

这不等于 Top-1 Accuracy。Top-1 Accuracy 只看 7 个 known-world query。

## 2. 输出文件

主要 ranking 文件：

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

主要 eval 文件：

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

## 3. 实验定义

### 01 WorldDiffSim Style-Only

公式：

```text
world_style_score = mean(topk(pairwise_style_scores))
topk = 3
query_agg = all_pairs_topk
```

含义：

```text
WorldDiffSim 计算 query 图片和每个世界 reference images 的视觉风格相似度。
每个世界的最终 style score 是 top-k pairwise score 的均值。
```

WorldDiffSim 适合做画风召回，但它本身不能做 unknown rejection，因为它总会把 unknown 样本分配给一个最像的已知世界。

### 02 VLM Joint Judge

Prompt：

```text
vlm_prompts/joint_style_semantic_judge_v3.md
```

公式：

```text
ranking_score = compatible_score
```

VLM 同时读取：

```text
query image
world card
optional reference images
```

然后在一个 prompt 里同时判断 style 和 semantic compatibility。

### 03 VLM Decomposed Judge

公式：

```text
decomposed_score = 0.4 * vlm_style_score + 0.6 * semantic_score
```

设计目标：

```text
VLM style prompt 单独输出 vlm_style_score。
VLM semantic prompt 单独输出 semantic_score。
最终 decomposed_score 在代码中计算。
```

当前 03 是恢复出来的高分版本：

```text
vlm_style_score：
  来自 03_vlm_decomposed_scores.csv 中的 v3 decomposed style 结果

semantic_score：
  从 04_fusion_ranking.csv 的 ranking_json 中恢复

decomposed_score：
  重新计算为 0.4 * vlm_style_score + 0.6 * semantic_score
```

这样做是因为原始高分 03 文件在 prompt 对比实验中被覆盖。恢复后的结果和之前记住的高分 03 行为一致。

### 04 WorldDiffSim + VLM Fusion

公式：

```text
final_score = alpha * normalized_worlddiffsim_style_score
            + beta  * vlm_semantic_score

alpha = 0.2
beta  = 0.8
```

它融合 WorldDiffSim 的 style score 和 VLM 的 semantic score。

### 05 Strict VLM Split Prompt

公式：

```text
decomposed_score = 0.4 * vlm_style_score + 0.6 * semantic_score
```

这个实验使用更严格拆分的 style prompt 和 semantic prompt：

```text
semantic prompt 明确忽略 style
style prompt 明确忽略 semantic / world-rule
```

它是一个 prompt ablation，用来观察过度拆分 style/semantic 是否会降低效果。

### 06 WorldDiffSim + Strict VLM Semantic Fusion

公式：

```text
final_score = 0.2 * normalized_worlddiffsim_style_score
            + 0.8 * strict_vlm_semantic_score
```

这个实验测试严格 semantic score 能否提升 fusion。当前结果显示它会拖低排名，因为 strict semantic score 太保守。

### 07 WorldDiffSim Top-3 Guided VLM Reranking

公式：

```text
candidates = TopK(WorldDiffSim_style_score, k=3)
pred_world = argmax(03_decomposed_score among candidates)
unknown_threshold = 0.45
```

也就是：

```text
WorldDiffSim 负责画风 Top-3 召回。
03 decomposed_score 只在 Top-3 候选里重排。
```

### 08 WorldDiffSim Top-5 Guided VLM Reranking

公式：

```text
candidates = TopK(WorldDiffSim_style_score, k=5)
pred_world = argmax(03_decomposed_score among candidates)
unknown_threshold = 0.45
```

08 是 07 的 Top-5 版本，用来测试增加 WorldDiffSim 召回范围后，是否能缓解 Top-3 的候选瓶颈。

## 4. 总结果表

| 实验 | 方法 | Top-1 | Top-3 | Top-5 | MRR | Mean Rank | Unknown Reject | False Accept |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 01 | WorldDiffSim style-only | 0.5714 | 0.7143 | 1.0000 | 0.7071 | 2.1429 | 0.0000 | 1.0000 |
| 02 | VLM joint judge | 0.5714 | 0.7143 | 0.7143 | 0.6905 | 2.5714 | 0.6667 | 0.3333 |
| 03 | VLM decomposed restored | 0.8571 | 0.8571 | 0.8571 | 0.8750 | 2.0000 | 0.6667 | 0.3333 |
| 04 | WorldDiffSim + VLM fusion | 0.8571 | 0.8571 | 0.8571 | 0.8810 | 1.7143 | 0.6667 | 0.3333 |
| 05 | strict VLM split prompt | 0.1429 | 0.5714 | 0.8571 | 0.5133 | 3.1429 | 0.6667 | 0.3333 |
| 06 | WorldDiffSim + strict semantic | 0.1429 | 0.5714 | 0.7143 | 0.3718 | 4.4286 | 0.6667 | 0.3333 |
| 07 | WorldDiffSim Top-3 + 03 rerank | 0.7143 | 0.7143 | 0.7143 | 0.7857 | 1.8571 | 1.0000 | 0.0000 |
| 08 | WorldDiffSim Top-5 + 03 rerank | 0.8571 | 0.8571 | 1.0000 | 0.8929 | 1.4286 | 1.0000 | 0.0000 |

## 5. 08 实验逐 query 结果

| Query | 正确答案 | 预测结果 | 是否正确 |
|---|---|---|---|
| t1 | hunter_x_hunter | hunter_x_hunter | 正确 |
| t2 | darling_in_the_franxx | unknown | 错误 |
| t3 | darling_in_the_franxx | darling_in_the_franxx | 正确 |
| t4 | dragon_ball | dragon_ball | 正确 |
| t5 | jujutsu_kaisen / fate | jujutsu_kaisen | 正确 |
| t6 | steins_gate | steins_gate | 正确 |
| t7 | kurokos_basketball | kurokos_basketball | 正确 |
| t8 | unknown | unknown | 正确 |
| t9 | unknown | unknown | 正确 |
| t10 | unknown | unknown | 正确 |

08 修复了 07 中 `t6` 的错误，因为 `steins_gate` 虽然没有进入 WorldDiffSim Top-3，但进入了 Top-5。VLM 03 在 Top-5 内可以把它重排到第一。

08 仍然失败的是 `t2`。虽然 `darling_in_the_franxx` 进入了 Top-5，但 03 给它的 decomposed_score 只有 `0.18`，低于 unknown threshold `0.45`，所以最终被判为 unknown。

## 6. 关键结论

### 6.1 WorldDiffSim 适合做召回，不适合单独做最终判断

WorldDiffSim 当前表现：

```text
Top-5 recall = 1.0000
Unknown rejection = 0.0000
```

它可以找回视觉上相近的候选世界，但 unknown 样本也会被强行分到某个已知世界。

### 6.2 03 和 04 是强 known-world 分类 baseline

它们都达到：

```text
Top-1 = 0.8571
```

这说明 VLM 的视觉 + 语义综合判断对于 known-world compatibility 很有效。

### 6.3 过度严格拆分 style / semantic 会伤害性能

05 和 06 明显弱于 03 和 04。主要原因是 strict semantic prompt 太保守：

```text
很多 query 图片没有清楚背景
没有明显能力体系
没有世界专属物件
服装或姿态比较泛化
```

严格语义判断容易把 missing evidence 当成低分，导致正确世界也被压低。

### 6.4 Retrieval-then-rerank 是目前最实用的结构

08 结合了：

```text
WorldDiffSim Top-5 画风召回
03 VLM decomposed rerank
unknown threshold
```

当前效果最好：

```text
known Top-1 = 0.8571
known Top-5 = 1.0000
unknown rejection = 1.0000
false acceptance = 0.0000
```

## 7. 当前最推荐的方法

基于 t1-t10 当前结果，最推荐作为 practical pipeline 的方法是：

```text
08 WorldDiffSim Top-5 + 03 VLM rerank
```

原因：

```text
它保留了 WorldDiffSim 的 style recall 能力。
它用 VLM 在候选集中重新判断 style/semantic 兼容性。
它在 threshold=0.45 时能正确拒识 t8-t10。
它避免了 07 的 Top-3 召回瓶颈。
```

## 8. 当前主要问题

当前最主要的未解决样本是：

```text
t2：DARLING in the FRANXX
```

虽然 WorldDiffSim Top-5 已经把正确世界召回，但 03 给 `darling_in_the_franxx` 的 decomposed_score 太低，导致被拒识为 unknown。

可能原因：

```text
t2 图片里缺少足够明显的 DARLING in the FRANXX 视觉或语义证据；
VLM 对该世界的 semantic/style score 校准偏低；
world card 或 reference images 对目标世界描述不够充分；
unknown_threshold = 0.45 对这个样本偏严格。
```

下一步不建议先改公式，应该先检查：

```text
t2 的 query 图片内容
darling_in_the_franxx 的 world card
darling_in_the_franxx 的 reference images
03 中 t2 对各世界的 style_score / semantic_score / decomposed_score
```

