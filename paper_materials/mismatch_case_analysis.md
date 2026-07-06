# Mismatch-Type Case Analysis

This note summarizes `t4`--`t7` under the final decision protocol: mismatch queries should be rejected as `unknown` / no compatible world.

| query | target/reference world | mismatch type | Method 06 final decision | result | interpretation |
|---|---|---|---|---|---|
| t4 | dragon_ball | style_mismatch | dragon_ball | failure | The style mismatch is not rejected. |
| t5 | jujutsu_kaisen | attribute_mismatch | jujutsu_kaisen | failure | The attribute mismatch is not rejected. |
| t6 | steins_gate | scene_mismatch | hunter_x_hunter | failure | The scene mismatch is not rejected; reranking selects a different world. |
| t7 | kurokos_basketball | rule_mismatch | unknown | success | The rule mismatch is rejected as no compatible world. |

## Interpretation

Method 06 succeeds on the rule-mismatch case but fails to reject the style, attribute, and scene mismatch cases. This shows that the current joint VLM reranking strategy can handle some world-rule conflicts but remains weak on style-only mismatch, fine-grained character-attribute mismatch, and scene mismatch.

## Paper-Facing Wording

The diagnostic cases reveal uneven rejection behavior. The rule-mismatch query `t7` is successfully rejected, suggesting that the VLM can penalize explicit world-rule violations. However, `t4`, `t5`, and `t6` are not rejected, indicating that visual style mismatch, fine-grained attribute mismatch, and scene mismatch remain challenging under the current scoring and thresholding strategy.
