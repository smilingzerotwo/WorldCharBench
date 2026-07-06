# Per-Query Final Decision Table

This table uses the final task decision: compatible cases should be assigned to their target world, while mismatch and open-world cases should be rejected as unknown/no compatible world.

| query_id | target/reference world | case type | expected final decision | WorldDiffSim Top-5 target? | 06 pre-threshold top1 | 06 final decision | target-world VLM judgment | correct? | analysis |
|---|---|---|---|---|---|---|---|---|---|
| t1 | hunter_x_hunter | compatible | hunter_x_hunter | yes | hunter_x_hunter / 0.9000 | hunter_x_hunter | compatible (style=0.9500, semantic=0.9000, score=0.9000) | yes | compatible world selected |
| t2 | darling_in_the_franxx | compatible | darling_in_the_franxx | yes | darling_in_the_franxx / 0.7500 | darling_in_the_franxx | partially_compatible (style=0.8500, semantic=0.6500, score=0.7500) | yes | compatible world selected |
| t3 | darling_in_the_franxx | compatible | darling_in_the_franxx | yes | darling_in_the_franxx / 0.8500 | darling_in_the_franxx | compatible (style=0.8500, semantic=0.8500, score=0.8500) | yes | compatible world selected |
| t4 | dragon_ball | style_mismatch | unknown | yes | dragon_ball / 0.9500 | dragon_ball | compatible (style=0.9500, semantic=0.9500, score=0.9500) | no | style_mismatch not rejected |
| t5 | jujutsu_kaisen | attribute_mismatch | unknown | yes | jujutsu_kaisen / 0.8600 | jujutsu_kaisen | compatible (style=0.8500, semantic=0.8800, score=0.8600) | no | attribute_mismatch not rejected |
| t6 | steins_gate | scene_mismatch | unknown | yes | hunter_x_hunter / 0.4500 | hunter_x_hunter | incompatible (style=0.6500, semantic=0.3500, score=0.3500) | no | scene_mismatch not rejected |
| t7 | kurokos_basketball | rule_mismatch | unknown | yes | kurokos_basketball / 0.3500 | unknown | incompatible (style=0.6500, semantic=0.2500, score=0.3500) | yes | rule_mismatch rejected |
| t8 | unknown | open_world | unknown | N/A | dragon_ball / 0.3500 | unknown | N/A | yes | open-world rejected |
| t9 | unknown | open_world | unknown | N/A | a_certain_scientific_railgun / 0.3500 | unknown | N/A | yes | open-world rejected |
| t10 | unknown | open_world | unknown | N/A | steins_gate / 0.3500 | unknown | N/A | yes | open-world rejected |
