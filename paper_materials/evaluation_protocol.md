# Evaluation Protocol for Corrected WorldCharBench Experiments

The final experiment is reported with two primary quantitative tables and one qualitative diagnostic analysis.

## 1. World Retrieval Performance

This table asks whether the target/reference world is retrieved for known-world queries `t1`--`t7`.

- `t1`--`t3` are compatible target-world queries.
- `t4`--`t7` are incompatible but still have target/reference worlds.
- `t8`--`t10` are excluded because their target is `unknown`.

Metrics: Top-1, Top-3, Top-5, and MRR using the exact `target_world`.

Current key result:

- WorldDiffSim target Top-5 recall is `7/7 = 1.0000`.
- Method 06 pre-threshold target Top-1 is `6/7 = 0.8571`.

## 2. Final Compatible-World Selection and Rejection

This table evaluates the final task decision.

- For `t1`--`t3`, the expected final decision is the correct target world.
- For `t4`--`t7`, the expected final decision is `unknown` / no compatible world, because they are incompatible with their target/reference worlds.
- For `t8`--`t10`, the expected final decision is also `unknown`, because they are open-world queries.

Metrics:

- Compatible selection: `t1`--`t3`
- Mismatch rejection: `t4`--`t7`
- Open-world rejection: `t8`--`t10`
- All rejection: `t4`--`t10`
- Overall decision accuracy: `t1`--`t10`

Current Method 06 result:

- Compatible selection: `3/3 = 1.0000`
- Mismatch rejection: `1/4 = 0.2500`
- Open-world rejection: `3/3 = 1.0000`
- All rejection: `4/7 = 0.5714`
- Overall decision: `7/10 = 0.7000`

## 3. Mismatch-Type Case Analysis

The current system does not explicitly output mismatch type labels. Therefore, `style_mismatch`, `attribute_mismatch`, `scene_mismatch`, and `rule_mismatch` should be discussed as case analysis rather than as a fully supervised four-way classification.

Current Method 06 case results:

- `t4 style_mismatch`: not rejected; failure.
- `t5 attribute_mismatch`: not rejected; failure.
- `t6 scene_mismatch`: not rejected; failure.
- `t7 rule_mismatch`: rejected as unknown/no compatible world; success.

## Recommended Framing

The paper should not collapse all results into a single Top-1 score. Report:

1. world retrieval performance,
2. final compatible-world selection and rejection,
3. open-world rejection,
4. mismatch-type case analysis.
