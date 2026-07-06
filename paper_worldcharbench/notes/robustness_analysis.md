# Robustness Analysis Notes

This note records lightweight robustness materials for the corrected multi-image 09 pipeline:

`WorldDiffSim Top-5 + joint VLM rerank`

Source ranking:

- `paper_worldcharbench/results/t1-t10-multiimage/09_worlddiffsim_top5_guided_vlm_joint_reranking.csv`

Generated paper-facing outputs:

- `paper_materials/unknown_threshold_sensitivity.md`
- `paper_materials/unknown_threshold_sensitivity.csv`
- `paper_materials/bootstrap_ci.md`
- `figures/threshold_sensitivity_plot.png`
- `figures/threshold_sensitivity_plot.pdf`

## Unknown Threshold Sensitivity

The corrected 09 pipeline is sensitive to the unknown threshold in a diagnostically useful way:

- Thresholds up to 0.35 accept t7 as `kurokos_basketball`, but they also falsely accept all open-world queries.
- Thresholds from 0.40 to 0.70 reject all open-world queries, but they also reject t7 as `unknown`.
- At the default threshold 0.45, known-world Top-1 is 0.7143, Top-5 is 1.0000, unknown rejection is 1.0000, false acceptance is 0.0000, and overall decision accuracy is 0.8000.

Suggested paper wording:

Because unknown rejection depends on a score threshold, we sweep the threshold for the corrected joint-reranking pipeline. The sweep reveals a tradeoff between accepting rule-mismatch known-world cases and rejecting open-world queries. In this pilot, threshold 0.45 rejects all open-world queries but also rejects the rule-mismatch t7 case as unknown. This supports reporting unknown rejection as a diagnostic behavior rather than claiming that one threshold is statistically optimal.

## Bootstrap Confidence Intervals

The current `paper_materials/bootstrap_ci.md` uses query-level bootstrap resampling over the corrected 09 joint-reranking output. The intervals should be interpreted as pilot uncertainty estimates only, because there are only 10 query cases.

Suggested paper wording:

We report query-level bootstrap confidence intervals as a lightweight robustness check. The intervals are wide for ranking and decision metrics, reflecting the limited query count. Therefore, the results should be read as diagnostic pilot evidence rather than statistically conclusive benchmark comparisons.
