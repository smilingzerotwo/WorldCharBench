# Unknown Threshold Sensitivity

Source ranking: `paper_worldcharbench/results/t1-t10-multiimage/09_worlddiffsim_top5_guided_vlm_joint_reranking.csv`

The sweep changes only the unknown decision threshold for Method 06, the corrected joint-reranking pipeline. The metrics follow the final task definition: compatible queries should be accepted into the target world, while mismatch and open-world queries should be rejected as no compatible world.

| threshold | compatible selection | mismatch rejection | open-world rejection | all rejection | overall decision | t7 decision |
|---|---|---|---|---|---|---|
| 0.10 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3000 | kurokos_basketball |
| 0.20 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3000 | kurokos_basketball |
| 0.30 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3000 | kurokos_basketball |
| 0.35 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3000 | kurokos_basketball |
| 0.40 | 1.0000 | 0.2500 | 1.0000 | 0.5714 | 0.7000 | unknown |
| 0.45 | 1.0000 | 0.2500 | 1.0000 | 0.5714 | 0.7000 | unknown |
| 0.50 | 1.0000 | 0.5000 | 1.0000 | 0.7143 | 0.8000 | unknown |
| 0.60 | 1.0000 | 0.5000 | 1.0000 | 0.7143 | 0.8000 | unknown |
| 0.70 | 1.0000 | 0.5000 | 1.0000 | 0.7143 | 0.8000 | unknown |

At the default threshold 0.45, all compatible queries and open-world queries are handled correctly, while only one of four mismatch queries is rejected.
