# Final Decision and Rejection Table

This table evaluates the final compatibility decision. For `t1`--`t3`, the expected output is the correct compatible world. For `t4`--`t7`, the expected output is rejection/unknown because these are incompatible known-world-like queries. For `t8`--`t10`, the expected output is also rejection/unknown because they are open-world queries.

| method_id | method_name | compatible selection | mismatch rejection | open-world rejection | all rejection | overall decision | notes |
|---|---|---|---|---|---|---|---|
| 01 | WorldDiffSim style-only | 1/3 (0.3333) | 0/4 (0.0000) | 0/3 (0.0000) | 0/7 (0.0000) | 1/10 (0.1000) | Style-only candidate retrieval. |
| 02 | VLM joint judging | 3/3 (1.0000) | 1/4 (0.2500) | 3/3 (1.0000) | 4/7 (0.5714) | 7/10 (0.7000) | Direct joint compatibility ranking. |
| 03 | Decomposed VLM judging | 0/3 (0.0000) | 3/4 (0.7500) | 2/3 (0.6667) | 5/7 (0.7143) | 5/10 (0.5000) | Separate style and semantic scoring. |
| 04 | WorldDiffSim + decomposed VLM fusion | 0/3 (0.0000) | 1/4 (0.2500) | 1/3 (0.3333) | 2/7 (0.2857) | 2/10 (0.2000) | Score-level fusion with decomposed VLM score. |
| 05 | WorldDiffSim Top-5 + decomposed VLM reranking | 0/3 (0.0000) | 3/4 (0.7500) | 3/3 (1.0000) | 6/7 (0.8571) | 6/10 (0.6000) | Top-5 reranking with decomposed score. |
| 06 | WorldDiffSim Top-5 + joint VLM reranking | 3/3 (1.0000) | 1/4 (0.2500) | 3/3 (1.0000) | 4/7 (0.5714) | 7/10 (0.7000) | Main joint reranking setting. |
| 07 | WorldDiffSim + joint VLM fusion | 3/3 (1.0000) | 0/4 (0.0000) | 0/3 (0.0000) | 0/7 (0.0000) | 3/10 (0.3000) | Score-level fusion with joint VLM score. |
| 08 | WorldDiffSim Top-5 + joint semantic reranking | 3/3 (1.0000) | 1/4 (0.2500) | 3/3 (1.0000) | 4/7 (0.5714) | 7/10 (0.7000) | Supplementary semantic reranking variant. |
| 09 | WorldDiffSim Top-5 + VLM semantic reranking | 0/3 (0.0000) | 3/4 (0.7500) | 3/3 (1.0000) | 6/7 (0.8571) | 6/10 (0.6000) | Supplementary semantic reranking variant. |
