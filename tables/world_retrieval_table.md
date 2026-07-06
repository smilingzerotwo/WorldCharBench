# World Retrieval Table

This table evaluates whether the target world is retrieved for known-world queries `t1`--`t7`. Diagnostic mismatch queries `t4`--`t7` still have target worlds and are included here. The metric uses the exact `target_world`, not the final compatibility decision.

| method_id | method_name | Top-1 | Top-3 | Top-5 | MRR | notes |
|---|---|---|---|---|---|---|
| 01 | WorldDiffSim style-only | 0.4286 | 0.7143 | 1.0000 | 0.6119 | Style-only candidate retrieval. |
| 02 | VLM joint judging | 0.7143 | 0.7143 | 0.7143 | 0.7526 | Direct joint compatibility ranking. |
| 03 | Decomposed VLM judging | 0.2857 | 0.7143 | 0.7143 | 0.5170 | Separate style and semantic scoring. |
| 04 | WorldDiffSim + decomposed VLM fusion | 0.2857 | 0.4286 | 0.7143 | 0.4418 | Score-level fusion with decomposed VLM score. |
| 05 | WorldDiffSim Top-5 + decomposed VLM reranking | 0.2857 | 0.8571 | 1.0000 | 0.5833 | Top-5 reranking with decomposed score. |
| 06 | WorldDiffSim Top-5 + joint VLM reranking | 0.8571 | 0.8571 | 1.0000 | 0.8857 | Main joint reranking setting. |
| 07 | WorldDiffSim + joint VLM fusion | 0.7143 | 0.8571 | 1.0000 | 0.8143 | Score-level fusion with joint VLM score. |
| 08 | WorldDiffSim Top-5 + joint semantic reranking | 0.8571 | 1.0000 | 1.0000 | 0.9048 | Supplementary semantic reranking variant. |
| 09 | WorldDiffSim Top-5 + VLM semantic reranking | 0.1429 | 0.2857 | 1.0000 | 0.3786 | Supplementary semantic reranking variant. |
