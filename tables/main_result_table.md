# Main Result Summary Table

Source: corrected multi-image VLM run in `paper_worldcharbench/results/t1-t10-multiimage`. This summary follows the final task definition: target-world retrieval is evaluated on `t1`--`t7`, while the final decision evaluates compatible-world selection for `t1`--`t3` and rejection for `t4`--`t10`. The earlier single-image VLM ablations 05--07 are not mixed into this corrected main table.

| method_id | method_name | Target Top-1 | Target Top-5 | Target MRR | Compatible selection | Mismatch rejection | Open-world rejection | Overall decision | notes |
|---|---|---|---|---|---|---|---|---|---|
| 01 | WorldDiffSim style-only | 0.4286 | 1.0000 | 0.6119 | 0.3333 | 0.0000 | 0.0000 | 0.1000 | Style-only candidate retrieval. |
| 02 | VLM joint judging | 0.7143 | 0.7143 | 0.7526 | 1.0000 | 0.2500 | 1.0000 | 0.7000 | Direct joint compatibility ranking. |
| 03 | Decomposed VLM judging | 0.2857 | 0.7143 | 0.5170 | 0.0000 | 0.7500 | 0.6667 | 0.5000 | Separate style and semantic scoring. |
| 04 | WorldDiffSim + decomposed VLM fusion | 0.2857 | 0.7143 | 0.4418 | 0.0000 | 0.2500 | 0.3333 | 0.2000 | Score-level fusion with decomposed VLM score. |
| 05 | WorldDiffSim Top-5 + decomposed VLM reranking | 0.2857 | 1.0000 | 0.5833 | 0.0000 | 0.7500 | 1.0000 | 0.6000 | Top-5 reranking with decomposed score. |
| 06 | WorldDiffSim Top-5 + joint VLM reranking | 0.8571 | 1.0000 | 0.8857 | 1.0000 | 0.2500 | 1.0000 | 0.7000 | Main joint reranking setting. |
| 07 | WorldDiffSim + joint VLM fusion | 0.7143 | 1.0000 | 0.8143 | 1.0000 | 0.0000 | 0.0000 | 0.3000 | Score-level fusion with joint VLM score. |
| 08 | WorldDiffSim Top-5 + joint semantic reranking | 0.8571 | 1.0000 | 0.9048 | 1.0000 | 0.2500 | 1.0000 | 0.7000 | Supplementary semantic reranking variant. |
| 09 | WorldDiffSim Top-5 + VLM semantic reranking | 0.1429 | 1.0000 | 0.3786 | 0.0000 | 0.7500 | 1.0000 | 0.6000 | Supplementary semantic reranking variant. |
