# Figure and Table Plan

## Tables

1. Benchmark overview table
   - Location: Chapter 3 or Chapter 5
   - Fields: number of worlds, number of references, references per world, number of queries, label distribution, mismatch distribution.

2. Query taxonomy table
   - Location: Chapter 3
   - Fields: query type, definition, diagnostic target, example query ID, expected failure mode.

3. Failure case taxonomy table
   - Location: Chapter 3 or Chapter 6
   - Fields: failure type, compatibility dimension tested, why style-only methods may fail, what semantic methods should inspect.

4. Method comparison table
   - Location: Chapter 6
   - Fields: method, top1, top3, top5, MRR, unknown rejection, false acceptance, AUROC if reported, notes.
   - Current methods: WorldDiffSim style-only, VLM joint, VLM decomposed, fusion, reranking variants.

5. Limitations and threats to validity table
   - Location: Chapter 7
   - Fields: limitation, affected component, expected impact, mitigation/future work.

6. Unknown-threshold sensitivity table
   - Location: Chapter 6 or appendix
   - File: `tables/threshold_sensitivity_08.tex`
   - Purpose: show that the chosen unknown threshold is not only a single isolated working point.

7. Bootstrap confidence interval table
   - Location: Chapter 6 or appendix
   - File: `tables/bootstrap_ci_08.tex`
   - Purpose: show query-level uncertainty in the 10-query pilot benchmark.

## Figures

1. Benchmark construction pipeline figure
   - Location: Chapter 3
   - Flow: select worlds -> collect references -> build world cards -> design diagnostic queries -> assign labels -> evaluate ranking and rejection.

2. WorldDiffSim pipeline figure
   - Location: Chapter 4
   - Flow: query images + world references -> diffusion U-Net attention/features -> pairwise similarity -> top-k aggregation -> world style score.

3. Method overview figure
   - Location: Chapter 4
   - Compare: style-only branch, VLM joint branch, decomposed VLM branch, fusion/reranking branch.

4. Qualitative case study figure
   - Location: Chapter 6
   - Panels: query image, target world references, top prediction, diagnostic note.
   - TODO: choose representative examples for style_mismatch, attribute_mismatch, scene_mismatch, rule_mismatch, and open_world.
   - Must include t2 as a key failure case for 08: correct world appears in WorldDiffSim Top-5, but 03 decomposed score is below unknown threshold.

5. Optional result summary plot
   - Location: Chapter 6
   - Bar chart for top1 and unknown rejection by method.
