# TODO Questions

## Must Finish Before Chapter Drafting

1. Confirm author name, degree title, supervisor name, and university metadata in `dissertation.tex`.
2. Confirm final method set for main results: 01-04 only, or include 05-08 reranking/fusion variants.
3. Confirm WorldDiffSim implementation details: diffusion backbone, selected layers/features, preprocessing, resolution, top-k, query aggregation.
4. Confirm whether WorldDiffSim pairwise cache is complete or should be described as a partial pilot cache.
5. Confirm VLM model name/version, prompt files, decoding settings, and whether Qwen3-VL-8B-Instruct is the final reported model.
6. Confirm unknown rejection threshold and how it was selected.
7. Clarify whether incompatible target-world queries are evaluated by target-world ranking, binary compatibility, or both.
8. Identify which images are anime screenshots and which are AI-generated if the thesis needs this distinction.
9. Inspect the t2 failure case: query images, `darling_in_the_franxx` world card, reference images, and 03 per-world style/semantic/decomposed scores.
10. Keep 03 described as the normal VLM decomposed judge result in paper-facing materials.

## Can Finish During Writing

1. Write a one-sentence diagnostic rationale for each query case.
2. Build benchmark overview and query taxonomy tables.
3. Build the method comparison table from eval JSON files.
4. Draw the benchmark construction pipeline.
5. Draw the WorldDiffSim pipeline.
6. Select qualitative case-study examples.
7. Add citation keys after BibTeX entries are available.
8. Decide whether 08 is described as the main recommended pipeline or as the strongest pilot variant.
9. Decide whether threshold sensitivity and bootstrap CI tables go in Chapter 6 or appendix.

## Can Move to Appendix or Future Work

1. Full world cards.
2. Full prompt templates.
3. Per-query ranking tables.
4. Prompt sensitivity analysis.
5. Threshold sweep.
6. Reference-count ablation.
7. Human agreement or Cohen's kappa.
8. Additional baselines: CLIP, DINO/DINOv2, VGG Gram, ALADIN, ArtFID.
9. Larger benchmark expansion.
10. Copyright/IP risk and anonymization protocol.
