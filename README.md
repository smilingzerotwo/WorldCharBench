# WorldCharBench

WorldCharBench is a benchmark project for evaluating whether an AIGC-generated
anime character is compatible with a candidate anime or manga world.

The task is not simply image-quality evaluation, and it is not only visual style
matching. World-level character compatibility is treated as a combination of:

- visual style compatibility
- semantic and world-rule compatibility
- unknown-world rejection

This repository extends the DiffSim visual similarity framework with
WorldDiffSim style retrieval and VLM-based world compatibility judging.

## Motivation

A generated character can have a plausible anime appearance while still not
belonging to a target world. For example, the character may have a similar
drawing style but incompatible clothing, weapons, scene context, power system,
or fictional rules.

WorldCharBench evaluates this harder world-level question:

```text
Given one or more candidate character images, which candidate world is the
character most compatible with, or should it be rejected as unknown?
```

## Main Components

```text
worlddiffsim/       WorldDiffSim feature extraction, pooling, scoring, and IO
diffsim/            DiffSim-based visual similarity implementation
scripts/            Ranking, VLM judging, fusion, and evaluation scripts
vlm_prompts/        Versioned VLM prompt protocols
data/manifests/     Query, world-reference, and world-card manifests
docs/               Experiment summaries and analysis notes
paper_worldcharbench/
                    Paper notes, bibliography, and planning materials
```

Large local assets are intentionally not tracked by Git:

```text
data/queries/
data/worlds/
outputs/
model weights
virtual environments
runtime caches
```

Only dataset manifests and documentation are tracked, so the repository stays
small and reproducible.

The image data is hosted separately:

```text
https://github.com/smilingzerotwo/worldcharbench-data
```

After cloning this code repository, place or clone the data repository so that
the project contains the following paths:

```text
data/queries/
data/worlds/
data/manifests/
```

## Benchmark Data Format

WorldCharBench uses three main manifest files:

```text
data/manifests/queries.json
data/manifests/worlds.json
data/manifests/world_cards.json
```

`queries.json` describes candidate character images and ground-truth labels.

`worlds.json` lists reference images for each candidate world. These references
are used by WorldDiffSim style retrieval.

`world_cards.json` stores structured world descriptions for VLM judging. Each
world card includes visual style, character attributes, scene/setting, and
world-rule constraints.

## Experiment Lines

The current benchmark supports the following experiment lines.

### 1. WorldDiffSim Style-Only

WorldDiffSim compares query images against reference images from each candidate
world using DiffSim-style diffusion features.

```text
world_style_score = mean(topk(pairwise_diffsim_scores))
```

This baseline tests whether visual style alone can identify the target world.

### 2. VLM Joint Judge

A VLM receives the query image, a world card, and optional reference images. It
directly predicts:

```text
vlm_style_score
semantic_score
compatible_score
final_label
```

Prompt protocol:

```text
vlm_prompts/joint_style_semantic_judge_v3.md
```

### 3. VLM Decomposed Style + Semantic Judge

The VLM is asked to judge visual style and semantic compatibility separately.
The two scores are then combined:

```text
vlm_decomposed_score = alpha * vlm_style_score + beta * vlm_semantic_score
```

Prompt protocols:

```text
vlm_prompts/decomposed_style_judge_v3.md
vlm_prompts/decomposed_semantic_judge_v3.md
```

### 4. WorldDiffSim Style + VLM Semantic Fusion

WorldDiffSim handles visual style retrieval, while the VLM handles semantic and
world-rule compatibility.

```text
final_score = alpha * normalized_worlddiffsim_style_score
            + beta  * vlm_semantic_score
```

This is the main interpretable fusion setting.

### 5. WorldDiffSim-Guided VLM Semantic Reranking

WorldDiffSim first retrieves the top candidate worlds. VLM semantic scores are
then used to rerank only those candidates.

```text
candidates = TopK(WorldDiffSim_style_score, k)
pred_world = argmax(VLM_semantic_score among candidates)
```

This setting uses WorldDiffSim for style recall and VLM semantics for final
selection.

## Quick Start

Install dependencies in a Python environment:

```powershell
pip install -r requirements.txt
pip install -r requirements-vlm.txt
```

For detailed Windows setup, local Qwen3-VL service instructions, and benchmark
commands, see:

```text
README_worldcompat.md
README_worlddiffsim.md
ENV_SETUP.md
```

## Example Commands

Run cache-only WorldDiffSim ranking from an existing pairwise cache:

```powershell
.\.venv\Scripts\python.exe -B scripts\rank_worlddiffsim_from_cache.py `
  --worlds_json data\manifests\worlds.json `
  --queries_json data\manifests\queries.json `
  --cache_csv outputs\worldcompat_experiments\t1-t10\cache_worlddiffsim_pairwise.csv `
  --output_csv outputs\worldcompat_experiments\t1-t10\01_worlddiffsim_style_ranking.csv `
  --output_detail_csv outputs\worldcompat_experiments\t1-t10\01_worlddiffsim_style_detail.csv `
  --topk 3 `
  --query_agg all_pairs_topk
```

Run the VLM and fusion stages after the style ranking exists:

```powershell
.\.venv_official\Scripts\python.exe scripts\run_worldcompat_experiments.py `
  --queries_json data\manifests\queries.json `
  --worlds_json data\manifests\worlds.json `
  --world_cards_json data\manifests\world_cards.json `
  --output_dir outputs\worldcompat_experiments `
  --experiment_name t1-t10 `
  --vlm_provider openai_compatible `
  --prompt_protocol strict_structured_prompt_v3 `
  --alpha 0.4 `
  --beta 0.6 `
  --skip_style `
  --num_reference_images 1 `
  --joint_max_tokens 80 `
  --request_timeout 300 `
  --unknown_threshold 0.45
```

Run a mock smoke test without external VLM calls:

```powershell
.\.venv_official\Scripts\python.exe scripts\run_worldcompat_experiments.py `
  --queries_json data\manifests\queries.json `
  --worlds_json data\manifests\worlds.json `
  --world_cards_json data\manifests\world_cards.json `
  --output_dir outputs\worldcompat_experiments `
  --experiment_name mock_debug `
  --vlm_provider mock `
  --limit_queries 1 `
  --limit_refs_per_world 1 `
  --num_reference_images 0
```

## Current Experiment Summary

The current local experiment set is documented in:

```text
docs/WORLDCOMPAT_EXPERIMENT_SUMMARY_T1_T10.md
docs/WORLDCOMPAT_EXPERIMENT_SUMMARY_T1_T10_ZH.md
```

The completed experiment contains known-world ranking cases, mismatch cases,
and unknown-world rejection cases.

## Relationship to DiffSim

This project builds on DiffSim for diffusion-feature visual similarity. DiffSim
is used as the basis for WorldDiffSim style scoring, but this repository adds a
world-compatibility benchmark, world cards, VLM judging, fusion methods,
unknown-world rejection, and experiment/evaluation scripts.

If you use the DiffSim component, cite the original DiffSim work:

```bibtex
@article{song2024diffsim,
  title={Diffsim: Taming diffusion models for evaluating visual similarity},
  author={Song, Yiren and Liu, Xiaokang and Shou, Mike Zheng},
  journal={arXiv preprint arXiv:2412.14580},
  year={2024}
}
```

## License and Attribution

This repository contains code adapted from or built around the DiffSim project.
Please follow the license requirements of the original DiffSim code and any
third-party model or dataset used in your experiments.
