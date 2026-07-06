# World Compatibility Benchmark

This project evaluates whether a generated anime character belongs to a target
anime/manga world. The goal is not image quality alone, and not only style
similarity. The benchmark separates world-level compatibility into:

1. `style compatibility`: whether the image visually matches the target world
2. `semantic compatibility`: whether visible attributes, scene, power system,
   role identity, and world rules are compatible with the target world

WorldDiffSim is used for robust visual style comparison. VLM judging is used for
semantic and rule-level compatibility.

## Current Experiment Design

The benchmark is organized around four experiment lines.

### 1. WorldDiffSim Style-Only

Pure visual baseline.

Input:

```text
query image(s) + target world reference images
```

Formula:

```text
world_style_score = mean(topk(DiffSim(query_image, reference_image)))
```

Purpose:

```text
Tests whether visual style alone can identify the target world.
```

### 2. VLM Joint Judge

Strong VLM baseline.

Input:

```text
query image(s) + world card + optional reference images
```

Output:

```text
vlm_style_score
semantic_score
compatible_score
final_label
```

Formula:

```text
compatible_score is directly produced by the VLM.
```

Purpose:

```text
Tests whether a VLM can jointly reason about visual style and semantic world rules.
```

Prompt protocol:

```text
vlm_prompts/joint_style_semantic_judge_v3.md
```

Implementation:

```text
scripts/vlm_joint_world_judge.py
```

### 3. VLM Decomposed Style + Semantic Judge

VLM ablation baseline.

Input:

```text
Prompt A: query image(s) + visual_style + reference images
Prompt B: query image(s) + semantic_rules
```

Formula:

```text
vlm_decomposed_score = alpha * vlm_style_score + beta * vlm_semantic_score
```

Purpose:

```text
Tests whether splitting VLM style analysis and VLM semantic analysis is more
stable than asking the VLM for one joint compatibility judgment.
```

Status:

```text
Implemented as scripts/vlm_decomposed_world_judge.py.
```

### 4. WorldDiffSim Style + VLM Decomposed Semantic Fusion

Main intended method.

Input:

```text
WorldDiffSim style score + VLM semantic score
```

Formula:

```text
final_score = alpha * normalized_worlddiffsim_style_score + beta * vlm_semantic_score
```

Purpose:

```text
Lets WorldDiffSim handle style, while the VLM handles semantic/world-rule
compatibility. This is expected to be more stable than asking the VLM to judge
style and semantics together.
```

Status:

```text
Implemented. Current fusion uses WorldDiffSim style score plus the decomposed
VLM semantic_score.
```

## Currently Implemented One-Command Runner

The current runner executes the implemented four-output pipeline:

1. WorldDiffSim style-only
2. VLM joint judge
3. VLM decomposed style + semantic judge
4. WorldDiffSim style + VLM decomposed semantic fusion

Implementation:

```text
scripts/run_worldcompat_experiments.py
```

Current fusion formula:

```text
final_score = alpha * normalized_worlddiffsim_style_score + beta * vlm_decomposed_semantic_score
```

VLM joint judge is kept as a strong baseline. Decomposed VLM is used for the
fusion semantic branch.

## Data Layout

Main manifests:

```text
data/manifests/queries.json       query/test character definitions
data/manifests/worlds.json        world reference image lists for WorldDiffSim
data/manifests/world_cards.json   visual + semantic world rules for VLM judging
```

Query images:

```text
data/queries/<character_id>/image-01.*
data/queries/<character_id>/image-02.*
data/queries/<character_id>/image-03.*
```

World reference images:

```text
data/worlds/<world_name>/
```

## Current Query Set

`data/manifests/queries.json` currently contains:

| ID | Target world | Label | Mismatch type |
|---|---|---|---|
| t1 | hunter_x_hunter | compatible | none |
| t2 | darling_in_the_franxx | compatible | none |
| t3 | darling_in_the_franxx | compatible | none |
| t4 | dragon_ball | incompatible | style_mismatch |
| t5 | jujutsu_kaisen | incompatible | attribute_mismatch |
| t6 | steins_gate | incompatible | scene_mismatch |
| t7 | kurokos_basketball | incompatible | rule_mismatch |
| t8 | unknown | unknown | open_world |
| t9 | unknown | unknown | open_world |
| t10 | unknown | unknown | open_world |

`t8`, `t9`, and `t10` are unknown-world samples. They are intentionally not
obvious matches for any candidate world and are used to test unknown rejection.

## World Card Format

World cards live in:

```text
data/manifests/world_cards.json
```

Each world card should contain:

```json
{
  "world_id": "a_certain_scientific_railgun",
  "world_name": "A Certain Scientific Railgun",
  "setting_summary": "A modern academy city world with science-based supernatural abilities.",
  "visual_style": {
    "line_style": "clean modern anime line art",
    "color_palette": "bright and clean colors",
    "character_proportion": "modern anime teenage character proportions",
    "common_visual_elements": ["school uniforms"]
  },
  "semantic_rules": {
    "allowed_attributes": ["school uniform"],
    "unlikely_attributes": ["medieval armor"],
    "forbidden_attributes": ["high fantasy dragon mount"],
    "technology_level": "modern science",
    "power_system": "science-based supernatural abilities",
    "common_scenes": ["school", "academy city"]
  }
}
```

World card loader:

```text
worlddiffsim/world_cards.py
```

## VLM Prompt Protocols

Prompt protocol files live in:

```text
vlm_prompts/
```

Current joint judge prompt:

```text
vlm_prompts/joint_style_semantic_judge_v3.md
```

Supported prompt protocol names:

```text
simple_prompt_baseline
structured_prompt_v1
strict_structured_prompt_v2
strict_structured_prompt_v3
```

You can override the prompt file with:

```powershell
--prompt_file vlm_prompts\custom_prompt_protocol.md
```

## Local Qwen3-VL API

The scripts call an OpenAI-compatible endpoint. For local Qwen3-VL:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_local_qwen3vl_server.ps1
```

Check the endpoint:

```powershell
Invoke-WebRequest -Uri http://127.0.0.1:8000/v1/models -UseBasicParsing
```

Stop the service:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\stop_local_qwen3vl_server.ps1
```

Default local settings:

```text
VLM_BASE_URL = http://127.0.0.1:8000/v1
VLM_MODEL    = Qwen/Qwen3-VL-8B-Instruct
API key      = EMPTY for local service
```

## Python Environment

Use the official Python virtual environment for benchmark commands:

```text
.venv_official
```

Do not use the older `.venv` for WorldDiffSim experiments. That environment was
created from uv standalone CPython and can crash inside PyTorch/diffusers native
code on Windows.

All commands below intentionally use:

```powershell
.\.venv_official\Scripts\python.exe
```

## Recommended Run Order

Run WorldDiffSim and VLM in two separate stages. This avoids loading the Stable
Diffusion/WorldDiffSim stack and Qwen3-VL at the same time.

Use a fresh experiment name when the dataset changes, so old caches do not mix
with new results. The latest completed experiment is:

```text
t1-t10
```

Important Windows note:

```text
On this host, CUDA WorldDiffSim can trigger Windows kernel/driver crashes
including IRQL_NOT_LESS_OR_EQUAL / 0x0000000a. Do not force full CUDA
WorldDiffSim on Windows if it starts crashing. Use cache-only ranking for the
already computed cache, or run the full WorldDiffSim stage on Linux/WSL/cloud
GPU.
```

Root-cause fix applied:

```text
The original DiffSim loop registered a forward_pre_hook for every image pair
and did not remove it. Long runs could accumulate hundreds of hooks on the same
attention module. This has been fixed in diffsim/diffsim.py:

1. each pair registers one hook
2. the hook is removed in finally
3. target_module.stores is cleared
4. CUDA cache is released after each pair
```

This was a program-level stability bug. The hardware does not need to be assumed
faulty.

After a second bugcheck, `0x000000f7`, local Windows WorldDiffSim is still
blocked by default in:

```text
scripts/rank_worlddiffsim_pairwise.py
scripts/run_worlddiffsim_pairwise_resume.py
```

This prevents accidental reruns from triggering another blue screen. Cache-only
ranking remains safe because it does not import PyTorch.

Override exists only for controlled debugging:

```powershell
$env:WORLDDIFFSIM_ALLOW_WINDOWS_TORCH="1"
```

Do not use that override on this host unless you accept another possible system
crash.

### Stage 1: Run WorldDiffSim Style-Only

Stop the local VLM service first:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\stop_local_qwen3vl_server.ps1
```

If a previous native crash left Python processes behind, clean them before
running WorldDiffSim:

```powershell
Get-Process python -ErrorAction SilentlyContinue | Stop-Process -Force
```

This avoids intermittent Windows DLL initialization errors such as:

```text
WinError 1114 loading torch\lib\shm.dll
python.exe application error / access violation
```

Preferred safe option on this Windows host: build the style ranking from the
existing full-reference cache. This does not call PyTorch/CUDA and avoids blue
screen risk.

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

If you move the project to a stable Linux/WSL/cloud GPU environment, run the
style-only ranking through the resume wrapper. This wrapper computes a small
number of pairwise scores per subprocess, writes them into
`cache_worlddiffsim_pairwise.csv`, and restarts automatically if the native
DiffSim/PyTorch process exits.

```powershell
$env:TORCHDYNAMO_DISABLE="1"
$env:TORCH_COMPILE_DISABLE="1"
$env:PYTHONDONTWRITEBYTECODE="1"

.\.venv_official\Scripts\python.exe scripts\run_worlddiffsim_pairwise_resume.py `
  --worlds_json data\manifests\worlds.json `
  --queries_json data\manifests\queries.json `
  --output_csv outputs\worldcompat_experiments\t1-t10\01_worlddiffsim_style_ranking.csv `
  --output_detail_csv outputs\worldcompat_experiments\t1-t10\01_worlddiffsim_style_detail.csv `
  --topk 3 `
  --query_agg all_pairs_topk `
  --image_size 512 `
  --target_block up_blocks `
  --target_layer 0 `
  --target_step 600 `
  --feature_type query `
  --similarity cosine `
  --seed 2334 `
  --device auto `
  --cache_csv outputs\worldcompat_experiments\t1-t10\cache_worlddiffsim_pairwise.csv `
  --chunk_pairs 4 `
  --max_failed_starts 200 `
  --max_rounds 5000
```

If the style stage is interrupted, rerun the same command. The cache file lets
it continue from already computed pairwise scores.

Do not add `--limit_refs_per_world` for the final benchmark, because that
creates a small-reference experiment rather than the full WorldDiffSim setting.

### Stage 2: Run VLM Joint Judge + Fusion

Start the local VLM service:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_local_qwen3vl_server.ps1
```

Check the endpoint:

```powershell
Invoke-WebRequest -Uri http://127.0.0.1:8000/v1/models -UseBasicParsing
```

Then run the experiment runner with `--skip_style`, so it reuses the style file
from Stage 1 and runs VLM joint, VLM decomposed, fusion, and evaluation:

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

## Main Outputs

For `--experiment_name t1-t10`:

```text
outputs/worldcompat_experiments/t1-t10/01_worlddiffsim_style_ranking.csv
outputs/worldcompat_experiments/t1-t10/01_worlddiffsim_style_detail.csv
outputs/worldcompat_experiments/t1-t10/02_vlm_joint_scores.csv
outputs/worldcompat_experiments/t1-t10/02_vlm_joint_ranking.csv
outputs/worldcompat_experiments/t1-t10/03_vlm_decomposed_scores.csv
outputs/worldcompat_experiments/t1-t10/03_vlm_decomposed_ranking.csv
outputs/worldcompat_experiments/t1-t10/04_fusion_ranking.csv
outputs/worldcompat_experiments/t1-t10/05_vlm_semantic_style_scores.csv
outputs/worldcompat_experiments/t1-t10/05_vlm_semantic_style_ranking.csv
outputs/worldcompat_experiments/t1-t10/06_worlddiffsim_semantic_fusion_ranking.csv
outputs/worldcompat_experiments/t1-t10/experiment_manifest.json
```

Meaning:

```text
01_worlddiffsim_style_ranking.csv  WorldDiffSim style-only ranking
02_vlm_joint_scores.csv            VLM joint style + semantic scores
03_vlm_decomposed_scores.csv       VLM separate style prompt + semantic prompt scores
04_fusion_ranking.csv              Original WorldDiffSim + VLM fusion run
05_vlm_semantic_style_scores.csv   VLM style prompt + VLM semantic prompt scores
06_worlddiffsim_semantic_fusion_ranking.csv
                                    WorldDiffSim style + VLM semantic-score fusion
```

Latest completed metrics for `outputs/worldcompat_experiments/t1-t10`:

```text
WorldDiffSim style-only:
  num_queries=10, eval_queries=7, top1=0.5714, top3=0.7143, mrr=0.7071,
  unknown_rejection_accuracy=0.0000

VLM joint judge:
  num_queries=10, top1=0.5714, top3=0.7143, mrr=0.6905,
  unknown_rejection_accuracy=0.6667

VLM decomposed judge, split prompt rerun in experiment 05:
  num_queries=10, top1=0.1429, top3=0.5714, mrr=0.5133,
  unknown_rejection_accuracy=0.6667

WorldDiffSim style + VLM semantic-score fusion, experiment 06:
  num_queries=10, top1=0.1429, top3=0.1429, mrr=0.3111,
  unknown_rejection_accuracy=0.6667
```

Interpretation note:

```text
The WorldDiffSim cache is complete for t1-t10:
  expected pairwise rows = 8790
  cache rows counted = 8792
  t1,t2,t4,t5,t6,t7,t8,t9,t10 = 879/879
  t3 = 881/879 because the cache contains two duplicate/extra rows

All four experiment outputs are complete for t1-t10.
```

## Unknown Rejection

Unknown rejection is controlled by:

```powershell
--unknown_threshold 0.45
```

If every candidate world has `final_score < unknown_threshold`, then:

```text
pred_world_id = unknown
is_unknown = 1
```

Unknown reason is derived from the best style and semantic scores:

```text
style_unknown
semantic_unknown
style_and_semantic_unknown
```

For t8-t10, a successful rejection should produce `pred_world_id = unknown`.

## Error Analysis

Use `mismatch_type` from `queries.json`:

```text
none
style_mismatch
attribute_mismatch
scene_mismatch
rule_mismatch
open_world
```

Expected behavior:

```text
WorldDiffSim style-only:
  should be useful for style_match/style_mismatch, but can fail on semantic conflicts.

VLM joint judge:
  should catch some semantic conflicts, but may mix style and semantic reasoning.

VLM decomposed judge:
  should make style errors and semantic errors easier to separate.

WorldDiffSim + VLM decomposed semantic:
  should be the most interpretable final method once implemented.
```

## Avoiding VLM Knowledge Leakage

Use anonymous target profiles where possible:

```text
Do not ask the VLM to name a franchise.
Do not ask the VLM to identify a character.
Use world cards and reference images instead of outside lore.
Use visible evidence only.
```

## Minimal Local Smoke Test

Without real VLM calls:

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
