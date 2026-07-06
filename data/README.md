# Data Layout

This folder contains all benchmark data and manifests.

## Required Layers

```text
data/
  worlds/
  queries/
  manifests/
```

### `worlds/`

Reference images for each anime/manga world. This is the image data for the
known worlds.

Used by:

- WorldDiffSim style-only ranking
- DiffSim pairwise ranking
- optional VLM joint judge reference images

Expected structure:

```text
data/worlds/
  Dragon Ball/
    1-1.jpg
    1-2.jpg
  Jujutsu Kaisen/
    1-1.jpg
```

The folder names are human-readable. The stable machine key is `world_id` in
`data/manifests/worlds.json`.

### `queries/`

Candidate/generated character images to evaluate. This is the image data for
queries/candidates.

Expected structure:

```text
data/queries/
  t1/
    image-01.jpg
    image-02.png
    image-03.png
  t2/
    image-01.jpg
    image-02.png
    image-03.png
```

Each query/candidate character should have its own folder. The folder name is
usually the stable `character_id`. A character can have one image or multiple
images. The benchmark reads the exact image list from
`data/manifests/queries.json` or another query manifest passed on the command
line.

### `manifests/`

Machine-readable experiment inputs.

Current files:

```text
data/manifests/worlds.json
data/manifests/queries.json
data/manifests/world_cards.json
```

Recommended final files:

```text
data/manifests/worlds.json
data/manifests/queries.json
data/manifests/world_cards.json
```

`worlds.json` is the WorldDiffSim/style manifest. It maps each world to
reference images:

```json
[
  {
    "world_id": "dragon_ball",
    "world_name": "Dragon Ball",
    "reference_images": ["data/worlds/Dragon Ball/1-1.jpg"]
  }
]
```

`queries.json` is the query/candidate manifest. It maps each candidate to one or
more images and optional labels:

```json
[
  {
    "character_id": "t1",
    "query_id": "t1",
    "gt_world_id": "dragon_ball",
    "gt_label": "compatible",
    "mismatch_type": "none",
    "image_paths": [
      "data/queries/t1/image-01.jpg",
      "data/queries/t1/image-02.png",
      "data/queries/t1/image-03.png"
    ]
  }
]
```

`world_cards.json` is the VLM/semantic world profile manifest. It stores
worldview rules and visual-style descriptions:

```json
[
  {
    "world_id": "dragon_ball",
    "world_name": "Dragon Ball",
    "setting_summary": "...",
    "visual_style": {
      "line_style": "...",
      "color_palette": "...",
      "character_proportion": "...",
      "common_visual_elements": []
    },
    "semantic_rules": {
      "allowed_attributes": [],
      "unlikely_attributes": [],
      "forbidden_attributes": [],
      "technology_level": "...",
      "power_system": "...",
      "common_scenes": []
    }
  }
]
```

The important alignment rule is:

```text
worlds.json[*].world_id == world_cards.json[*].world_id
```

This lets style scores and VLM semantic scores be fused safely.

## Optional Layers

### `demo/`

Small demo manifests moved from the old top-level `examples/` folder and then
renamed to `data/demo/` to avoid confusing demo data with real benchmark data.

These files are for format reference and quick mock tests. They are not a full
real benchmark:

```text
data/demo/manifests/demo_queries.json
data/demo/manifests/demo_worlds.json
data/demo/manifests/demo_metadata.csv
data/demo/manifests/demo_queries.csv
data/demo/world_cards/demo_world_cards.json
```

Use `data/demo/world_cards/` as `--world_cards_dir` in demo VLM ranking tests.

### `metadata.csv`

Supervised WorldDiffSim training/evaluation metadata.

Used by:

- `scripts/run_cache_features.py`
- `scripts/run_train_sup.py`
- `scripts/run_eval_sup.py`
- `scripts/run_rank_queries_sup.py`

Format:

```csv
image_path,world_id,character_id,split
data/worlds/Dragon Ball/1-1.jpg,dragon_ball,1,train
```

### `ground_truth.csv`

Optional file for fusion ranking evaluation.

Recommended format:

```csv
candidate_id,world_id
t1,dragon_ball
t2,unknown
```

## Practical Collection Checklist

1. Add reference images under `data/worlds/<World Name>/`.
2. Update `data/manifests/worlds.json` with matching `world_id`, `world_name`,
   and `reference_images`.
3. Add candidate images under `data/queries/<character_id>/`.
4. Create `data/manifests/queries.json` with `image_paths` and labels if known.
5. Create `data/manifests/world_cards.json` with one card per evaluated world.
6. Optionally create `data/ground_truth.csv` for fusion metrics.

## File Roles

| File or folder | Required | Used by | Role |
| --- | --- | --- | --- |
| `data/worlds/` | yes | WorldDiffSim, VLM joint optional refs | Reference images for each world. |
| `data/queries/` | yes | all ranking/eval scripts | Candidate/generated character images. |
| `data/manifests/worlds.json` | yes for style | WorldDiffSim pairwise/style | Lists worlds and reference image paths. |
| `data/manifests/world_cards.json` | yes for VLM | VLM semantic/joint | Worldview rules and visual profile. |
| `data/manifests/queries.json` | yes for labeled eval | style/VLM/eval | Candidate image paths plus labels. |
| custom unlabeled query manifest | optional | ranking only | Candidate image paths without ground truth. |
| `data/metadata.csv` | optional | supervised WorldDiffSim | Training/eval metadata for supervised pipeline. |
| `data/ground_truth.csv` | optional | fusion metrics | Candidate-to-world labels for Top-1/Top-3/MRR. |
| `data/demo/` | optional | debug only | Small format examples and mock tests. |
