# WorldDiffSim-Sup

WorldDiffSim-Sup is the supervised world-retrieval version of the original WorldDiffSim prototype pipeline.

For the newer world-level anime character compatibility benchmark that adds
semantic world-card scoring, VLM semantic-only, VLM joint judging, score fusion,
unknown-world handling, and error analysis, see `README_worldcompat.md`.

The old default pipeline was:

```text
raw DiffSim feature -> world mean prototype -> cosine similarity -> world ranking
```

The new default pipeline is:

```text
raw DiffSim feature -> trainable projection head -> normalized embedding
-> classifier head -> supervised training
-> keep each world's reference embeddings as a region
-> top-k world retrieval ranking
```

The model uses `world_id` as the supervised label. `character_id` is kept so evaluation can avoid matching a query against references from the same role.

The default retrieval method does not average all reference images into one world vector. Each world is represented by a set of reference embeddings, and a query is scored by its nearest top-k references inside each world:

```text
S(x, W) = mean(top_k cosine(z_x, z_ref_i)), ref_i in W
```

`mean_prototype` is kept only as a baseline.

## Project Layout

```text
worlddiffsim/
  feature_extractor.py
  pooling.py
  scoring.py
  src/
    features/
      diffsim_extractor.py
      cache_features.py
    data/
      metadata.py
      dataset.py
    models/
      worlddiffsim_sup.py
    losses/
      supcon.py
    training/
      train_worlddiffsim_sup.py
    evaluation/
      eval_worlddiffsim_sup.py
    utils/
      seed.py
      device.py
      io.py
      metrics.py

scripts/
  build_metadata.py
  run_cache_features.py
  run_train_sup.py
  run_eval_sup.py
  run_rank_queries_sup.py
```

Old prototype scripts and modules are no longer part of the default pipeline.

## Metadata

The whole pipeline uses one `metadata.csv` file:

```csv
image_path,world_id,character_id,split
data/worlds/dragon_ball/goku_01.jpg,dragon_ball,goku,train
data/worlds/dragon_ball/vegeta_01.jpg,dragon_ball,vegeta,train
data/worlds/dragon_ball/gohan_01.jpg,dragon_ball,gohan,test
data/worlds/jujutsu_kaisen/gojo_01.jpg,jujutsu_kaisen,gojo,train
data/worlds/jujutsu_kaisen/yuji_01.jpg,jujutsu_kaisen,yuji,test
```

Fields:

- `image_path`: path to one image.
- `world_id`: supervised class label.
- `character_id`: role identity used for cross-role retrieval filtering.
- `split`: `train`, `val`, or `test`.

Evaluation excludes reference images whose `character_id` is the same as the query `character_id`.

## Step 1: Build Metadata

From a folder layout like:

```text
data/worlds/
  Dragon Ball/
  Jujutsu Kaisen/
```

run:

```bash
python scripts/build_metadata.py \
  --data_root data/worlds \
  --output data/metadata.csv
```

The builder infers:

- `world_id` from the world folder name.
- `character_id` from the image filename prefix before `_` or `-`.
- `split` by character-level splitting.

For serious experiments, manually inspect `data/metadata.csv` and fix `character_id` and `split`.

## Step 2: Cache DiffSim Features

```bash
python scripts/run_cache_features.py \
  --metadata data/metadata.csv \
  --feature_cache cache/features \
  --image_size 512 \
  --target_block up_blocks \
  --target_layer 0 \
  --target_step 600 \
  --seed 2334 \
  --device cuda
```

Each cache file is saved as:

```text
cache/features/<safe_image_id>.pt
```

Each file contains:

```python
{
  "image_path": "...",
  "feature": torch.Tensor,  # shape [320] by default
  "world_id": "...",
  "character_id": "...",
  "split": "train"
}
```

If a cache file already exists, it is skipped. Use `--overwrite` to extract again.

## Step 3: Train

```bash
python scripts/run_train_sup.py \
  --metadata data/metadata.csv \
  --feature_cache cache/features \
  --output_dir outputs/worlddiffsim_sup \
  --in_dim 320 \
  --embed_dim 128 \
  --batch_size 64 \
  --epochs 50 \
  --lr 1e-3 \
  --lambda_supcon 0.1 \
  --device auto
```

The model is:

```text
Linear(in_dim, hidden_dim)
ReLU
Dropout(0.2)
Linear(hidden_dim, embed_dim)
L2 normalize
Linear(embed_dim, num_worlds)
```

Training loss:

```text
loss = CrossEntropyLoss + lambda_supcon * SupervisedContrastiveLoss
```

If `lambda_supcon=0`, training uses only cross entropy.

Outputs:

```text
outputs/worlddiffsim_sup/best_model.pt
outputs/worlddiffsim_sup/last_model.pt
outputs/worlddiffsim_sup/world_label_map.json
outputs/worlddiffsim_sup/train_log.json
outputs/worlddiffsim_sup/train_log.csv
```

## Step 4: Evaluate

```bash
python scripts/run_eval_sup.py \
  --metadata data/metadata.csv \
  --feature_cache cache/features \
  --checkpoint outputs/worlddiffsim_sup/best_model.pt \
  --world_label_map outputs/worlddiffsim_sup/world_label_map.json \
  --reference_split train \
  --query_split test \
  --scoring topk \
  --top_k 5 \
  --output_dir outputs/worlddiffsim_sup_eval
```

Scoring options:

- `topk`: default. Keep each world as a reference embedding set and use `S(x, W) = mean(top_k cosine(z_x, z_ref_i))`.
- `max`: `S(x, W) = max cosine(z_x, z_ref_i)`
- `mean_prototype`: baseline only. Collapse a world to one centroid: `S(x, W) = cosine(z_x, mean(z_ref_i for ref_i in W))`

Outputs:

```text
outputs/worlddiffsim_sup_eval/summary.json
outputs/worlddiffsim_sup_eval/detailed_results.csv
```

Metrics:

- Top-1 accuracy
- Top-3 accuracy
- MRR
- per-world accuracy
- confusion matrix

Detailed results include:

- `query_image_path`
- `true_world`
- `predicted_world`
- `rank_of_true_world`
- `scores_by_world`
- `top_matched_reference_images`

## Rank Unlabeled Queries

For query images without ground-truth labels, use:

```bash
python scripts/run_rank_queries_sup.py \
  --queries data/manifests/queries_unlabeled.json \
  --metadata data/metadata.csv \
  --feature_cache cache/features \
  --checkpoint outputs/worlddiffsim_sup/best_model.pt \
  --world_label_map outputs/worlddiffsim_sup/world_label_map.json \
  --reference_split train \
  --scoring topk \
  --top_k 5 \
  --output_dir outputs/worlddiffsim_sup_queries \
  --image_size 512 \
  --target_block up_blocks \
  --target_layer 0 \
  --target_step 600 \
  --seed 2334 \
  --device auto \
  --extractor_device cuda
```

`queries_unlabeled.json` format:

```json
[
  {
    "character_id": "t1",
    "image_paths": [
      "data/queries/t1/image-01.jpg",
      "data/queries/t1/image-02.png",
      "data/queries/t1/image-03.png"
    ]
  }
]
```

Outputs:

```text
outputs/worlddiffsim_sup_queries/summary.json
outputs/worlddiffsim_sup_queries/query_rankings.json
outputs/worlddiffsim_sup_queries/query_rankings.csv
```

Each query result contains the predicted world ranking, scores for all worlds, and the closest reference images from the predicted world.

## Notes

`worlddiffsim.feature_extractor.DiffSimFeatureExtractor` is retained and wrapped by:

```python
extract_diffsim_feature(...)
```

The wrapper returns a pooled one-dimensional tensor. The current default uses `mean_std` pooling and normally produces a 320-dimensional feature.

The underlying DiffSim model loading, attention extraction, and image preprocessing are not replaced.
