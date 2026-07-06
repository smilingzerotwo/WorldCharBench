from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from worlddiffsim.src.evaluation.rank_queries_sup import rank_queries_sup


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank unlabeled queries against WorldDiffSim-Sup reference regions")
    parser.add_argument("--queries", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--feature_cache", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--world_label_map", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--reference_split", default="train")
    parser.add_argument("--scoring", default="topk", choices=["topk", "max", "mean_prototype"])
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--target_block", default="up_blocks")
    parser.add_argument("--target_layer", type=int, default=0)
    parser.add_argument("--target_step", type=int, default=600)
    parser.add_argument("--seed", type=int, default=2334)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--extractor_device", default="cuda")
    parser.add_argument("--feature_type", default="query", choices=["query", "key", "value"])
    args = parser.parse_args()

    rank_queries_sup(**vars(args))


if __name__ == "__main__":
    main()
