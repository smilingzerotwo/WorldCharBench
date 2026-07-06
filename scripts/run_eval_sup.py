from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from worlddiffsim.src.evaluation.eval_worlddiffsim_sup import eval_worlddiffsim_sup


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate WorldDiffSim-Sup top-k retrieval")
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--feature_cache", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--world_label_map", required=True)
    parser.add_argument("--reference_split", default="train")
    parser.add_argument("--query_split", default="test")
    parser.add_argument("--scoring", default="topk", choices=["topk", "max", "mean_prototype"])
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    eval_worlddiffsim_sup(**vars(args))


if __name__ == "__main__":
    main()
