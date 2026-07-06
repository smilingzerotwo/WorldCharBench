from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from worlddiffsim.src.features.cache_features import cache_features


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and cache DiffSim features")
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--feature_cache", required=True)
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--target_block", default="up_blocks")
    parser.add_argument("--target_layer", type=int, default=0)
    parser.add_argument("--target_step", type=int, default=600)
    parser.add_argument("--seed", type=int, default=2334)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--feature_type", default="query", choices=["query", "key", "value"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cache_features(
        metadata=args.metadata,
        feature_cache=args.feature_cache,
        image_size=args.image_size,
        target_block=args.target_block,
        target_layer=args.target_layer,
        target_step=args.target_step,
        seed=args.seed,
        device=args.device,
        feature_type=args.feature_type,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
