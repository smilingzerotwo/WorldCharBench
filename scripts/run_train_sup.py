from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from worlddiffsim.src.training.train_worlddiffsim_sup import train_worlddiffsim_sup


def main() -> None:
    parser = argparse.ArgumentParser(description="Train WorldDiffSim-Sup")
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--feature_cache", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--in_dim", type=int, default=320)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda_supcon", type=float, default=0.1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=2334)
    args = parser.parse_args()

    train_worlddiffsim_sup(**vars(args))


if __name__ == "__main__":
    main()
