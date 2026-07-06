from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from worlddiffsim.src.data.metadata import build_metadata_rows
from worlddiffsim.src.utils.io import write_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Build WorldDiffSim-Sup metadata.csv")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    args = parser.parse_args()

    rows = build_metadata_rows(args.data_root, train_ratio=args.train_ratio, val_ratio=args.val_ratio)
    write_csv(args.output, rows, ["image_path", "world_id", "character_id", "split"])
    print(f"Saved metadata rows={len(rows)} to {args.output}")


if __name__ == "__main__":
    main()
