import os
import json
import random

import torch

from argprocess import arg_parse
from diffsim.diffsim import DiffSim


def _list_image_dirs(image_root):
    image_dirs = []
    for name in sorted(os.listdir(image_root)):
        full = os.path.join(image_root, name)
        if not os.path.isdir(full):
            continue
        images = [
            os.path.join(full, f)
            for f in os.listdir(full)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
        if len(images) >= 2:
            image_dirs.append((full, images))
    return image_dirs


def run_sref_ranking_once(args):
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    image_dirs = _list_image_dirs(args.image_path)
    if len(image_dirs) < 2:
        raise ValueError("Need at least 2 valid folders under --image_path.")

    query_dir, query_images = random.choice(image_dirs)
    query_image = random.choice(query_images)

    same_folder_refs = [p for p in query_images if p != query_image]

    other_folder_refs = []
    for folder, images in image_dirs:
        if folder == query_dir:
            continue
        other_folder_refs.append(random.choice(images))

    candidates = []
    for p in same_folder_refs:
        candidates.append((p, "same_folder"))
    for p in other_folder_refs:
        candidates.append((p, "other_folder"))

    model = DiffSim(torch.float16, device, args.ip_adapter)

    scored = []
    with torch.no_grad():
        for ref_path, ref_type in candidates:
            score = model.diffsim(
                image_A=query_image,
                image_B=ref_path,
                img_size=args.image_size,
                prompt=args.prompt,
                target_block=args.target_block,
                target_layer=args.target_layer,
                target_step=args.target_step,
                ip_adapter=args.ip_adapter,
                seed=args.seed,
                device=device,
                similarity=args.similarity,
            )

            if torch.is_tensor(score):
                score = float(score.detach().cpu().item())
            else:
                score = float(score)

            scored.append(
                {
                    "query_image": query_image,
                    "query_folder": query_dir,
                    "reference_image": ref_path,
                    "reference_type": ref_type,
                    "score": score,
                }
            )

    ranked = sorted(scored, key=lambda x: x["score"], reverse=True)

    out_path = args.out_path or "sref_ranking_result.json"
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    payload = {
        "seed": args.seed,
        "metric": args.metric,
        "similarity": args.similarity,
        "target_block": args.target_block,
        "target_layer": args.target_layer,
        "target_step": args.target_step,
        "query_image": query_image,
        "query_folder": query_dir,
        "num_same_folder_refs": len(same_folder_refs),
        "num_other_folder_refs": len(other_folder_refs),
        "ranking": ranked,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"Ranking saved to: {out_path}")
    print(f"Query image: {query_image}")
    print(f"Candidates: {len(ranked)}")


def main():
    args = arg_parse()
    if args.metric != "diffsim":
        raise ValueError("This script currently supports --metric diffsim only.")
    run_sref_ranking_once(args)


if __name__ == "__main__":
    main()
