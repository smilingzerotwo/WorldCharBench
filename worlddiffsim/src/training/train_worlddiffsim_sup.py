from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Dict, List

import torch
from torch import nn
from torch.utils.data import DataLoader

from worlddiffsim.src.data.dataset import CachedFeatureDataset, build_world_label_map
from worlddiffsim.src.losses.supcon import SupConLoss
from worlddiffsim.src.models.worlddiffsim_sup import WorldDiffSimSupModel
from worlddiffsim.src.utils.device import resolve_device
from worlddiffsim.src.utils.io import ensure_dir, read_csv, write_json
from worlddiffsim.src.utils.seed import set_seed


def _collate(batch: List[dict]) -> dict:
    return {
        "feature": torch.stack([item["feature"] for item in batch], dim=0),
        "label": torch.stack([item["label"] for item in batch], dim=0),
    }


def _run_epoch(
    model: WorldDiffSimSupModel,
    loader: DataLoader,
    device: torch.device,
    ce_loss_fn: nn.Module,
    supcon_loss_fn: SupConLoss,
    lambda_supcon: float,
    optimizer: torch.optim.Optimizer | None = None,
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    totals = {"loss": 0.0, "ce_loss": 0.0, "supcon_loss": 0.0, "correct": 0.0, "count": 0.0}

    for batch in loader:
        features = batch["feature"].to(device)
        labels = batch["label"].to(device)
        with torch.set_grad_enabled(is_train):
            embeddings, logits = model(features)
            ce_loss = ce_loss_fn(logits, labels)
            supcon_loss = supcon_loss_fn(embeddings, labels) if lambda_supcon > 0 else embeddings.new_tensor(0.0)
            loss = ce_loss + lambda_supcon * supcon_loss
            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        batch_size = float(labels.numel())
        totals["loss"] += float(loss.detach().cpu()) * batch_size
        totals["ce_loss"] += float(ce_loss.detach().cpu()) * batch_size
        totals["supcon_loss"] += float(supcon_loss.detach().cpu()) * batch_size
        totals["correct"] += float((logits.argmax(dim=1) == labels).sum().detach().cpu())
        totals["count"] += batch_size

    count = max(totals["count"], 1.0)
    return {
        "loss": totals["loss"] / count,
        "ce_loss": totals["ce_loss"] / count,
        "supcon_loss": totals["supcon_loss"] / count,
        "acc": totals["correct"] / count,
    }


def train_worlddiffsim_sup(
    metadata: str,
    feature_cache: str,
    output_dir: str,
    in_dim: int = 320,
    hidden_dim: int = 256,
    embed_dim: int = 128,
    batch_size: int = 64,
    epochs: int = 50,
    lr: float = 1e-3,
    lambda_supcon: float = 0.1,
    device: str = "auto",
    seed: int = 2334,
) -> None:
    set_seed(seed)
    ensure_dir(output_dir)
    rows = read_csv(metadata)
    world_label_map = build_world_label_map(rows)
    write_json(os.path.join(output_dir, "world_label_map.json"), world_label_map)

    train_dataset = CachedFeatureDataset(metadata, feature_cache, ["train"], world_label_map)
    val_splits = ["val"] if any(row["split"] == "val" for row in rows) else ["test"]
    val_dataset = CachedFeatureDataset(metadata, feature_cache, val_splits, world_label_map)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=_collate)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=_collate)

    torch_device = resolve_device(device)
    model = WorldDiffSimSupModel(
        in_dim=in_dim,
        hidden_dim=hidden_dim,
        embed_dim=embed_dim,
        num_worlds=len(world_label_map),
    ).to(torch_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    ce_loss_fn = nn.CrossEntropyLoss()
    supcon_loss_fn = SupConLoss()

    best_val_acc = -1.0
    log_rows: List[Dict[str, float | int]] = []
    for epoch in range(1, epochs + 1):
        train_metrics = _run_epoch(
            model, train_loader, torch_device, ce_loss_fn, supcon_loss_fn, lambda_supcon, optimizer
        )
        val_metrics = _run_epoch(model, val_loader, torch_device, ce_loss_fn, supcon_loss_fn, lambda_supcon)
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_ce_loss": train_metrics["ce_loss"],
            "train_supcon_loss": train_metrics["supcon_loss"],
            "train_acc": train_metrics["acc"],
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],
        }
        log_rows.append(row)
        print(
            f"epoch={epoch} train_loss={row['train_loss']:.6f} train_acc={row['train_acc']:.4f} "
            f"val_loss={row['val_loss']:.6f} val_acc={row['val_acc']:.4f}"
        )
        checkpoint = {
            "model_state": model.state_dict(),
            "in_dim": in_dim,
            "hidden_dim": hidden_dim,
            "embed_dim": embed_dim,
            "num_worlds": len(world_label_map),
            "world_label_map": world_label_map,
        }
        torch.save(checkpoint, os.path.join(output_dir, "last_model.pt"))
        if val_metrics["acc"] > best_val_acc:
            best_val_acc = val_metrics["acc"]
            torch.save(checkpoint, os.path.join(output_dir, "best_model.pt"))

    write_json(os.path.join(output_dir, "train_log.json"), log_rows)
    with open(Path(output_dir) / "train_log.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
        writer.writeheader()
        writer.writerows(log_rows)
