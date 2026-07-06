from __future__ import annotations

from typing import Iterable

import numpy as np
import torch


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, ord=2)
    return x / (norm + eps)


def _to_numpy(feature: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(feature, torch.Tensor):
        feature = feature.detach().cpu().float().numpy()
    return np.asarray(feature)


def _to_2d(feature: np.ndarray) -> np.ndarray:
    if feature.ndim == 0:
        return feature.reshape(1, 1)
    if feature.ndim == 1:
        return feature.reshape(1, -1)

    x = feature
    if x.ndim == 4 and x.shape[0] == 1:
        x = x[0]

    if x.ndim == 3:
        # [C,H,W] -> [H*W, C]
        if x.shape[0] <= 512 and x.shape[1] >= 4 and x.shape[2] >= 4:
            x = np.transpose(x, (1, 2, 0)).reshape(-1, x.shape[0])
        else:
            # [tokens, dim]
            x = x.reshape(-1, x.shape[-1])
    elif x.ndim == 4:
        # Prefer attention-style [B,heads,tokens,dim]
        if x.shape[1] <= 64 and x.shape[3] <= 256 and x.shape[2] > x.shape[3]:
            x = x.reshape(-1, x.shape[-1])
        else:
            # [B,C,H,W] -> [B*H*W, C]
            x = np.transpose(x, (0, 2, 3, 1)).reshape(-1, x.shape[1])
    else:
        x = x.reshape(-1, x.shape[-1])

    return x


def pool_feature(
    feature: torch.Tensor | np.ndarray,
    mode: str = "mean_std",
    normalize: bool = True,
) -> np.ndarray:
    """
    Pool attention features into a 1D style embedding.

    Supported modes: mean, mean_std
    """
    x = _to_numpy(feature)
    x2d = _to_2d(x)

    mode = (mode or "mean_std").lower()
    if mode == "mean":
        pooled = x2d.mean(axis=0)
    else:
        mean = x2d.mean(axis=0)
        std = x2d.std(axis=0)
        pooled = np.concatenate([mean, std], axis=0)

    pooled = pooled.astype(np.float32)
    if normalize:
        pooled = l2_normalize(pooled)
    return pooled
