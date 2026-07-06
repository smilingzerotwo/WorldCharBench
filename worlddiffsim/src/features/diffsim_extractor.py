from __future__ import annotations

import logging

import torch

from worlddiffsim.feature_extractor import DiffSimFeatureExtractor

LOGGER = logging.getLogger(__name__)


def extract_diffsim_feature(
    image_path: str,
    image_size: int = 512,
    target_block: str = "up_blocks",
    target_layer: int = 0,
    target_step: int = 600,
    seed: int = 2334,
    device: str = "cuda",
    feature_type: str = "query",
) -> torch.Tensor:
    """
    Extract a stable 1D DiffSim feature for supervised WorldDiffSim-Sup.

    The SD1.5 up block at index 0 has no attention module in this project. For
    the public default target_block=up_blocks,target_layer=0, use the first
    attention-bearing up block internally.
    """
    effective_layer = target_layer
    if target_block == "up_blocks" and target_layer == 0:
        effective_layer = 1
        LOGGER.warning("Remapping up_blocks target_layer=0 to attention-bearing layer 1.")

    extractor = DiffSimFeatureExtractor(
        target_block=target_block,
        target_layer=effective_layer,
        target_step=target_step,
        image_size=image_size,
        seed=seed,
        device=device,
        feature_type=feature_type,
    )
    feature = extractor.extract_embedding(image_path, pooling="mean_std", normalize=True)
    tensor = torch.as_tensor(feature, dtype=torch.float32).flatten()
    LOGGER.info("Extracted DiffSim feature dim=%d for %s", tensor.numel(), image_path)
    return tensor
