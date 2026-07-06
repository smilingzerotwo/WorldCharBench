from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import torch

from .pooling import pool_feature


@dataclass
class DiffSimFeatureConfig:
    target_block: str = "up_blocks"
    target_layer: int | list[int] = 0
    target_step: int = 600
    image_size: int = 512
    seed: int = 2333
    device: str = "cuda"
    ip_adapter: bool = False
    prompt: str = "High quality image"
    feature_type: str = "query"  # query | key | value


class DiffSimFeatureExtractor:
    """
    Extract DiffSim intermediate attention feature for a single image.

    NOTE: This wraps existing DiffSim logic and does NOT compute pairwise similarity.
    """

    def __init__(
        self,
        config: Optional[DiffSimFeatureConfig | Dict[str, Any]] = None,
        target_block: str = "up_blocks",
        target_layer: int | list[int] = 0,
        target_step: int = 600,
        image_size: int = 512,
        seed: int = 2334,
        device: str = "cuda",
        ip_adapter: bool = False,
        prompt: str = "High quality image",
        feature_type: str = "query",
    ):
        if config is None:
            config = DiffSimFeatureConfig(
                target_block=target_block,
                target_layer=target_layer,
                target_step=target_step,
                image_size=image_size,
                seed=seed,
                device=device,
                ip_adapter=ip_adapter,
                prompt=prompt,
                feature_type=feature_type,
            )
        elif isinstance(config, dict):
            config = DiffSimFeatureConfig(**config)
        self.config = config

        if self.config.device == "cuda" and not torch.cuda.is_available():
            self.config.device = "cpu"

        self._set_seed(config.seed)
        from diffsim.diffsim import DiffSim

        self.model = DiffSim(device=config.device, ip_adapter=config.ip_adapter)

    @staticmethod
    def _set_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    @torch.no_grad()
    def extract_feature(self, image_path: str) -> torch.Tensor:
        """
        Extract a single image feature tensor from DiffSim.

        Returns a torch.Tensor (attention query/key/value).
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        q, k, v = self.model.diffsim_value(
            image_A=image_path,
            img_size=self.config.image_size,
            prompt=self.config.prompt,
            target_block=self.config.target_block,
            target_layer=self.config.target_layer,
            target_step=self.config.target_step,
            ip_adapter=self.config.ip_adapter,
            seed=self.config.seed,
            device=self.config.device,
            similarity="cosine",
        )

        feature_type = (self.config.feature_type or "query").lower()
        if feature_type == "key":
            return k
        if feature_type == "value":
            return v
        if feature_type != "query":
            # TODO: add support for other feature types if needed.
            return q
        return q

    def extract_embedding(
        self,
        image_path: str,
        pooling: str = "mean_std",
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Extract a pooled 1D style embedding from one image.
        """
        feature = self.extract_feature(image_path)
        return pool_feature(feature, mode=pooling, normalize=normalize)
