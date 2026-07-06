from typing import Any, Dict, List, Optional

import torch

from diffsim.diffsim import DiffSim

_MODEL_CACHE: Dict[str, DiffSim] = {}


def _get_model(device: str = "cuda", ip_adapter: bool = False) -> DiffSim:
    key = f"{device}|{ip_adapter}"
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = DiffSim(torch.float16, device=device, ip_adapter=ip_adapter)
    return _MODEL_CACHE[key]


def compute_style_score(
    query_image_path: str,
    reference_image_paths: List[str],
    topk: int = 5,
    *,
    device: Optional[str] = None,
    ip_adapter: bool = False,
    **kwargs: Any,
) -> Dict[str, Any]:
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = _get_model(device=dev, ip_adapter=ip_adapter)

    return model.compute_style_score(
        query_image_path=query_image_path,
        reference_image_paths=reference_image_paths,
        topk=topk,
        device=dev,
        ip_adapter=ip_adapter,
        **kwargs,
    )
