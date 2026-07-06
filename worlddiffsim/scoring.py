from __future__ import annotations

import numpy as np


def cosine_similarity(query_emb: np.ndarray, prototypes: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    query = query_emb.astype(np.float32)
    protos = prototypes.astype(np.float32)

    query_norm = query / (np.linalg.norm(query) + eps)
    protos_norm = protos / (np.linalg.norm(protos, axis=1, keepdims=True) + eps)

    return protos_norm @ query_norm


def score_world_max(query_emb: np.ndarray, world_prototypes: np.ndarray) -> float:
    scores = cosine_similarity(query_emb, world_prototypes)
    return float(np.max(scores)) if scores.size > 0 else float("-inf")


def score_world_mean(query_emb: np.ndarray, world_prototypes: np.ndarray) -> float:
    scores = cosine_similarity(query_emb, world_prototypes)
    return float(np.mean(scores)) if scores.size > 0 else float("-inf")


def score_world_topm(query_emb: np.ndarray, world_prototypes: np.ndarray, top_m: int = 2) -> float:
    scores = cosine_similarity(query_emb, world_prototypes)
    if scores.size == 0:
        return float("-inf")
    top_m = max(int(top_m), 1)
    top_m = min(top_m, scores.size)
    top_scores = np.sort(scores)[-top_m:]
    return float(np.mean(top_scores))
