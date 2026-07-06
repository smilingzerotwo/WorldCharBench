"""WorldDiffSim-Sup package."""

__all__ = [
    "DiffSimFeatureExtractor",
    "pool_feature",
    "l2_normalize",
    "cosine_similarity",
    "score_world_max",
    "score_world_mean",
    "score_world_topm",
    "WorldDiffSimSupModel",
]


def __getattr__(name: str):
    if name == "DiffSimFeatureExtractor":
        from .feature_extractor import DiffSimFeatureExtractor

        return DiffSimFeatureExtractor
    if name in {"pool_feature", "l2_normalize"}:
        from .pooling import l2_normalize, pool_feature

        return {"pool_feature": pool_feature, "l2_normalize": l2_normalize}[name]
    if name in {"cosine_similarity", "score_world_max", "score_world_mean", "score_world_topm"}:
        from .scoring import cosine_similarity, score_world_max, score_world_mean, score_world_topm

        return {
            "cosine_similarity": cosine_similarity,
            "score_world_max": score_world_max,
            "score_world_mean": score_world_mean,
            "score_world_topm": score_world_topm,
        }[name]
    if name == "WorldDiffSimSupModel":
        from .src.models.worlddiffsim_sup import WorldDiffSimSupModel

        return WorldDiffSimSupModel
    raise AttributeError(f"module 'worlddiffsim' has no attribute {name!r}")
