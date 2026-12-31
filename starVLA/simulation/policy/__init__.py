"""仿真策略入口。模型权重与推理依赖按需加载。"""
from .checkpoint import checkpoint_codec, load_policy, normalize

__all__ = ["checkpoint_codec", "load_policy", "normalize"]
