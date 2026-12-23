# Adapted for StarVLA teacher inference from Robbyant/lingbot-vla-v2 (951475ae).
"""Inference helpers for DINOv3 video backbones."""

from .causal_eval import CausalEvalAdapter

__all__ = ["CausalEvalAdapter"]
