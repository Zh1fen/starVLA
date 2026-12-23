"""Matrix Muon and AdamW fallback for single-device/DDP LingBot training.

Adapted from Robbyant/lingbot-vla-v2 (951475ae, Apache-2.0). Each packed expert
is orthogonalized independently. Never feed flattened FSDP shards to Muon.
"""

import math
from collections import defaultdict

import torch


def muon_groups(model, groups, expert_lr):
    names = {id(p): name for name, p in model.named_parameters()}
    embeddings = {id(module.weight) for module in model.modules() if isinstance(module, torch.nn.Embedding)}
    result = []
    for group in groups:
        parts = defaultdict(list)
        for p in group["params"]:
            if not p.requires_grad:
                continue
            name = names[id(p)]
            matrix = (
                p.ndim in (2, 3)
                and id(p) not in embeddings
                and not any(tag in name for tag in ("embed_tokens", "embedding", "lm_head", "output_layer"))
            )
            scaled = expert_lr and ".mlp.experts." in name
            parts[matrix, scaled].append(p)
        for (matrix, scaled), params in parts.items():
            scale = 1.0
            if scaled:
                cfg = model.policy.config
                scale = math.sqrt(cfg.token_num_experts / cfg.token_top_k)
            suffix = ("muon" if matrix else "adamw") + ("_experts" if scaled else "")
            result.append(dict(params=params, lr=group["lr"] * scale, name=f"{group['name']}_{suffix}", muon=matrix))
    return result


@torch.no_grad()
def orthogonalize(gradient):
    x = gradient.bfloat16()
    transpose = x.size(-2) > x.size(-1)
    if transpose:
        x = x.mT
    x = x / x.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)
    multiply = torch.addmm if x.ndim == 2 else torch.baddbmm
    for _ in range(5):
        gram = x @ x.mT
        update = multiply(gram, gram, gram, beta=-4.775, alpha=2.0315)
        x = multiply(x, update, x, beta=3.4445)
    return (x.mT if transpose else x).to(gradient.dtype)


class MuonAdamW(torch.optim.AdamW):
    """One optimizer state and one scheduler for both kinds of parameter groups."""

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("This trainer uses explicit forward/backward")
        groups = self.param_groups
        for group in groups:
            if not group["muon"]:
                continue
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                    state["step"] = torch.zeros((), device=p.device)
                state["step"].add_(1)
                buf = state["momentum_buffer"].lerp_(p.grad, 0.05)
                direction = orthogonalize(p.grad.lerp(buf, 0.95))
                adjusted_lr = lr * 0.2 * math.sqrt(max(p.shape[-2:]))
                p.mul_(1 - lr * group["weight_decay"]).add_(direction, alpha=-adjusted_lr)
        try:
            self.param_groups = [g for g in groups if not g["muon"]]
            return super().step()
        finally:
            self.param_groups = groups
