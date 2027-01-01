"""Check LingBot 6B forward and backward on one RoboTwin sample. No optimizer or checkpoint writes."""

from pathlib import Path
import argparse
import os
import torch
from transformers.modeling_utils import no_init_weights
from omegaconf import OmegaConf
from starVLA.model.framework.VLM4A.LingBotVLA2 import LingBotVLA2
from starVLA.dataloader.lerobot_datasets import get_vla_dataset
from check_lingbot_run import group
from starVLA.training.trainer_utils.training_state import read_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recipe",
        type=Path,
        default=Path("examples/simBenchmarks/Robotwin/train_files/lingbot_v2/lingbot_v2_robotwin.yaml"),
    )
    parser.add_argument("--checkpoint", type=Path, help="Default to the recipe's pretrained checkpoint")
    parser.add_argument("--memory-fraction", type=float, default=1.0)
    parser.add_argument("--cpu", action="store_true", help="在 CPU 上执行单样本前向和反向")
    args = parser.parse_args()
    device = torch.device("cpu" if args.cpu else "cuda")
    if not args.cpu and (not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1):
        raise RuntimeError("Select exactly one CUDA device explicitly")
    if not args.cpu:
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
    torch.manual_seed(42)
    cfg = OmegaConf.load(args.recipe)
    cfg.framework.teacher_cpu = True
    with no_init_weights():
        model = LingBotVLA2(cfg)
    assert all(p.requires_grad for p in model.parameters())
    print("Trainable", sum(p.numel() for p in model.parameters()))
    source = args.checkpoint or Path(cfg.trainer.pretrained_checkpoint)
    print("Reading", source)
    model.load_state_dict(read_weights(source), strict=True)
    print("Strict load OK")
    data = cfg.datasets.vla_data
    dataset = get_vla_dataset(data_cfg=data, seed=cfg.seed)
    batch = [dataset[0]]
    print("dataset", len(dataset))
    model.to(device).train()
    with torch.autocast(device.type, dtype=torch.bfloat16):
        out = model(batch)
    loss = out["action_loss"]
    parts = {
        k: float(out[k])
        for k in ("flow_loss", "balance_loss", "router_z_loss", "depth_loss", "future_depth_loss", "video_loss")
    }
    print("loss", loss.item(), "parts", parts)
    assert abs(loss.item() - sum(parts.values())) < 1e-5
    loss.backward()
    norms = {}
    for name, p in model.named_parameters():
        if p.grad is not None:
            norms.setdefault(group(name), []).append(torch.linalg.vector_norm(p.grad, dtype=torch.float32))
    norms = {g: torch.stack(v).norm().item() for g, v in norms.items()}
    print("Gradient norms", norms)
    assert all(0 < norms[g] < float("inf") for g in ("vision", "language", "action", "moe", "aux"))
    print("PASS one batch, no optimizer, no weight update", device)
    if not args.cpu:
        print("peak GiB", torch.cuda.max_memory_allocated() / 2**30)


if __name__ == "__main__":
    main()
