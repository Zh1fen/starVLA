"""Audit a LingBot 6B full fine-tune. Run from the StarVLA root, using CPU only."""

import argparse
from collections import Counter
import json
from pathlib import Path

from safetensors import safe_open
import torch


def metrics(root):
    rows = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]
    assert rows, "No recorded steps"
    fields = ("flow_loss", "balance_loss", "router_z_loss", "depth_loss", "future_depth_loss", "video_loss")
    for row in rows:
        total = sum(row[name] for name in fields)
        assert abs(total - row["action_loss"]) < 1e-5, row
        assert 0 < row["grad_norm"] < float("inf"), row
        print(row["step"], row["action_loss"], total, row["grad_norm"], row["lr_applied"])
    return [(r["step"], r["consumed_batches"], r["action_loss"], r["grad_norm"], r["lr_applied"]) for r in rows]


def group(key):
    for pattern, name in (
        (".visual.", "vision"),
        ("joint_model.vlm", "language"),
        ("experts.", "moe"),
        ("action_expert", "action"),
        ("action_out_proj", "action"),
        ("align", "aux"),
    ):
        if pattern in key:
            return name
    return "other"


def weights(path):
    return torch.load(path / "final_model/pytorch_model.pt", weights_only=True, mmap=True, map_location="cpu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--reference", type=Path, help="Uninterrupted run under identical conditions")
    parser.add_argument(
        "--base",
        type=Path,
        default=Path("playground/Checkpoints/lingbot_v2_6b_base_starvla/checkpoints/model.safetensors"),
    )
    args = parser.parse_args()
    run = weights(args.run)
    progress = metrics(args.run)
    if args.reference:
        reference = weights(args.reference)
        assert set(run) == set(reference)
        assert progress == metrics(args.reference)
    changed = Counter()
    with safe_open(args.base, framework="pt") as base:
        assert set(run) == set(base.keys())
        for key, value in run.items():
            assert torch.isfinite(value).all(), key
            before = base.get_tensor(key).to(value.dtype)
            assert before.shape == value.shape, key
            if not torch.equal(value, before):
                changed[group(key)] += 1
            if args.reference:
                torch.testing.assert_close(value, reference[key], rtol=0, atol=0, msg=key)
    assert all(changed[name] for name in ("vision", "language", "moe", "action", "aux")), changed
    print(f"PASS: {len(run)} finite tensors, updates by component: {changed}")


if __name__ == "__main__":
    main()
