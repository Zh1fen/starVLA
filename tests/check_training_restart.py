"""用小模型检查默认训练、断点恢复和导出。默认只用 CPU，支持 torchrun 两进程。"""

import os
import json

os.environ["STARVLA_DISABLE_DEEPSPEED"] = "1"
os.environ["WANDB_MODE"] = "disabled"
if os.environ.get("TEST_CUDA") == "1":
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("Explicit CUDA_VISIBLE_DEVICES required")
    os.environ["ACCELERATE_USE_CPU"] = "false"
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["ACCELERATE_USE_CPU"] = "true"

from pathlib import Path
import tempfile
import random
import torch
import torch.distributed as dist
import numpy as np
from torch.utils.data import DataLoader, Dataset
from omegaconf import OmegaConf
from starVLA.training.train_starvla import (
    VLATrainer,
    build_accelerator,
    setup_optimizer_and_scheduler,
    setup_directories,
    wrap_config,
)


class Examples(Dataset):
    epoch = 0

    def __len__(self):
        return 13

    def __getitem__(self, i):
        return torch.tensor([i / 13, self.epoch, random.random(), np.random.rand()], dtype=torch.float32)


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(4, 2)

    def forward(self, batch):
        batch = batch.to(self.fc.weight.device)
        value = self.fc(batch + torch.rand_like(batch)).float().square().mean()
        return {"action_loss": value, "flow_loss": value.detach()}


def run(root, name, optimizer, stop=0, resume=False, *, stateful=True, workers=0):
    cfg = OmegaConf.load("examples/simBenchmarks/Robotwin/train_files/lingbot_v2/lingbot_v2_robotwin.yaml")
    OmegaConf.resolve(cfg)  # 替换测试模型前解析配方中的跨段引用。
    cfg.framework = {"name": "test"}
    cfg.run_id = name
    cfg.run_root_dir = str(root)
    cfg.trainer.pretrained_checkpoint = str(root / "init.pt")
    cfg.trainer.optimizer.name = optimizer
    if not stateful:
        del cfg.trainer.stateful
        del cfg.trainer.strategy
    cfg.datasets.vla_data.num_workers = workers
    cfg.trainer.num_warmup_steps = 0
    cfg.trainer.max_train_steps = 5
    cfg.trainer.gradient_accumulation_steps = 2
    cfg.trainer.save_interval = 5 if stateful else 2
    cfg.trainer.stop_after_steps = stop
    cfg.trainer.is_resume = resume
    cfg.trainer.learning_rate.base = 0.02
    accelerator = build_accelerator(cfg)
    cfg = wrap_config(cfg)
    setup_directories(cfg)
    model = Policy()
    opt, sch = setup_optimizer_and_scheduler(model, cfg)
    trainer = VLATrainer(cfg, model, DataLoader(Examples(), batch_size=1, num_workers=workers), opt, sch, accelerator)
    trainer.prepare_training()
    if accelerator.num_processes > 1:
        assert isinstance(trainer.model, torch.nn.parallel.DistributedDataParallel)
    if stateful:
        assert trainer.state.offset == (4 if resume else 0)
    else:
        assert trainer.state is None
    trainer.train()
    folder = root / name
    if not stop:
        exported = torch.load(folder / "final_model/pytorch_model.pt", map_location="cpu", weights_only=True)
        assert set(exported) == set(model.state_dict())
        for key, tensor in model.state_dict().items():
            torch.testing.assert_close(exported[key], tensor.cpu(), atol=0, rtol=0)
        if stateful:
            rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
            assert [(row["step"], row["consumed_batches"]) for row in rows] == [(i, 2 * i) for i in range(1, 6)]
            assert [row["lr_applied"] for row in rows] == sorted([row["lr_applied"] for row in rows], reverse=True)
    else:
        assert not (folder / "final_model").exists()
        sd = folder / f"checkpoints/steps_{stop}_state"
        assert (sd / "complete.json").exists()
        assert (sd / f"random_states_{accelerator.process_index}.pkl").exists()
        assert (sd / "optimizer.bin").exists() and (sd / "scheduler.bin").exists()
        # 比有效断点更新的未完成目录必须被忽略。
        (folder / "checkpoints/.steps_3_incomplete").mkdir(exist_ok=True)
    return (
        opt.state_dict(),
        sch.state_dict(),
        model.state_dict(),
        torch.rand(3, device=accelerator.device),
        torch.rand(3),
        np.random.rand(),
        random.random(),
    )


def assert_same(a, b):
    if isinstance(a, (dict, list, tuple)):
        keys = a.keys() if isinstance(a, dict) else range(len(a))
        assert len(a) == len(b)
        for k in keys:
            assert_same(a[k], b[k])
    elif isinstance(a, str):
        assert a == b
    else:
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_restart():
    accelerator = build_accelerator(
        OmegaConf.load("examples/simBenchmarks/Robotwin/train_files/lingbot_v2/lingbot_v2_robotwin.yaml")
    )
    with tempfile.TemporaryDirectory(dir=".") as folder:
        paths = [folder]
        if dist.is_initialized():
            dist.broadcast_object_list(paths, src=0)
        root = Path(paths[0]).resolve()
        if accelerator.is_main_process:
            torch.save(Policy().state_dict(), root / "init.pt")
        accelerator.wait_for_everyone()
        run(root, "plain", "AdamW", stateful=False)
        assert (root / "plain/checkpoints/steps_4_pytorch_model.pt").exists()
        assert not list((root / "plain/checkpoints").glob("*_state"))
        print("PASS default trainer + standard export", flush=True)
        for opt in ("AdamW", "muon"):
            workers = int(os.environ.get("TEST_WORKERS", "0"))
            full = run(root, opt + "-full", opt, workers=workers)
            run(root, opt + "-split", opt, stop=2, workers=workers)
            actual = run(root, opt + "-split", opt, resume=True, workers=workers)
            assert_same(full, actual)
            print(
                f"PASS {opt} rank {accelerator.process_index}: model, optimizer, scheduler, RNG and batches", flush=True
            )
        accelerator.wait_for_everyone()


if __name__ == "__main__":
    test_restart()
    if dist.is_initialized():
        dist.destroy_process_group()
