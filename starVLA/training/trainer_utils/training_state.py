"""为 StarVLA 的标准模型文件配套保存 Accelerate 状态和采样进度。"""

import json
import os
import random
import shutil
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from accelerate.utils.constants import FSDP_MODEL_NAME, RNG_STATE_NAME, WEIGHTS_NAME
from omegaconf import OmegaConf
from safetensors.torch import load_file
from torch.utils.data import DataLoader, DistributedSampler


def read_weights(path):
    path = Path(path)
    if path.suffix == ".safetensors":
        return load_file(str(path))
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


class CursorSampler(DistributedSampler):
    """不解码已消费的样本，保持旧版断点的分片顺序。"""

    start = 0

    def __iter__(self):
        return islice(super().__iter__(), self.start, None)


def _publish(source, target):
    # SSHFS 等文件系统可能不支持硬链接。
    tmp = target.with_name("." + target.name + ".tmp")
    tmp.unlink(missing_ok=True)
    try:
        os.link(source, tmp)
    except OSError:
        shutil.copyfile(source, tmp)
    tmp.replace(target)


class TrainingState:
    """只在优化器更新边界记录断点，未发布 complete.json 的目录不参与恢复。"""

    def __init__(self, cfg, accelerator, loader):
        self.directory = Path(cfg.output_dir) / "checkpoints"
        self.acc = accelerator
        self.rank = accelerator.process_index
        self.world = accelerator.num_processes
        self.sharded = cfg.trainer.get("strategy", "ddp") == "fsdp_cpu"
        self.native = False
        self.stop = int(cfg.trainer.get("stop_after_steps", 0))
        if cfg.trainer.get("save_format", "pt") != "pt":
            raise ValueError("完整训练状态目前要求 trainer.save_format=pt")
        full = OmegaConf.to_container(cfg.unwrap(), resolve=True)
        settings = full["trainer"].copy()
        for key in ("is_resume", "stop_after_steps", "logging_frequency", "save_interval", "pretrained_checkpoint"):
            settings.pop(key, None)
        self.signature = dict(
            world=self.world,
            trainer=settings,
            seed=cfg.seed,
            framework=full["framework"],
            data=full["datasets"]["vla_data"],
            samples=len(loader.dataset),
        )
        if full["framework"].get("embodiment"):
            self.signature["embodiment"] = json.loads(Path(full["framework"]["embodiment"]).read_text())
        self.resume_dir = None
        self.offset = 0
        self.step = 0
        self.model_path = cfg.trainer.get("pretrained_checkpoint")
        if cfg.trainer.get("is_resume", False):
            candidates = sorted(
                self.directory.glob("steps_*_state/complete.json"),
                key=lambda p: int(p.parent.name.split("_")[1]),
                reverse=True,
            )
            if not candidates:
                raise FileNotFoundError("No complete training state for this run_id")
            manifest = json.loads(candidates[0].read_text())
            if self.signature != manifest["signature"]:
                raise ValueError("Resume requires the same world size, model, data, optimizer and schedule")
            self.resume_dir = candidates[0].parent
            self.native = manifest.get("backend") == "accelerate"
            if self.native:
                for rank in range(self.world):
                    rng = self.resume_dir / f"{RNG_STATE_NAME}_{rank}.pkl"
                    if not rng.is_file():
                        raise FileNotFoundError(rng)
            self.model_path = self.directory / manifest["model"]
            self.step = manifest["step"]
            self.offset = manifest["consumed_batches"]
        # 新训练可显式使用框架已初始化的参数（例如带预训练视觉骨干的 ACT）。
        self.from_model = not self.model_path and not self.resume_dir and cfg.trainer.get("init_from_model", False)
        if not self.from_model and (not self.model_path or not Path(self.model_path).is_file()):
            raise FileNotFoundError(self.model_path or "pretrained_checkpoint")
        if self.offset != self.step * self.acc.gradient_accumulation_steps:
            raise ValueError("数据游标与梯度累积步数不符")
        if self.step >= cfg.trainer.max_train_steps or (
            self.stop and not self.step < self.stop <= cfg.trainer.max_train_steps
        ):
            raise ValueError("请检查当前步数、stop_after_steps 和 max_train_steps")

    def prepare_loader(self, source, seed):
        # 已按 rank 分片，不再交给 prepare 二次分片。保留 CPU 上的原始图像和文本。
        sampler = CursorSampler(
            source.dataset, num_replicas=self.world, rank=self.rank, seed=seed, shuffle=True, drop_last=True
        )
        loader = DataLoader(
            source.dataset,
            batch_size=source.batch_size,
            sampler=sampler,
            num_workers=source.num_workers,
            collate_fn=source.collate_fn,
            drop_last=True,
            generator=torch.Generator(),
        )
        if not len(loader):
            raise ValueError("每个进程至少需要一个完整批次")
        return loader

    def iterator(self, loader):
        epoch, pos = divmod(self.offset, len(loader))
        loader.sampler.set_epoch(epoch)
        loader.dataset.epoch = epoch
        loader.generator.manual_seed(loader.sampler.seed + epoch)
        loader.sampler.start = 0 if loader.num_workers else pos * loader.batch_size
        iterator = iter(loader)
        if loader.num_workers:
            # 按原始顺序重放工作进程的随机操作。
            for _ in range(pos):
                next(iterator)
        return iterator

    def load(self, model):
        if not self.from_model and not self.native and self.rank == 0:
            model.load_state_dict(read_weights(self.model_path), strict=True)

    def restore(self, optimizer, scheduler):
        if self.resume_dir is None:
            return
        if self.native:
            self.acc.load_state(str(self.resume_dir), map_location="cpu")
        else:
            # 兼容此前本仓库写出的、包含 NumPy 随机状态的可信断点。
            rank = self.rank if self.sharded else 0
            optimizer.load_state_dict(read_weights(self.resume_dir / f"optimizer_{rank}.pt"))
            state = torch.load(self.resume_dir / f"rank_{self.rank}.pt", map_location="cpu", weights_only=False)
            scheduler.load_state_dict(state["scheduler"])
            rng = state["rng"]
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["cpu"])
            if rng["cuda"] is not None:
                torch.cuda.set_rng_state(rng["cuda"])
        if scheduler.state_dict()["last_epoch"] != self.step:
            raise ValueError("调度器和训练步数不一致")
        self.acc.print(f"已恢复第 {self.step} 步，每个进程已消费 {self.offset} 个批次")

    def save(self, step):
        name = f"steps_{step}"
        dst = self.directory / (name + "_state")
        temp = self.directory / ("." + name + "_incomplete")
        ckpt = self.directory / (name + "_pytorch_model.pt")
        if dst.exists():
            raise FileExistsError(dst)
        self.acc.save_state(str(temp), safe_serialization=False)
        self.acc.wait_for_everyone()
        if self.acc.is_main_process:
            weights = f"{FSDP_MODEL_NAME}.bin" if self.sharded else WEIGHTS_NAME
            _publish(temp / weights, ckpt)
            manifest = dict(
                backend="accelerate", model=ckpt.name, step=step, consumed_batches=self.offset, signature=self.signature
            )
            (temp / "complete.json").write_text(json.dumps(manifest, indent=2))
            temp.rename(dst)
            self.acc.print(f"已保存 {ckpt} 和 {dst}")
        self.acc.wait_for_everyone()

    def export(self, model, step):
        dst = self.directory.parent / "final_model/pytorch_model.pt"
        if self.acc.is_main_process:
            dst.parent.mkdir(exist_ok=True)
        if (self.directory / f"steps_{step}_state/complete.json").exists():
            if self.acc.is_main_process:
                _publish(self.directory / f"steps_{step}_pytorch_model.pt", dst)
        else:
            # FSDP 要求所有进程参与权重收集。
            weights = (
                self.acc.get_state_dict(model, unwrap=False)
                if self.sharded
                else (model.module if hasattr(model, "module") else model).state_dict()
            )
            if self.acc.is_main_process:
                tmp = dst.with_name(".model.tmp")
                torch.save(weights, tmp)
                tmp.replace(dst)
