# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Jinhui YE / HKUST University] in [2025].

"""
StarVLA uses native PyTorch + Accelerate + DeepSpeed, keeping the training loop explicit.
Conventions:
1. Store runtime state in dicts where possible (simplifies data info, procesing info, config, etc).
2. Use multiple dataloaders to adapt heterogeneous data types / task mixtures.
3. Put each training strategy in its own `trainer_*.py` file (avoid large if-else chains).
"""

# Standard Library
import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Tuple

# Third-Party Libraries
import numpy as np
import torch
import torch.distributed as dist

# NPU support: import torch_npu and enable automatic CUDA→NPU mapping.
# On GPU-only environments this is a no-op (ImportError is silently ignored).
try:
    import torch_npu  # noqa: F401 - importing enables NPU support.
    from torch_npu.contrib import transfer_to_npu  # noqa: F401 - installs CUDA-to-NPU mappings.
except ImportError:
    pass

import wandb
from accelerate import Accelerator, DeepSpeedPlugin
from accelerate.logging import get_logger
from accelerate.utils import DistributedType, set_seed
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoProcessor, get_scheduler

# Local Modules
from starVLA.dataloader import build_dataloader
from starVLA.model.framework.base_framework import build_framework
from starVLA.model.framework.share_tools import apply_config_compat
from starVLA.training.trainer_utils.config_tracker import AccessTrackedConfig, wrap_config
from starVLA.training.trainer_utils.trainer_tools import TrainerUtils, build_param_lr_groups, normalize_dotlist_args


def build_accelerator(cfg):
    """配置官方训练入口的 Accelerate 后端，默认沿用原有 DeepSpeed 启动方式。"""
    from datetime import timedelta
    from accelerate.utils import DistributedDataParallelKwargs, GradientAccumulationPlugin, InitProcessGroupKwargs

    handlers = []
    if "STARVLA_DISTRIBUTED_TIMEOUT" in os.environ:
        handlers.append(
            InitProcessGroupKwargs(timeout=timedelta(seconds=int(os.environ["STARVLA_DISTRIBUTED_TIMEOUT"])))
        )
    if not cfg.trainer.get("stateful", False):
        plugin = None if os.environ.get("STARVLA_DISABLE_DEEPSPEED") == "1" else DeepSpeedPlugin()
        return Accelerator(deepspeed_plugin=plugin, kwargs_handlers=handlers)

    strategy = cfg.trainer.get("strategy", "ddp")
    steps = int(cfg.trainer.gradient_accumulation_steps)
    if steps < 1:
        raise ValueError("gradient_accumulation_steps 必须为正整数")
    fsdp = None
    if strategy == "fsdp_cpu":
        from accelerate import FullyShardedDataParallelPlugin
        from torch.distributed.fsdp import CPUOffload

        if not torch.cuda.is_available() or int(os.environ.get("WORLD_SIZE", 1)) < 2:
            raise ValueError("fsdp_cpu 需要至少两张 CUDA 卡，单卡请使用 ddp")
        fsdp = FullyShardedDataParallelPlugin(
            cpu_offload=CPUOffload(offload_params=True),
            use_orig_params=True,
            sync_module_states=True,
            limit_all_gathers=True,
            state_dict_type="FULL_STATE_DICT",
        )
    elif strategy == "ddp":
        handlers.append(DistributedDataParallelKwargs(find_unused_parameters=True, gradient_as_bucket_view=True))
    else:
        raise ValueError(f"未知的完整续训策略 {strategy}")
    acc = Accelerator(
        fsdp_plugin=fsdp,
        kwargs_handlers=handlers,
        step_scheduler_with_optimizer=False,
        gradient_accumulation_plugin=GradientAccumulationPlugin(num_steps=steps, sync_with_dataloader=False),
    )
    if acc.distributed_type.value not in ({"FSDP"} if fsdp else {"NO", "MULTI_GPU", "MULTI_CPU"}):
        raise ValueError(f"启动环境和 trainer.strategy 不一致：{acc.distributed_type} / {strategy}")
    if acc.device.type == "cuda" and "STARVLA_CUDA_MEMORY_FRACTION" in os.environ:
        # 单卡 Accelerate 可能返回没有索引的 cuda 设备，None 使用当前可见卡。
        torch.cuda.set_per_process_memory_fraction(float(os.environ["STARVLA_CUDA_MEMORY_FRACTION"]), acc.device.index)
    return acc


def _unwrap_model(accelerator, model):
    """Avoid importing a broken optional DeepSpeed install in single-GPU mode."""
    if os.environ.get("STARVLA_DISABLE_DEEPSPEED") == "1":
        return model.module if hasattr(model, "module") else model
    return accelerator.unwrap_model(model)


def _get_state_dict(accelerator, model):
    if accelerator.distributed_type == DistributedType.FSDP:
        # Every shard owner participates in reconstructing the export on rank zero.
        return accelerator.get_state_dict(model)
    ds_plugin = getattr(getattr(accelerator, "state", None), "deepspeed_plugin", None)
    if accelerator.distributed_type == DistributedType.DEEPSPEED and getattr(ds_plugin, "zero_stage", None) == 3:
        return accelerator.get_state_dict(model)
    if not accelerator.is_main_process:
        return None
    if os.environ.get("STARVLA_DISABLE_DEEPSPEED") == "1":
        return _unwrap_model(accelerator, model).state_dict()
    return accelerator.get_state_dict(model)


# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Initialize logger
logger = get_logger(__name__)


def _has_deepspeed_moe_params(param_groups) -> bool:
    for group in param_groups:
        for param in group.get("params", []):
            if getattr(param, "allreduce", True) is False and hasattr(param, "group_name"):
                return True
    return False


def _split_deepspeed_moe_param_groups(param_groups):
    if not _has_deepspeed_moe_params(param_groups):
        return param_groups
    from deepspeed.moe.utils import split_params_into_different_moe_groups_for_optimizer

    return split_params_into_different_moe_groups_for_optimizer(param_groups)


def load_fast_tokenizer():
    return AutoProcessor.from_pretrained("physical-intelligence/fast", trust_remote_code=True)


def setup_directories(cfg) -> Path:
    """Create output directory and checkpoint directory."""
    cfg.output_dir = os.path.join(cfg.run_root_dir, cfg.run_id)
    output_dir = Path(cfg.output_dir)

    if not dist.is_initialized() or dist.get_rank() == 0:
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(output_dir / "checkpoints", exist_ok=True)

    return output_dir


def prepare_data(cfg, accelerator, output_dir) -> DataLoader:
    """Prepare VLA training data."""
    logger.info(f"Creating VLA Dataset with Mixture `{cfg.datasets.vla_data.data_mix}`")
    vla_train_dataloader = build_dataloader(cfg=cfg, dataset_py=cfg.datasets.vla_data.dataset_py)

    accelerator.dataloader_config.dispatch_batches = False
    if dist.is_initialized():
        dist.barrier()
    return vla_train_dataloader


def setup_optimizer_and_scheduler(model, cfg) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler._LRScheduler]:
    """Set optimizer and scheduler."""
    param_groups = build_param_lr_groups(model=model, cfg=cfg)
    param_groups = _split_deepspeed_moe_param_groups(param_groups)
    builder = torch.optim.AdamW
    if cfg.trainer.get("stateful", False):
        if cfg.trainer.optimizer.name.lower() == "muon":
            from starVLA.training.trainer_utils.muon import muon_groups, MuonAdamW
            if cfg.trainer.get("strategy", "ddp") != "ddp":
                raise ValueError("Muon requires intact weight matrices. Use ddp or switch to AdamW.")
            param_groups = muon_groups(model, param_groups, cfg.trainer.get("use_moe_expert_lr", True))
            builder = MuonAdamW
        elif cfg.trainer.optimizer.name.lower() != "adamw":
            raise ValueError("Expected AdamW or Muon")
    optimizer = builder(
        param_groups,
        lr=cfg.trainer.learning_rate.base,
        betas=tuple(cfg.trainer.optimizer.betas),
        weight_decay=cfg.trainer.optimizer.weight_decay,
        eps=cfg.trainer.optimizer.eps,
        fused=cfg.trainer.optimizer.get("fused", True),
    )

    if dist.is_initialized() and dist.get_rank() == 0:
        for group in optimizer.param_groups:
            logger.info(f"LR Group {group['name']}: lr={group['lr']}, num_params={len(group['params'])}")

    # Strip keys unknown to transformers' get_scheduler before passing kwargs.
    sched_kwargs = {k: v for k, v in cfg.trainer.scheduler_specific_kwargs.items()}
    lr_scheduler = get_scheduler(
        name=cfg.trainer.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=cfg.trainer.num_warmup_steps,
        num_training_steps=cfg.trainer.max_train_steps,
        scheduler_specific_kwargs=sched_kwargs,
    )

    return optimizer, lr_scheduler


class VLATrainer(TrainerUtils):
    def __init__(self, cfg, model, vla_train_dataloader, optimizer, lr_scheduler, accelerator):
        self.config = cfg
        self.model = model
        self.vla_train_dataloader = vla_train_dataloader
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.accelerator = accelerator

        self.state = None
        self.metrics = {}
        self.completed_steps = 0
        self.total_batch_size = self._calculate_total_batch_size()

    def prepare_training(self):
        rank = dist.get_rank() if dist.is_initialized() else 0
        seed = self.config.seed + rank if hasattr(self.config, "seed") else rank + 3047
        set_seed(seed)

        if self.config.trainer.get("stateful", False):
            from starVLA.training.trainer_utils.training_state import TrainingState

            self.state = TrainingState(self.config, self.accelerator, self.vla_train_dataloader)
            self.completed_steps = self.state.step
            if not self.state.resume_dir:
                self._save_initial_configs()
            self.state.load(self.model)
        else:
            self._save_initial_configs()
            self._init_checkpointing()
            self._adjust_lr_scheduler_for_resume()

        save_artifacts = getattr(self.model, "save_training_artifacts", None)
        if save_artifacts is not None:
            if self.accelerator.is_main_process:
                save_artifacts(self.config.output_dir)
            self.accelerator.wait_for_everyone()

        freeze_modules = (
            self.config.trainer.freeze_modules
            if (self.config and hasattr(self.config.trainer, "freeze_modules"))
            else None
        )
        self.model = self.freeze_backbones(self.model, freeze_modules=freeze_modules)
        self.print_trainable_parameters(self.model)

        if self.state and self.state.sharded:
            from torch.distributed.fsdp.wrap import CustomPolicy

            layers = tuple(self.model.fsdp_layer_types())
            self.accelerator.state.fsdp_plugin.auto_wrap_policy = CustomPolicy(
                lambda m: isinstance(m, layers) or (isinstance(m, torch.nn.Embedding) and m.num_embeddings > 100000)
            )
        if self.state:
            # 数据按进程维护游标，避免 Accelerate 二次分片。
            self.model, self.optimizer, self.lr_scheduler = self.setup_distributed_training(
                self.accelerator, self.model, self.optimizer, self.lr_scheduler
            )
            self.vla_train_dataloader = self.state.prepare_loader(self.vla_train_dataloader, self.config.seed)
        else:
            self.model, self.optimizer, self.vla_train_dataloader = self.setup_distributed_training(
                self.accelerator, self.model, self.optimizer, self.vla_train_dataloader
            )

        if getattr(self.accelerator, "is_fsdp2", False):
            from torch.distributed.fsdp import register_fsdp_forward_method

            register_fsdp_forward_method(self.model, "predict_action")

        self._init_wandb()
        if self.state:
            set_seed(seed)
            self.state.restore(self.optimizer, self.lr_scheduler)

    def _calculate_total_batch_size(self):
        """Calculate global batch size."""
        return (
            self.config.datasets.vla_data.per_device_batch_size
            * self.accelerator.num_processes
            * self.accelerator.gradient_accumulation_steps
        )

    def _init_wandb(self):
        """Initialize Weights & Biases (best-effort; must not block training)."""
        self._wandb_enabled = False
        if os.environ.get("WANDB_MODE") == "disabled" or os.environ.get("WANDB_DISABLED", "").lower() in {
            "1",
            "true",
            "yes",
        }:
            self.accelerator.wait_for_everyone()
            return
        if self.accelerator.is_main_process:
            try:
                wandb.init(
                    name=self.config.run_id,
                    dir=os.path.join(self.config.output_dir, "wandb"),
                    project=self.config.wandb_project,
                    entity=self.config.wandb_entity,
                    group="vla-train",
                )
                self._wandb_enabled = True
            except Exception as exc:
                logger.warning(f"W&B init failed; continuing without W&B: {exc}")
                self._wandb_enabled = False
        # Rendezvous after rank-0 W&B init. Otherwise a slow or failing init on
        # rank 0 lets the other ranks reach the first collective alone and
        # eventually hit an NCCL watchdog timeout.
        self.accelerator.wait_for_everyone()

    def _save_initial_configs(self):
        """Save full config and training script at the very start of training."""
        if not self.accelerator.is_main_process:
            return

        output_dir = Path(self.config.output_dir)

        # 1. Save config.full.yaml — the complete merged config (all parameters)
        if isinstance(self.config, AccessTrackedConfig):
            full_cfg = self.config.unwrap()
        else:
            full_cfg = self.config
        full_yaml_path = output_dir / "config.full.yaml"
        OmegaConf.save(full_cfg, full_yaml_path, resolve=True)
        logger.info(f"📝 Full config saved at {full_yaml_path}")

        if self.state:
            snapshot = OmegaConf.to_container(full_cfg, resolve=True)
            spec = snapshot["framework"].get("embodiment")
            if spec:
                path = output_dir / "embodiment.json"
                path.write_text(Path(spec).read_text())
                snapshot["framework"]["embodiment"] = str(path)
            OmegaConf.save(OmegaConf.create(snapshot), output_dir / "config.yaml")
            return

        # 2. Save config.yaml — accessed-only snapshot (will be updated at checkpoints)
        if isinstance(self.config, AccessTrackedConfig):
            self.config.save_accessed_config(output_dir / "config.yaml", use_original_values=False)
            logger.info(f"📊 Accessed config snapshot saved at {output_dir / 'config.yaml'}")

    def _init_checkpointing(self):
        """Initialize checkpoint directory and handle checkpoint loading."""
        self.checkpoint_dir = os.path.join(self.config.output_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        pretrained_checkpoint = getattr(self.config.trainer, "pretrained_checkpoint", None)
        is_resume = getattr(self.config.trainer, "is_resume", False)
        self.resume_from_checkpoint = pretrained_checkpoint

        if is_resume:
            resume_from_checkpoint, self.completed_steps = self._get_latest_checkpoint(self.checkpoint_dir)
            if resume_from_checkpoint:
                self.resume_from_checkpoint = resume_from_checkpoint
                self.model = self.load_pretrained_backbones(self.model, self.resume_from_checkpoint, reload_modules=None)
                logger.info(
                    f"Resuming training from checkpoint: {self.resume_from_checkpoint}, steps: {self.completed_steps}"
                )
                return

            logger.warning(f"No valid checkpoint found in {self.checkpoint_dir}. Starting training from scratch.")
            self.completed_steps = 0

        if pretrained_checkpoint:
            reload_modules = getattr(self.config.trainer, "reload_modules", None)
            self.model = self.load_pretrained_backbones(self.model, pretrained_checkpoint, reload_modules=reload_modules)
            self.completed_steps = 0
            self.resume_from_checkpoint = pretrained_checkpoint
            logger.info(f"Loaded pretrained checkpoint: {pretrained_checkpoint}, steps: {self.completed_steps}")
        else:
            logger.info("No pretrained checkpoint provided. Starting training from scratch.")
            self.completed_steps = 0

    def _adjust_lr_scheduler_for_resume(self):
        """Adjust LR scheduler state after resuming from non-zero steps."""
        if self.completed_steps > 0:
            logger.info(f"Adjusting LR scheduler for resume from step {self.completed_steps}")
            for _ in range(self.completed_steps):
                self.lr_scheduler.step()
            logger.info(
                f"LR scheduler adjusted to step {self.completed_steps}, current LR: {self.lr_scheduler.get_last_lr()}"
            )

    def _load_checkpoint(self, checkpoint_path):
        """Load checkpoint."""
        self.accelerator.load_state(checkpoint_path)
        self.accelerator.print(f"Resumed from checkpoint: {checkpoint_path}")

    def _save_checkpoint(self):
        """Save current training state."""
        if self.state:
            return self.state.save(self.completed_steps)
        state_dict = _get_state_dict(self.accelerator, self.model)
        state_dict = self._materialize_qwen_moe_ep_state_dict(state_dict)
        if self.accelerator.is_main_process:
            save_format = getattr(self.config.trainer, "save_format", "pt")
            checkpoint_path = os.path.join(self.checkpoint_dir, f"steps_{self.completed_steps}")
            if save_format == "safetensors":
                from safetensors.torch import save_file

                save_file(state_dict, checkpoint_path + "_model.safetensors")
            elif save_format == "pt":
                torch.save(state_dict, checkpoint_path + "_pytorch_model.pt")
            else:
                raise ValueError(f"Unsupported save_format `{save_format}`. Expected `pt` or `safetensors`.")

            summary_data = {"steps": self.completed_steps}
            with open(os.path.join(self.config.output_dir, "summary.jsonl"), "a") as f:
                f.write(json.dumps(summary_data) + "\n")
            self.accelerator.print(f"✅ Checkpoint saved at {checkpoint_path}")

            if isinstance(self.config, AccessTrackedConfig):
                logger.info("📊 Saving accessed configuration...")
                output_dir = Path(self.config.output_dir)
                self.config.save_accessed_config(output_dir / "config.yaml", use_original_values=False)
                logger.info("✅ Configuration files saved")

        self.accelerator.wait_for_everyone()

    def _log_metrics(self, metrics):
        """Record training metrics."""
        rank = dist.get_rank() if dist.is_initialized() else 0
        if self.completed_steps % self.config.trainer.logging_frequency == 0 and rank == 0:
            last_lrs = self.lr_scheduler.get_last_lr()
            for i, group in enumerate(self.optimizer.param_groups):
                group_name = group.get("name", str(i))
                metrics[f"learning_rate/{group_name}"] = last_lrs[i] if i < len(last_lrs) else last_lrs[-1]
            batches = self.state.offset if self.state else self.completed_steps
            # Streaming datasets need not have a finite length/epoch boundary.
            try:
                batches_per_epoch = len(self.vla_train_dataloader)
            except TypeError:
                batches_per_epoch = None
            if batches_per_epoch:
                metrics["epoch"] = round(batches / batches_per_epoch, 2)
            if self.state:
                row = dict(step=self.completed_steps, consumed_batches=batches, **metrics)
                with (Path(self.config.output_dir) / "metrics.jsonl").open("a") as file:
                    file.write(json.dumps(row, allow_nan=False) + "\n")
            if getattr(self, "_wandb_enabled", False):
                try:
                    wandb.log(metrics, step=self.completed_steps)
                except Exception as exc:
                    self._wandb_enabled = False
                    logger.warning(f"W&B log failed; disabling W&B: {exc}")
            logger.info(f"Step {self.completed_steps}, Loss: {metrics})")

    def _create_data_iterators(self):
        """Create data iterators."""
        loader = self.vla_train_dataloader
        self.vla_iter = self.state.iterator(loader) if self.state else iter(loader)

    def _get_next_batch(self):
        """Get next batch (automatically handle data loop)."""
        try:
            batch_vla = next(self.vla_iter)
        except StopIteration:
            if self.state:
                self._create_data_iterators()
            else:
                self.vla_iter, self.vla_epoch_count = TrainerUtils._reset_dataloader(
                    self.vla_train_dataloader, getattr(self, "vla_epoch_count", 0)
                )
            batch_vla = next(self.vla_iter)
        if self.state:
            self.state.offset += 1
        return batch_vla

    def train(self):
        """Execute training loop."""
        self.model.train()
        self._log_training_config()
        self._create_data_iterators()
        progress_bar = tqdm(
            total=self.config.trainer.max_train_steps,
            initial=self.completed_steps,
            disable=not self.accelerator.is_local_main_process,
        )

        while self.completed_steps < self.config.trainer.max_train_steps:
            t_start_data = time.perf_counter()
            batch_vla = self._get_next_batch()
            t_end_data = time.perf_counter()

            t_start_model = time.perf_counter()
            step_metrics = self._train_step(batch_vla)
            t_end_model = time.perf_counter()

            if not self.accelerator.sync_gradients or self.accelerator.optimizer_step_was_skipped:
                continue
            progress_bar.update(1)
            self.completed_steps += 1

            if self.accelerator.is_local_main_process:
                progress_bar.set_postfix({
                    "data_times": f"{t_end_data - t_start_data:.3f}",
                    "model_times": f"{t_end_model - t_start_model:.3f}",
                })

            interval = self.config.trainer.eval_interval
            if interval and self.completed_steps % interval == 0:
                step_metrics = self.eval_action_model(step_metrics, batch_vla)

            step_metrics["timing/data"] = t_end_data - t_start_data
            step_metrics["timing/model"] = t_end_model - t_start_model
            self._log_metrics(step_metrics)

            stop = self.state and self.state.stop == self.completed_steps
            interval = self.config.trainer.save_interval
            if stop or (interval and self.completed_steps % interval == 0):
                self._save_checkpoint()
            if stop:
                break

        progress_bar.close()
        self._finalize_training()

    @torch.no_grad()
    def eval_action_model(self, step_metrics, batch_vla):
        """Run simple action-eval on current batch and attach score to metrics."""
        if self.state:
            return self._eval_masked_actions(step_metrics, batch_vla)
        examples = self._get_next_batch()
        actions = [example["action"] for example in examples]
        output_dict = _unwrap_model(self.accelerator, self.model).predict_action(
            examples=examples, use_ddim=True, num_ddim_steps=20
        )

        if self.accelerator.is_main_process:
            normalized_actions = output_dict["normalized_actions"]
            actions = np.array(actions)
            num_pots = np.prod(actions.shape)
            score = TrainerUtils.euclidean_distance(normalized_actions, actions)
            step_metrics["mse_score"] = score / num_pots

        del examples
        if dist.is_initialized():
            dist.barrier()
        return step_metrics

    def _log_training_config(self):
        """Record training config."""
        if self.accelerator.is_main_process:
            logger.info("***** Training Configuration *****")
            logger.info(f"  Total optimization steps = {self.config.trainer.max_train_steps}")
            logger.info(f"  Per device batch size = {self.config.datasets.vla_data.per_device_batch_size}")
            logger.info(f"  Gradient accumulation steps = {self.accelerator.gradient_accumulation_steps}")
            logger.info(f"  Total batch size = {self.total_batch_size}")

    def _eval_masked_actions(self, step_metrics, batch):
        # 复用当前批次，避免评估改变采样进度。FSDP 需要所有进程进入根模块。
        self.model.eval()
        prediction = self.model(batch, predict=True)["normalized_actions"]
        policy = self.model.module if hasattr(self.model, "module") else self.model

        def normalized(sample):
            if sample.get("action_is_normalized", False):
                return np.asarray(sample["action"])
            proc = policy.processor
            return proc.unpack(proc.pack(sample["action"], "action")).numpy()

        actions = np.stack([normalized(x) for x in batch])
        valid = np.stack(
            [~np.asarray(x.get("action_is_pad", np.zeros(actions.shape[1])), dtype=bool) for x in batch]
        )
        squared = (prediction - actions)[valid] ** 2
        sums = torch.tensor([squared.sum(), squared.size], device=self.accelerator.device, dtype=torch.float32)
        total, count = self.accelerator.reduce(sums, reduction="sum")
        step_metrics["mse_score"] = (total / count).item()
        self.model.train()
        return step_metrics

    def _train_step(self, batch_vla, batch_vlm=None):
        """前向、反向和梯度同步均走同一条 Accelerate 训练路径。"""
        acc = self.accelerator
        with acc.accumulate(self.model):
            with torch.autocast(acc.device.type, dtype=torch.bfloat16):
                output = self.model(batch_vla)
                loss = output["action_loss"]
            if self.state:
                if not torch.isfinite(loss):
                    raise FloatingPointError("训练损失非有限值")
                for key, value in output.items():
                    if torch.is_tensor(value) and value.numel() == 1:
                        self.metrics[key] = self.metrics.get(key, 0.0) + value.detach().float() / acc.gradient_accumulation_steps
            acc.backward(loss)
            if acc.sync_gradients:
                clip = self.config.trainer.gradient_clipping
                if clip is not None or self.state:
                    norm = acc.clip_grad_norm_(self.model.parameters(), clip if clip is not None else float("inf"))
                    if self.state:
                        if not torch.isfinite(norm):
                            raise FloatingPointError("梯度非有限值")
                        self.metrics["grad_norm"] = norm.to(device=acc.device, dtype=torch.float32)
                if self.state:
                    self.metrics["lr_applied"] = loss.new_tensor(self.optimizer.param_groups[0]["lr"], dtype=torch.float32)
            self.optimizer.step()
            if acc.sync_gradients and not acc.optimizer_step_was_skipped:
                self.lr_scheduler.step()
            self.optimizer.zero_grad()

        if not self.state:
            return {"action_dit_loss": loss.item()}
        if not acc.sync_gradients:
            return {}
        values = acc.reduce(torch.stack(list(self.metrics.values())), reduction="mean")
        result = dict(zip(self.metrics, values.tolist()))
        self.metrics.clear()
        return result

    def _materialize_qwen_moe_ep_state_dict(self, state_dict):
        raw_model = _unwrap_model(self.accelerator, self.model)
        qwen_interface = getattr(raw_model, "qwen_vl_interface", None)
        qwen_model = getattr(qwen_interface, "model", None)
        language_model = getattr(getattr(qwen_model, "model", None), "language_model", None)
        layers = getattr(language_model, "layers", None)
        if layers is None or not dist.is_initialized():
            return state_dict

        ep_layers = []
        for layer_idx, layer in enumerate(layers):
            mlp = getattr(layer, "mlp", None)
            moe = getattr(mlp, "moe", None)
            ds_moe = getattr(moe, "deepspeed_moe", None)
            if ds_moe is not None and getattr(ds_moe, "ep_group", None) is not None:
                ep_layers.append((layer_idx, mlp, ds_moe))
        if not ep_layers:
            return state_dict

        materialized = state_dict
        if self.accelerator.is_main_process and state_dict is not None:
            materialized = {key: value for key, value in state_dict.items() if ".mlp.moe.deepspeed_moe." not in key}

        for layer_idx, _mlp, ds_moe in ep_layers:
            ep_group = ds_moe.ep_group
            group_rank = dist.get_rank(group=ep_group)
            group_dst = dist.get_global_rank(ep_group, 0)
            if group_dst != 0:
                continue

            local_experts = ds_moe.experts.deepspeed_experts
            group_size = dist.get_world_size(group=ep_group)
            prefix = f"qwen_vl_interface.model.model.language_model.layers.{layer_idx}.mlp."

            local_gate_up = torch.stack(
                [expert.gate_up_proj.weight.detach().transpose(0, 1).contiguous() for expert in local_experts],
                dim=0,
            )
            gate_up_parts = [torch.empty_like(local_gate_up) for _ in range(group_size)] if group_rank == 0 else None
            dist.gather(local_gate_up, gather_list=gate_up_parts, dst=group_dst, group=ep_group)
            if self.accelerator.is_main_process:
                materialized[prefix + "experts.gate_up_proj"] = torch.cat(gate_up_parts, dim=0).cpu()
            del local_gate_up, gate_up_parts

            local_down = torch.stack(
                [expert.down_proj.weight.detach().transpose(0, 1).contiguous() for expert in local_experts],
                dim=0,
            )
            down_parts = [torch.empty_like(local_down) for _ in range(group_size)] if group_rank == 0 else None
            dist.gather(local_down, gather_list=down_parts, dst=group_dst, group=ep_group)
            if self.accelerator.is_main_process:
                materialized[prefix + "experts.down_proj"] = torch.cat(down_parts, dim=0).cpu()
                materialized[prefix + "gate.weight"] = ds_moe.gate.wg.weight.detach().cpu().clone()
            del local_down, down_parts

        if self.accelerator.is_main_process:
            logging.getLogger(__name__).info("Materialized full Qwen3-VL-MoE expert weights from DeepSpeed EP shards")
        return materialized

    def _finalize_training(self):
        """Training end processing."""
        if self.state:
            if self.completed_steps == self.config.trainer.max_train_steps:
                self.state.export(self.model, self.completed_steps)
        else:
            state_dict = _get_state_dict(self.accelerator, self.model)
            state_dict = self._materialize_qwen_moe_ep_state_dict(state_dict)
        if not self.state and self.accelerator.is_main_process:
            save_format = getattr(self.config.trainer, "save_format", "pt")
            final_checkpoint = os.path.join(self.config.output_dir, "final_model")
            os.makedirs(final_checkpoint, exist_ok=True)
            if save_format == "safetensors":
                from safetensors.torch import save_file

                save_file(state_dict, os.path.join(final_checkpoint, "model.safetensors"))
            elif save_format == "pt":
                torch.save(state_dict, os.path.join(final_checkpoint, "pytorch_model.pt"))
            else:
                raise ValueError(f"Unsupported save_format `{save_format}`. Expected `pt` or `safetensors`.")
            if isinstance(self.config, AccessTrackedConfig):
                self.config.save_accessed_config(Path(self.config.output_dir) / "config.yaml", use_original_values=False)
            logger.info(f"Training complete. Final model saved at {final_checkpoint}")

        if self.accelerator.is_main_process and getattr(self, "_wandb_enabled", False):
            try:
                wandb.finish()
            except Exception:
                pass

        self.accelerator.wait_for_everyone()


def main(cfg) -> None:
    accelerator = build_accelerator(cfg)
    accelerator.print(accelerator.state)
    logger.info("VLA Training :: Warming Up")

    if cfg.is_debug and dist.is_initialized() and dist.get_rank() == 0:
        import debugpy

        debugpy.listen(("0.0.0.0", 10092))
        debugpy.wait_for_client()
    cfg = wrap_config(cfg)
    logger.info("✅ Configuration wrapped for access tracking")

    output_dir = setup_directories(cfg=cfg)
    if getattr(accelerator, "is_fsdp2", False):
        set_seed(cfg.seed)
    if cfg.trainer.get("stateful", False):
        from transformers.modeling_utils import no_init_weights

        if (output_dir / "config.full.yaml").exists() and not cfg.trainer.get("is_resume", False):
            raise FileExistsError(f"Refusing to overwrite existing run {output_dir}")
        accelerator.wait_for_everyone()
        # 完整续训会在首次前向前严格加载全部参数。
        with no_init_weights():
            vla = build_framework(cfg)
    else:
        vla = build_framework(cfg)
    vla_train_dataloader = prepare_data(cfg=cfg, accelerator=accelerator, output_dir=output_dir)
    optimizer, lr_scheduler = setup_optimizer_and_scheduler(model=vla, cfg=cfg)

    trainer = VLATrainer(
        cfg=cfg,
        model=vla,
        vla_train_dataloader=vla_train_dataloader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        accelerator=accelerator,
    )

    trainer.prepare_training()
    trainer.train()

    logger.info("... and that's all, folks!")
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_yaml",
        type=str,
        default="examples/simBenchmarks/SimplerEnv/train_files/starvla_cotrain_oxe.yaml",
        help="Path to YAML config",
    )
    args, clipargs = parser.parse_known_args()

    cfg = OmegaConf.load(args.config_yaml)
    dotlist = normalize_dotlist_args(clipargs)
    cli_cfg = OmegaConf.from_dotlist(dotlist)
    cfg = OmegaConf.merge(cfg, cli_cfg)

    # Normalise legacy YAML keys into the current `version_id == "0.21"` schema.
    # This is idempotent and does not modify framework class signatures.
    # See bar/config_tighten.md for the rationale.
    cfg = apply_config_compat(cfg)

    # Store source config path for later copying to output dir
    cfg.config_yaml = args.config_yaml

    main(cfg)
