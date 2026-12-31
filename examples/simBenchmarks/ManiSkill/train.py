"""读取 ManiSkill 的 LeRobot v3 示范，复用 StarVLA 训练器和模型。"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from examples.simBenchmarks.ManiSkill.configs import CONFIG_DIR, config_path
from starVLA.simulation.data import Demonstrations
from starVLA.simulation.data.dataset import episode_split, physical_targets, stats, window_stats  # noqa: F401


def select_actions(data, *, space=None, representation=None, legacy_tcp=None):
    """将模型物理目标、原生控制器动作和历史 XYZ 标签分开选择。"""
    if legacy_tcp:
        if space or representation or "action" in data:
            raise ValueError("--legacy-tcp 只适用于旧 Panda 平移实验，不能与物理动作配方同用")
        data.pop("tcp_targets", None)
        data.action_representation = legacy_tcp
        return
    if space or "action" in data:
        if representation == "native":
            raise ValueError("选择 --action-space 时只能使用 absolute 或 relative")
        if space:
            data.pop("action_representation", None)
            data.pop("tcp_targets", None)
            if "action" not in data:
                data.action = {}
            data.action.space = space
        if representation:
            data.action.representation = representation
    elif representation in ("absolute", "relative"):
        raise ValueError("请用 --action-space joint 或 eef 明确动作空间。旧 Panda 平移实验用 --legacy-tcp")
    elif representation == "native":
        data.pop("tcp_targets", None)
        data.action_representation = "native"


def main():
    import torch
    from accelerate.utils import set_seed
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader, Subset

    from starVLA.simulation.policy.models import create_model, restore_progress
    from starVLA.training.train_starvla import VLATrainer, build_accelerator, setup_optimizer_and_scheduler, wrap_config

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=config_path, default=CONFIG_DIR / "act.yaml")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    for key in ("steps", "batch-size", "workers", "horizon", "seed", "eval-interval", "save-interval"):
        parser.add_argument("--"+key, type=int)
    parser.add_argument("--alignment", choices=["latest", "aligned"])
    parser.add_argument("--lr", type=float)
    parser.add_argument("--video-cache-mb", type=int, help="每个数据加载进程的 RGB 缓存预算，单位 MiB")
    parser.add_argument("--time-periods", type=float, nargs="+", help="按回合编码的周期，单位为控制步")
    parser.add_argument("--action-space", choices=["joint", "eef"],
                        help="选择版本化物理动作，默认使用相对表示。省略时沿用配方。")
    rep = parser.add_mutually_exclusive_group()
    rep.add_argument("--action-representation", choices=["native", "absolute", "relative"],
                     help="absolute 和 relative 需提供 joint 或 eef 动作空间。native 直接学习控制器动作。")
    rep.add_argument("--legacy-tcp", choices=["absolute", "relative"], help="仅复现实验用的 Panda XYZ 平移标签")
    parser.add_argument("--anchor-noise-mm", type=float, help="训练时 TCP 原点高斯扰动的单轴标准差，单位毫米")
    parser.add_argument("--initial-red-view", help="用指定视角的首帧红色重心代替网络的本体输入，仍使用实时图像")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int, default=0)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    cfg.output_dir, cfg.run_id = str(args.output), args.output.name
    t, d = cfg.trainer, cfg.datasets.vla_data
    t.stop_after_steps, t.is_resume = args.stop_after, args.resume
    if cfg.framework.name == "DiffusionPolicy":
        # 评估时单独的固定噪声流用于候选间比较，验证频率不影响训练采样。
        t.validation_seed = int(t.get("validation_seed", cfg.seed))
    try:
        select_actions(d, space=args.action_space, representation=args.action_representation, legacy_tcp=args.legacy_tcp)
    except ValueError as exc:
        parser.error(str(exc))
    for target, key, value in (
        (t, "max_train_steps", args.steps), (d, "per_device_batch_size", args.batch_size),
        (d, "workers", args.workers), (d, "alignment", args.alignment),
        (cfg, "seed", args.seed), (cfg.framework, "chunk_size", args.horizon),
        (t, "eval_interval", args.eval_interval), (t, "save_interval", args.save_interval),
        (t.learning_rate, "base", args.lr), (d, "video_cache_mb", args.video_cache_mb),
        (d, "initial_red_view", args.initial_red_view), (d, "anchor_noise_mm", args.anchor_noise_mm),
        (d, "time_periods", args.time_periods),
    ):
        if value is not None:
            target[key] = value
    if (min(t.max_train_steps, d.per_device_batch_size, t.eval_interval, t.save_interval) <= 0
            or not np.isfinite(t.learning_rate.base) or t.learning_rate.base <= 0 or d.workers < 0):
        parser.error("训练步数、间隔、学习率和批量须为正，加载进程数不能为负")
    t.num_warmup_steps = min(t.num_warmup_steps, t.max_train_steps//10)
    os.environ["WANDB_MODE"] = "disabled"
    acc = build_accelerator(cfg)
    if acc.num_processes != 1:
        raise ValueError("此示例仅支持单卡")
    if args.resume and not (args.output/"config.yaml").is_file():
        parser.error("无法找到要恢复的实验配置")
    if not args.resume and (args.output.exists() or args.output.is_symlink()):
        raise FileExistsError(args.output)
    set_seed(cfg.seed)
    data = Demonstrations(args.dataset, cfg)
    args.output.mkdir(parents=True, exist_ok=args.resume)
    (args.output/"checkpoints").mkdir(exist_ok=True)
    loader = DataLoader(Subset(data, data.train), batch_size=d.per_device_batch_size,
                        num_workers=d.workers, collate_fn=list)
    validation = DataLoader(Subset(data, data.val), batch_size=d.per_device_batch_size,
                            generator=torch.Generator(), collate_fn=list)
    model = create_model(cfg)
    cfg = wrap_config(cfg)
    opt, schedule = setup_optimizer_and_scheduler(model, cfg)

    class ManiSkillTrainer(VLATrainer):
        """复用官方更新与续训逻辑，在留出回合上按推理模式验证。"""

        @torch.no_grad()
        def eval_action_model(self, metrics, batch_vla):
            net = self.accelerator.unwrap_model(self.model)
            net.eval()
            error, count = 0., 0
            sampling = {}
            if cfg.framework.name == "DiffusionPolicy":
                sampling["generator"] = torch.Generator(device=self.accelerator.device).manual_seed(t.validation_seed)
            try:
                for examples in validation:
                    pred = net.predict_action(examples, **sampling)["normalized_actions"]
                    targets = np.stack([x["action"] for x in examples])
                    error += float(np.abs(pred-targets).sum())
                    count += targets.size
            finally:
                net.train()
            score = error/count
            if not np.isfinite(score):
                raise FloatingPointError("验证误差非有限值")
            metrics["val_l1"] = score
            info = args.output/"best_loss.json"
            record = dict(step=self.completed_steps, val_l1=score)
            if sampling:
                record["validation_seed"] = t.validation_seed
            with (args.output/"validation.jsonl").open("a") as out:
                print(json.dumps(record), file=out)
            if not info.exists() or score < json.loads(info.read_text())["val_l1"]:
                tmp = args.output/"best_loss.tmp"
                torch.save(net.state_dict(), tmp)
                tmp.replace(args.output/"best_loss.pt")
                info.write_text(json.dumps(record))
            return metrics

        def _finalize_training(self):
            if self.completed_steps == t.max_train_steps:
                if self.completed_steps % t.eval_interval:
                    self.eval_action_model({}, None)
                if self.completed_steps % t.save_interval and self.completed_steps != t.stop_after_steps:
                    self._save_checkpoint()
            super()._finalize_training()

    trainer = ManiSkillTrainer(cfg, model, loader, opt, schedule, acc)
    trainer.prepare_training()
    if trainer.state:
        restore_progress(acc.unwrap_model(trainer.model), trainer.state.offset)
    trainer.train()


if __name__ == "__main__":
    main()
