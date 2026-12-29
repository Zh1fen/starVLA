"""读取 ManiSkill 的 LeRobot v3 示范，使用 StarVLA VLATrainer 训练 ACT。"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from examples.simBenchmarks.ManiSkill.configs import CONFIG_DIR, config_path
from starVLA.simulation.policy import legacy, normalize


def episode_split(bounds, horizon, fraction, seed):
    if len(bounds) < 2 or not 0 < fraction < 1 or horizon < 1:
        raise ValueError("独立验证需要至少两个回合、有效的验证比例和动作长度")
    n = min(len(bounds)-1, max(1, round(fraction*len(bounds))))
    valid = sorted(np.random.default_rng(seed).permutation(len(bounds))[:n].tolist())
    train_ids, val_ids, train_rows = [], [], []
    for i, (start, end) in enumerate(bounds):
        if end-start < horizon:
            raise ValueError(f"第 {i} 个回合无法组成完整动作块")
        windows = range(start, end-horizon+1)
        if i in valid:
            val_ids.extend(windows)
        else:
            train_ids.extend(windows)
            train_rows.extend(range(start, end))
    return train_ids, val_ids, train_rows, valid


def stats(x):
    # 避免静态轴、近零旋转分量把传感器噪声放大。
    return {"mean": x.mean(axis=0, dtype=np.float64).tolist(),
            "std": x.std(axis=0, dtype=np.float64).clip(min=.01).tolist()}


def read_view(data, key, size):
    """按本地 LeRobot v3 的分片顺序解码一次，检查各回合起点和视频帧数。"""
    import av

    images = np.empty((len(data), size, size, 3), dtype=np.uint8)
    parts = {}
    for i in range(data.meta.total_episodes):
        ep = data.meta.episodes[i]
        path = data.root / data.meta.get_video_file_path(i, key)
        offset = round(ep[f"videos/{key}/from_timestamp"] * data.meta.fps)
        start = ep["dataset_from_index"]
        if path not in parts:
            parts[path] = [start, start]
        if parts[path][1] != start or start - parts[path][0] != offset:
            raise ValueError(f"视频与动作行错位 {key} episode={i}")
        parts[path][1] = ep["dataset_to_index"]
    for path, (start, end) in parts.items():
        with av.open(str(path)) as stream:
            stream.streams.video[0].thread_count = 2
            for j, frame in zip(range(start, end), stream.decode(video=0), strict=True):
                images[j] = frame.to_ndarray(format="rgb24")
    return images


def check_dataset_layout(data, meta, fps):
    """新导出每个状态列都有名称。仅兼容本体和控制器布局已验证的旧无名列。"""
    from starVLA.simulation.robot.embodiment import check_guard_version, validate_layout
    from starVLA.simulation.robot.action import target_names

    validate_layout(meta)
    check_guard_version(meta)
    features = data.meta.features
    expected = meta["state_names"]
    if (meta["robot_type"] != data.meta.info["robot_type"] or fps != meta["control_hz"]
            or expected != features["observation.state"].get("names")
            or meta["action_names"] != features["action"].get("names")):
        raise ValueError("LeRobot 中的本体、频率或字段顺序与记录不一致")
    keys = ("observation.current_state", "observation.camera_state")
    if any(key not in features for key in keys):
        raise ValueError("完整状态示范需要控制时和相机曝光时两列状态")
    unnamed = all(features[key].get("names") is None for key in keys)
    for key in keys:
        feature = features[key]
        shape = tuple(feature.get("shape", (len(expected),)))
        if shape != (len(expected),) or (not unnamed and feature.get("names") != expected):
            raise ValueError(f"{key} 与本体状态顺序或维度不一致")
    if ("controller.target" in features
            and features["controller.target"].get("names") != target_names(meta["robot_spec"])):
        raise ValueError("controller.target 顺序与本体或末端目标不一致")


def physical_targets(data, cfg, columns, bounds, anchors):
    """只接受含控制时实测状态的单臂完整示范，按回合恢复目标，按请求窗口编码。"""
    from dataclasses import asdict

    from omegaconf import OmegaConf

    from starVLA.simulation.robot.action import ActionCodec, ActionFormat, native_targets

    d = cfg.datasets.vla_data
    if (not d.get("simulation") or d.simulation.get("observation") == "qpos"
            or "observation.current_state" not in columns):
        raise ValueError("动作转换需要 StarVLA 完整状态和控制器元数据")
    if any(d.get(k) for k in ("initial_red_view", "anchor_noise_mm", "tcp_targets", "action_representation")):
        raise ValueError("版本化动作不能混用旧版 TCP 标签、参照或原点扰动")
    meta = OmegaConf.to_container(d.simulation, resolve=True)
    spec = meta.get("robot_spec")
    if not spec:
        raise ValueError("示范缺少本体描述，请用当前版本从原生轨迹 --replay 并 --collect 后训练")
    check_dataset_layout(data, meta, d.fps)
    fmt = ActionFormat(**d.action)
    d.action = asdict(fmt)
    codec = ActionCodec(spec, fmt)
    cfg.framework.action_dim = codec.dim
    measured = columns["observation.current_state"]
    if anchors.shape != measured.shape:
        raise ValueError("请求状态与控制时状态的形状不同")
    targets = []
    for start, end in bounds:
        x = measured[start:end]
        values = native_targets(spec, x, columns["action"][start:end])
        if "controller.target" in columns:
            recorded = columns["controller.target"][start:end]
            if recorded.shape != values.shape or not np.allclose(values, recorded, atol=2e-6, rtol=0):
                raise ValueError(f"回合 {len(targets)} 的 controller.target 与原始指令不一致")
        if "observation.gripper_width" in columns:
            r = codec.robot
            width = r.opening(x[:, r.dof:r.qdim])
            recorded = columns["observation.gripper_width"][start:end].reshape(-1)
            if recorded.shape != width.shape or not np.allclose(width, recorded, atol=1e-6, rtol=0):
                raise ValueError(f"回合 {len(targets)} 的夹爪开度与实测双指位置不一致")
        try:
            targets.append(codec.convert(values, x))
        except ValueError as exc:
            raise ValueError(f"回合 {len(targets)} 的动作转换失败，{exc}") from exc
    return codec, np.concatenate(targets)


def window_stats(codec, targets, anchors, starts, horizon):
    """用完整训练窗口估计标签分布，避免跨回合或把验证窗口计入。"""
    count = 0
    total = squares = np.zeros(codec.dim)
    for offset in range(0, len(starts), 256):
        ids = np.asarray(starts[offset:offset+256])
        windows = targets[ids[:, None]+np.arange(horizon)]
        labels = codec.encode(windows, anchors[ids]).reshape(-1, codec.dim)
        total = total + labels.sum(axis=0)
        squares = squares + np.square(labels).sum(axis=0)
        count += len(labels)
    mean = total/count
    return {"mean": mean.tolist(), "std": np.sqrt(np.maximum(squares/count-mean**2, .01**2)).tolist()}


class Demonstrations:
    """针对单机小数据集，按回合切分后只在训练行上估计统计量。"""

    def __init__(self, root, cfg):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        data = LeRobotDataset(repo_id=f"local/{root.name}", root=root, video_backend="pyav")
        f, d = cfg.framework, cfg.datasets.vla_data
        self.horizon = f.chunk_size
        bounds = [(ep["dataset_from_index"], ep["dataset_to_index"]) for ep in data.meta.episodes]
        self.train, self.val, rows, valid = episode_split(bounds, self.horizon, d.validation_fraction, cfg.seed)
        d.validation_episodes = valid
        d.root = str(root)
        d.fps = data.meta.fps
        d.frames = len(data)
        f.action_dim = data.meta.features["action"]["shape"][0]
        f.state_dim = data.meta.features["observation.state"]["shape"][0]
        f.image_keys = [k.split(".", 2)[2] for k in data.meta.features if k.startswith("observation.images.")]
        shapes = {tuple(data.meta.features["observation.images."+k]["shape"]) for k in f.image_keys}
        if len(shapes) != 1:
            raise ValueError("需要至少一路 RGB，所有相机尺寸必须一致")
        h, w, channels = shapes.pop()
        if h != w or channels != 3:
            raise ValueError("示范解码器要求方形 RGB 图像")
        f.image_size = [h, w]
        meta = root/"meta"/"starvla.json"
        if not meta.is_file():
            raise ValueError("缺少 meta/starvla.json，请从原生轨迹重新导出 LeRobot 数据集")
        simulation = json.loads(meta.read_text())
        d.simulation = simulation
        if d.simulation.get("observation") == "qpos":
            if d.alignment != "latest" or legacy.action_representation(d) != "native" or d.get("initial_red_view"):
                raise ValueError("官方格式只有同步 qpos 和原生动作，其他配方请使用 StarVLA 格式")
            if f.state_dim != d.simulation.qdim or set(f.image_keys) != set(d.simulation.native_cameras):
                raise ValueError("官方格式的本体维度或传感器与环境不符")
        elif "action" not in d and "robot_spec" in d.simulation:
            check_dataset_layout(data, simulation, d.fps)
        key = "observation.camera_state" if d.alignment == "aligned" else "observation.current_state"
        if d.simulation.get("observation") == "qpos":
            key = "observation.state"
        elif list(d.simulation.cameras) != list(f.image_keys):
            raise ValueError("示范图像顺序与仿真相机布局不一致")
        if key not in data.meta.features:
            raise ValueError(f"缺少 {key}，请重新导出当前格式的示范")
        fields = [key, "action", "episode_index"]
        if "action" in d:
            for field in ("observation.current_state", "controller.target", "observation.gripper_width"):
                if field not in fields and field in data.meta.features:
                    fields.append(field)
        columns = data.hf_dataset.select_columns(fields).with_format("numpy")[:]
        for i, (start, end) in enumerate(bounds):
            if not (columns["episode_index"][start:end] == i).all():
                raise ValueError(f"第 {i} 个回合的行索引不匹配")
        x, a = columns[key], columns["action"]
        if not np.isfinite(x).all() or not np.isfinite(a).all():
            raise ValueError("数据集中存在非有限值")
        mode = legacy.action_representation(d)
        self.codec = None
        if "action" in d:
            self.codec, a = physical_targets(data, cfg, columns, bounds, x)
        elif mode != "native":
            a = legacy.training_targets(data, d, x, a)
        self.anchors = x if self.codec else (legacy.tcp_anchor(x) if mode == "relative" else None)
        self.images = [read_view(data, "observation.images."+k, f.image_size[0]) for k in f.image_keys]
        aux = legacy.ObservationFeatures(d, f.image_keys)
        if aux.view and (not aux.periods or mode == "native"):
            raise ValueError("首帧红色参照需要时间编码和旧版末端目标")
        x = aux.training(x, self.images, bounds, columns["episode_index"])
        f.state_dim = x.shape[1]
        action_stats = stats(a[rows])
        if self.codec:
            action_stats = window_stats(self.codec, a, self.anchors, self.train, self.horizon)
        elif self.anchors is not None:
            # 平移依赖窗口起点。只在训练窗口估计其统计量，其余四维保持原配方。
            starts = np.asarray(self.train)
            indices = starts[:, None] + np.arange(self.horizon)
            xyz = legacy.relative_tcp_chunk(a[indices, :3], self.anchors[starts])
            position_stats = stats(xyz.reshape(-1, 3))
            for k in ("mean", "std"):
                action_stats[k][:3] = position_stats[k]
        d.stats = dict(state=stats(x[rows]), action=action_stats)
        self.states = normalize(x, d.stats.state)
        # 扰动仅用于训练窗口。推理、验证和归一化统计均使用原始本体读数。
        self.noise = float(d.get("anchor_noise_mm", 0)) * .001
        if not np.isfinite(self.noise) or self.noise < 0:
            raise ValueError("原点扰动标准差须为非负有限数")
        if self.noise:
            if self.anchors is None or d.get("initial_red_view"):
                raise ValueError("原点扰动只支持带 TCP 本体状态的相对动作")
            self.train_mask = np.zeros(len(x), dtype=bool)
            self.train_mask[self.train] = True
            self.state_scale = legacy.tcp_anchor(np.asarray(d.stats.state.std, dtype=np.float32))
            self.action_scale = np.asarray(action_stats["std"][:3], dtype=np.float32)
        self.action_stats = action_stats
        self.actions = a if self.anchors is not None else normalize(a, action_stats)
        print(f"训练窗口 {len(self.train)}，验证窗口 {len(self.val)}，独立验证回合 {valid}", flush=True)

    def __getitem__(self, i):
        chunk = self.actions[i:i+self.horizon]
        if getattr(self, "codec", None):
            labels = self.codec.encode(chunk, self.anchors[i]).astype(np.float32)
            chunk = normalize(labels, self.action_stats)
        elif self.anchors is not None:
            chunk = normalize(legacy.relative_tcp_chunk(chunk, self.anchors[i]), self.action_stats)
        state = self.states[i]
        if self.noise and self.train_mask[i]:
            offset = np.random.normal(0, self.noise, size=3).astype(np.float32)
            state, chunk = legacy.perturb_anchor(state, chunk, offset, self.state_scale, self.action_scale)
        return dict(image=[cam[i] for cam in self.images], state=state, action=chunk)

    def __len__(self):
        return len(self.states)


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

    from starVLA.model.framework.VM4A.ACT import ACT
    from starVLA.training.train_starvla import VLATrainer, build_accelerator, setup_optimizer_and_scheduler, wrap_config

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=config_path, default=CONFIG_DIR / "act.yaml")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    for key in ("steps", "batch-size", "workers", "horizon", "seed", "eval-interval", "save-interval"):
        parser.add_argument("--"+key, type=int)
    parser.add_argument("--alignment", choices=["latest", "aligned"])
    parser.add_argument("--lr", type=float)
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
    try:
        select_actions(d, space=args.action_space, representation=args.action_representation, legacy_tcp=args.legacy_tcp)
    except ValueError as exc:
        parser.error(str(exc))
    for target, key, value in (
        (t, "max_train_steps", args.steps), (d, "per_device_batch_size", args.batch_size),
        (d, "workers", args.workers), (d, "alignment", args.alignment),
        (cfg, "seed", args.seed), (cfg.framework, "chunk_size", args.horizon),
        (t, "eval_interval", args.eval_interval), (t, "save_interval", args.save_interval),
        (t.learning_rate, "base", args.lr),
        (d, "initial_red_view", args.initial_red_view), (d, "anchor_noise_mm", args.anchor_noise_mm),
        (d, "time_periods", args.time_periods),
    ):
        if value is not None:
            target[key] = value
    if min(t.max_train_steps, d.per_device_batch_size, t.eval_interval, t.save_interval, t.learning_rate.base) <= 0:
        parser.error("训练轮次、验证/保存间隔、学习率和批量必须为正")
    t.num_warmup_steps = min(t.num_warmup_steps, t.max_train_steps//10)
    os.environ["WANDB_MODE"] = "disabled"
    acc = build_accelerator(cfg)
    if acc.num_processes != 1:
        raise ValueError("此示例仅支持单卡")
    if args.resume and not (args.output/"config.yaml").is_file():
        parser.error("无法找到要恢复的实验配置")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    (args.output/"checkpoints").mkdir(exist_ok=True)
    set_seed(cfg.seed)
    data = Demonstrations(args.dataset, cfg)
    loader = DataLoader(Subset(data, data.train), batch_size=d.per_device_batch_size,
                        num_workers=d.workers, collate_fn=list)
    validation = DataLoader(Subset(data, data.val), batch_size=d.per_device_batch_size,
                            generator=torch.Generator(), collate_fn=list)
    model = ACT(cfg)
    cfg = wrap_config(cfg)
    opt, schedule = setup_optimizer_and_scheduler(model, cfg)

    class ManiSkillTrainer(VLATrainer):
        """复用官方更新与续训逻辑，在留出回合上按推理模式验证。"""

        @torch.no_grad()
        def eval_action_model(self, metrics, batch_vla):
            net = self.accelerator.unwrap_model(self.model)
            net.eval()
            error, count = 0., 0
            try:
                for examples in validation:
                    pred = net.predict_action(examples)["normalized_actions"]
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
    trainer.train()


if __name__ == "__main__":
    main()
