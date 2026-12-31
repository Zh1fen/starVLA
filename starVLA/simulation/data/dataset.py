"""LeRobot v3 示范的回合切分、动作标签和训练样本。"""
import json

import numpy as np

from ..policy import legacy, normalize
from ..policy.models import configure_framework, policy_spec
from .provenance import verify_export
from .video import read_view


def episode_split(bounds, horizon, fraction, seed, *, groups=None):
    """按源回合划分。独立来源等权抽样，无重复时复现原来的随机排列。"""
    if (len(bounds) < 2 or not 0 < fraction < 1 or type(horizon) is not int or horizon < 1
            or (groups is not None and len(groups) != len(bounds))):
        raise ValueError("独立验证需要至少两个回合、有效的验证比例和动作长度")
    labels = list(range(len(bounds))) if groups is None else groups
    families = list(dict.fromkeys(labels))
    if len(families) < 2:
        raise ValueError("独立验证需要至少两个不同的示范来源，不能将同源回合分到两侧")
    n = min(len(families)-1, max(1, round(fraction*len(families))))
    held = {families[i] for i in np.random.default_rng(seed).permutation(len(families))[:n]}
    train_ids, val_ids, train_rows, valid = [], [], [], []
    cursor = 0
    for i, (start, end) in enumerate(bounds):
        if start != cursor or end-start < horizon:
            raise ValueError(f"第 {i} 个回合不连续或无法组成完整动作块")
        cursor = end
        windows = range(start, end-horizon+1)
        if labels[i] in held:
            valid.append(i)
            val_ids.extend(windows)
        else:
            train_ids.extend(windows)
            train_rows.extend(range(start, end))
    return train_ids, val_ids, train_rows, valid


def source_groups(root, bounds):
    """单任务数据集按初态种子保守分组，派生副本同时校验不可变的来源标识。"""
    path = root / "meta/replay.jsonl"
    if not path.is_file():
        raise ValueError("缺少 meta/replay.jsonl，无法排除训练和验证同源，请重新导出")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != len(bounds):
        raise ValueError("回合来源与数据集的回合数不一致")
    seen, seeds = {}, []
    for i, ((a, b), row) in enumerate(zip(bounds, rows, strict=True)):
        seed = row.get("seed")
        if (row.get("episode") != i or row.get("verified") is not True or row.get("steps") != b-a
                or type(seed) is not int or seed < 0 or row.get("replay_success") is False
                or row.get("success") is False):
            raise ValueError(f"回合 {i} 的来源、验证状态、种子或长度错误")
        uid = row.get("source_uid")
        if uid is not None and (not isinstance(uid, str) or not uid or seen.setdefault(uid, seed) != seed):
            raise ValueError(f"回合 {i} 的来源标识与种子冲突")
        seeds.append(seed)
    return seeds


def check_rows(columns, bounds, fps):
    for i, (start, end) in enumerate(bounds):
        idx = np.arange(end-start)
        if (not np.array_equal(columns["index"][start:end], idx+start)
                or not np.array_equal(columns["frame_index"][start:end], idx)
                or not (columns["episode_index"][start:end] == i).all()
                or not np.allclose(columns["timestamp"][start:end], idx/fps, atol=1e-5, rtol=0)):
            raise ValueError(f"第 {i} 个回合的行索引、帧号或时间戳不匹配")


def stats(x):
    # 避免静态轴、近零旋转分量把传感器噪声放大。
    return {"mean": x.mean(axis=0, dtype=np.float64).tolist(),
            "std": x.std(axis=0, dtype=np.float64).clip(min=.01).tolist()}


def _check_controls(meta):
    """按 ManiSkill MultiAgent 的本体编号对齐控制模式，字典存储顺序不影响结果。"""
    robots = meta["robot_type"].split("+")
    actual = meta.get("actual_control")
    if isinstance(actual, dict):
        keys = [f"{uid}-{i}" for i, uid in enumerate(robots)]
        if set(actual) != set(keys):
            raise ValueError("actual_control 与各臂的本体编号不一致")
        modes = [actual[key] for key in keys]
    else:
        modes = [actual]
    if len(modes) != len(robots) or any(not isinstance(v, str) or not v.strip() for v in modes):
        raise ValueError("采集记录缺少有效的 actual_control")
    requested = meta.get("control")
    if requested is not None:
        if isinstance(requested, str):
            requested = [requested] * len(robots)
        if requested != modes and requested != actual:
            raise ValueError("指定的 control 与实际执行的 actual_control 不一致")


def check_dataset_layout(data, meta, fps):
    """所有本体先核对 LeRobot 与采集清单，仅已知本体再校验物理模型。"""
    from starVLA.simulation.robot.embodiment import check_guard_version, validate_layout
    from starVLA.simulation.robot.action import target_names

    features = data.meta.features
    if (not isinstance(meta.get("robot_type"), str) or not meta["robot_type"]
            or meta["robot_type"] != data.meta.info.get("robot_type")
            or not np.isfinite(fps) or fps <= 0 or fps != meta.get("control_hz")):
        raise ValueError("LeRobot 本体或控制频率与采集记录不一致")
    _check_controls(meta)
    for key in ("state_names", "action_names"):
        fields = meta.get(key)
        if (not isinstance(fields, list) or not fields or any(not isinstance(k, str) or not k for k in fields)
                or len(set(fields)) != len(fields)):
            raise ValueError(f"{key} 必须是非空且无重复的字段列表")
    spec = meta.get("robot_spec")
    check_guard_version(meta)
    if spec is not None:
        validate_layout(meta)

    def check_column(key, names, *, unnamed=False):
        feature = features.get(key, {})
        if (feature.get("dtype") != "float32" or tuple(feature.get("shape", ())) != (len(names),)
                or feature.get("fps", fps) != fps or (not unnamed and feature.get("names") != names)):
            raise ValueError(f"{key} 的类型、维度、频率或字段顺序不符，请重新导出示范")

    state, actions = meta["state_names"], meta["action_names"]
    if meta.get("observation") == "qpos":
        # 官方转换器写入按原顺序编号的列，并在转换阶段逐项核对原始 HDF5。
        qdim = meta.get("qdim")
        if type(qdim) is not int or not 0 < qdim <= len(state):
            raise ValueError("官方 qpos 示范的关节维度无效")
        check_column("observation.state", [f"joint_{i}" for i in range(qdim)])
        check_column("action", [f"action_{i}" for i in range(len(actions))])
        return

    check_column("observation.state", state)
    check_column("action", actions)
    keys = ("observation.current_state", "observation.camera_state")
    # 早期已验证本体的两列辅助状态同时无名。外接本体不得通过猜测顺序训练。
    unnamed = spec is not None and all(features.get(k, {}).get("names") is None for k in keys)
    for key in keys:
        check_column(key, state, unnamed=unnamed)
    if "controller.target" in features:
        if spec is None:
            raise ValueError("controller.target 缺少对应的本体描述")
        check_column("controller.target", target_names(spec))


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


def window_stats(codec, targets, anchors, starts, horizon, *, limits=False):
    """用完整训练窗口估计标签分布，避免跨回合或把验证窗口计入。"""
    count = 0
    total = squares = np.zeros(codec.dim)
    low, high = np.full(codec.dim, np.inf), np.full(codec.dim, -np.inf)
    for offset in range(0, len(starts), 256):
        ids = np.asarray(starts[offset:offset+256])
        windows = targets[ids[:, None]+np.arange(horizon)]
        labels = codec.encode(windows, anchors[ids]).reshape(-1, codec.dim)
        if limits:
            low = np.minimum(low, labels.min(axis=0))
            high = np.maximum(high, labels.max(axis=0))
            continue
        total = total + labels.sum(axis=0)
        squares = squares + np.square(labels).sum(axis=0)
        count += len(labels)
    if limits:
        return range_stats(low, high)
    mean = total/count
    return {"mean": mean.tolist(), "std": np.sqrt(np.maximum(squares/count-mean**2, .01**2)).tolist()}


def range_stats(low, high):
    """扩散模型将去噪样本限制在 [-1,1]，用训练集范围做可逆缩放。"""
    return dict(mean=((high+low)/2).tolist(), std=np.maximum((high-low)/2, .01).tolist())


class Demonstrations:
    """密集列按行存储，图像按缓存预算读取。下标是动作窗口起始行。"""

    def __init__(self, root, cfg):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        data = LeRobotDataset(repo_id=f"local/{root.name}", root=root, video_backend="pyav")
        f, d = cfg.framework, cfg.datasets.vla_data
        diffusion = configure_framework(f) == "DiffusionPolicy"
        self.horizon = f.chunk_size
        bounds = [(ep["dataset_from_index"], ep["dataset_to_index"]) for ep in data.meta.episodes]
        if not bounds or bounds[-1][1] != len(data):
            raise ValueError("回合范围与实际数据行数不符")
        groups = source_groups(root, bounds)
        self.train, self.val, rows, valid = episode_split(
            bounds, self.horizon, d.validation_fraction, cfg.seed, groups=groups)
        self.window_mask = np.zeros(len(data), dtype=bool)
        self.window_mask[self.train] = self.window_mask[self.val] = True
        d.validation_episodes = valid
        d.split = dict(by="seed", groups=len(set(groups)), validation_seeds=sorted({groups[i] for i in valid}))
        if d.alignment not in ("aligned", "latest"):
            raise ValueError("alignment 只能为 aligned 或 latest")
        budget = d.get("video_cache_mb", 512)
        if type(budget) is not int or budget <= 0:
            raise ValueError("video_cache_mb 必须为正整数")
        d.video_cache_mb = budget
        d.root = str(root)
        d.fps = data.meta.fps
        d.frames = len(data)
        meta = root/"meta"/"starvla.json"
        if not meta.is_file():
            raise ValueError("缺少 meta/starvla.json，请从原生轨迹重新导出 LeRobot 数据集")
        simulation = json.loads(meta.read_text())
        check_dataset_layout(data, simulation, d.fps)
        d.simulation = simulation
        expected = {k: f[k] for k in ("image_keys", "image_size", "state_dim", "action_dim") if k in f}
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
        cameras = simulation.get("cameras")
        if not isinstance(cameras, dict) or not cameras or simulation.get("size", h) != h:
            raise ValueError("示范相机或图像尺寸与仿真配置不一致")
        if d.simulation.get("observation") == "qpos":
            if d.alignment != "latest" or legacy.action_representation(d) != "native" or d.get("initial_red_view"):
                raise ValueError("官方格式只有同步 qpos 和原生动作，其他配方请使用 StarVLA 格式")
            if (set(f.image_keys) != set(simulation.get("native_cameras", ()))
                    or set(f.image_keys) != set(cameras.values()) or len(f.image_keys) != len(cameras)):
                raise ValueError("官方格式的传感器与环境不符")
            key = "observation.state"
        else:
            if list(cameras) != list(f.image_keys):
                raise ValueError("示范图像顺序与仿真相机布局不一致")
            key = "observation.camera_state" if d.alignment == "aligned" else "observation.current_state"
        if key not in data.meta.features:
            raise ValueError(f"缺少 {key}，请重新导出当前格式的示范")
        fields = [key, "action", "episode_index", "timestamp", "frame_index", "index"]
        if "action" in d:
            for field in ("observation.current_state", "controller.target", "observation.gripper_width"):
                if field not in fields and field in data.meta.features:
                    fields.append(field)
        if "data_version" not in simulation:
            if "control_tick" in data.meta.features or "observation.frame_id" in data.meta.features:
                raise ValueError("含控制步或帧号的示范缺少 data_version，请重新导出")
            import warnings
            warnings.warn("旧版示范没有 data_version，无法校验来源摘要及帧级时序。建议从原始轨迹重新导出。",
                          UserWarning, stacklevel=2)
        elif simulation.get("observation") != "qpos":
            for field in ("observation.state", "observation.camera_state", "observation.current_state",
                          "observation.frame_id", "control_tick", "observation.camera_tick",
                          "observation.state_tick", "timing"):
                if field not in fields:
                    fields.append(field)
        columns = data.hf_dataset.select_columns(fields).with_format("numpy")[:]
        check_rows(columns, bounds, d.fps)
        verify_export(root, simulation, columns, bounds)
        x, a = columns[key], columns["action"]
        if x.shape != (len(data), f.state_dim) or a.shape != (len(data), f.action_dim):
            raise ValueError("实际状态或动作数组与 LeRobot 特征维度不一致")
        if not np.isfinite(x).all() or not np.isfinite(a).all():
            raise ValueError("数据集中存在非有限值")
        mode = legacy.action_representation(d)
        if diffusion and (mode != "native" or d.get("initial_red_view") or d.get("time_periods")):
            raise ValueError("扩散策略仅支持原生或版本化物理动作，不接受历史 Panda 输入和标签")
        self.codec = None
        if "action" in d:
            self.codec, a = physical_targets(data, cfg, columns, bounds, x)
        elif mode != "native":
            a = legacy.training_targets(data, d, x, a)
        self.anchors = x if self.codec else (legacy.tcp_anchor(x) if mode == "relative" else None)
        per_view = budget*1024**2 // len(f.image_keys)
        self.images = [read_view(data, "observation.images."+k, h, per_view) for k in f.image_keys]
        aux = legacy.ObservationFeatures(d, f.image_keys)
        if aux.view and (not aux.periods or mode == "native"):
            raise ValueError("首帧红色参照需要时间编码和旧版末端目标")
        x = aux.training(x, self.images, bounds, columns["episode_index"])
        f.state_dim = x.shape[1]
        for key, value in expected.items():
            if f[key] != value:
                raise ValueError(f"模型显式配置的 {key} 与示范不匹配")
        action_stats = stats(a[rows])
        if self.codec:
            action_stats = window_stats(self.codec, a, self.anchors, self.train, self.horizon, limits=diffusion)
        elif diffusion:
            action_stats = range_stats(a[rows].min(axis=0), a[rows].max(axis=0))
        elif self.anchors is not None:
            # 平移依赖窗口起点。只在训练窗口估计其统计量，其余四维保持原配方。
            starts = np.asarray(self.train)
            indices = starts[:, None] + np.arange(self.horizon)
            xyz = legacy.relative_tcp_chunk(a[indices, :3], self.anchors[starts])
            position_stats = stats(xyz.reshape(-1, 3))
            for k in ("mean", "std"):
                action_stats[k][:3] = position_stats[k]
        d.stats = dict(state=stats(x[rows]), action=action_stats)
        d.policy_spec = policy_spec(f, d)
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
        if not 0 <= i <= len(self)-self.horizon or not self.window_mask[i]:
            raise IndexError(f"动作窗口 {i} 越界或跨回合")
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
