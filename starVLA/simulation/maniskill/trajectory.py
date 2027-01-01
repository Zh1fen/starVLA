"""统一读取 ManiSkill HDF5 + JSON 和历史 StarVLA NPZ。只在回合开始时恢复场景。"""
import json
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import maniskill as ms
from ..data.provenance import action_id, lineage, load_origins, write_origins
from ..settings import mark_sources


def _seed(episode):
    reset = episode.get("reset_kwargs") or {}
    seed = episode.get("episode_seed", reset.get("seed"))
    given = reset.get("seed", seed)
    if isinstance(given, list) and len(given) == 1:
        given = given[0]
    if isinstance(seed, list) and len(seed) == 1:
        seed = seed[0]
    if type(seed) is not int or seed < 0 or given != seed:
        raise ValueError("轨迹的 episode_seed 与 reset_kwargs 不一致或无效")
    return seed


def _actions(raw, space, steps):
    import gymnasium as gym

    if hasattr(raw, "keys"):
        if not isinstance(space, gym.spaces.Dict) or set(raw) != set(space.spaces):
            raise ValueError("多臂动作键与环境不匹配")
        raw = np.concatenate([np.asarray(raw[k]) for k in space.spaces], axis=1)
    actions = np.asarray(raw, dtype=np.float32)
    box = gym.spaces.flatten_space(space)
    if (not steps or actions.shape != (steps, *box.shape) or not np.isfinite(actions).all()
            or (actions < box.low).any() or (actions > box.high).any()):
        raise ValueError(f"轨迹动作长度、维度、有限性或控制范围不符，期望 {steps} × {box.shape}")
    return actions


def _snapshot(group, index):
    return {k: _snapshot(v, index) if hasattr(v, "keys") else v[index] for k, v in group.items()}


def _check(actual, expected, label, tolerance):
    if not np.isfinite(expected).all() or not np.isfinite(actual).all() or actual.shape != expected.shape:
        raise ValueError(f"{label} 维度不符或存在非有限值")
    delta = float(np.abs(actual - expected).max(initial=0))
    if delta > tolerance:
        raise ValueError(f"{label} 最大偏差 {delta:g} 超出 {tolerance:g}")
    return delta


@dataclass
class Episode:
    seed: int
    actions: np.ndarray
    options: dict | None = None
    initial: np.ndarray | None = None
    states: object = None
    qpos: object = None

    def reset(self, env):
        import torch

        env.reset(seed=self.seed, options=deepcopy(self.options))
        if self.initial is not None:
            current = env.get_state().cpu().numpy()
            if not np.array_equal(self.initial, current):
                env.set_state(torch.from_numpy(self.initial.copy()))
                _check(env.get_state().cpu().numpy(), self.initial, "初始场景", 1e-5)
        elif self.states is not None:
            initial = _snapshot(self.states, 0)
            # 仅当随机种子未恢复初态时调用 set_state_dict，保留正常重置的接触状态。
            now = env.get_state_dict()
            if any(not np.allclose(now[key][name].cpu().numpy().reshape(-1), value.reshape(-1),
                                   atol=1e-6, rtol=0)
                   for key in ("actors", "articulations") for name, value in initial.get(key, {}).items()):
                env.set_state_dict(initial)
                now = env.get_state_dict()
                for key in ("actors", "articulations"):
                    for name, value in initial.get(key, {}).items():
                        _check(now[key][name].cpu().numpy().reshape(-1), value.reshape(-1), name, 1e-5)

    def controller(self, horizon):
        def play(obs):
            steps = obs["step"] + np.arange(horizon)
            return self.actions[np.minimum(steps, len(self.actions) - 1)]
        return play

    def check(self, env, frames, cfg):
        """以实际执行值核验，不把录制的物体位置交给策略。"""
        _check(np.stack([a for _, a in frames]), self.actions, "执行动作", 0)
        joints = np.stack([obs["current_state"] for obs, _ in frames] + [ms.state(env)])[:, :cfg["qdim"]]
        result = {}
        if self.states is not None:
            qpos = []
            for agent in ms.agents(env):
                robot = agent.robot
                # ManiSkill 的 articulation 状态前 13 项是基座位姿和速度。
                qpos.append(self.states["articulations"][robot.name][:, 13:13 + robot.get_qpos().shape[-1]])
            self.qpos = np.concatenate(qpos, axis=1)
            current = env.get_state_dict()
            errors = []
            for name, poses in self.states.get("actors", {}).items():
                actual = current["actors"][name].cpu().numpy().reshape(-1)[:3]
                errors.append(_check(actual, poses[-1, :3], f"{name} 末帧位置", 1e-3))
            result["actor_max_error_m"] = max(errors, default=0.)
        if self.qpos is not None:
            result["joint_max_error"] = _check(joints, np.asarray(self.qpos), "关节位置", 1e-3)
        return result


class Trajectories:
    """只读取清单和选中的回合。HDF5 输入不依赖本项目的 record.json。"""

    def __init__(self, path, start=0, count=None, *, _staging=False):
        path = Path(path)
        if path.is_dir():
            path = path / "trajectory.h5"
        if path.suffix == ".json":
            path = path.with_suffix(".h5")
        self.path = path
        if (path.name == "trajectory.h5" or path.suffix == ".npz") and (path.parent/".recording").exists():
            raise ValueError("原生录制尚未提交，请检查采集日志")
        self.native = path.suffix in (".h5", ".hdf5")
        self.recorded = {}
        source_ids = None
        if self.native:
            manifest = json.loads(path.with_suffix(".json").read_text())
            self.env_info = manifest["env_info"]
            self.source_type = manifest.get("source_type")
            self.source_desc = manifest.get("source_desc")
            rows = manifest["episodes"]
            settings = path.parent / "record.json"
            if path.name == "trajectory.h5" and settings.is_file():
                record = json.loads(settings.read_text())
                self.recorded = record["cfg"]
                if record.get("data_version") == 1 and not _staging and not (path.parent/"sources.jsonl").is_file():
                    raise ValueError("版本 1 的原生轨迹缺少 sources.jsonl，无法核对来源")
                source_ids = record.get("source_ids")
                if record.get("saved", len(rows)) != len(rows):
                    raise ValueError("采集数量与原生清单不符")
                if "counts" in record and int(np.sum(record["counts"])) != len(rows):
                    raise ValueError("采集数量与轨迹清单不符")
                if self.recorded["env_id"] != self.env_info["env_id"]:
                    raise ValueError("record.json 与原生任务不一致")
        elif path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as item:
                self.recorded = json.loads(str(item["settings"]))
                env_id = self.recorded["env_id"]
                seed, actions = item["seed"].item(), item["actions"]
                rows = [dict(episode_id=0, episode_seed=seed, elapsed_steps=len(actions))]
                self.env_info = dict(env_id=env_id)
                self.source_type, self.source_desc = "legacy_npz", "StarVLA NPZ"
                provenance = {"source_type", "source_episode", "source_uid"}
                if provenance.intersection(item.files):
                    if not provenance.issubset(item.files):
                        raise ValueError("NPZ 来源字段不完整")
                    kind = item["source_type"].item()
                    uid = action_id(env_id, seed, self.recorded.get("actual_control"), actions)
                    if not isinstance(kind, str) or not kind.strip() or item["source_uid"].item() != uid:
                        raise ValueError("NPZ 来源与原始动作不符")
                    self.source_type = kind
                    source_ids = [item["source_episode"].item()]
        else:
            raise ValueError("回放需要 ManiSkill .h5 + .json、采集目录或历史 .npz")
        if start < 0 or start >= len(rows) or (count is not None and (count < 1 or start + count > len(rows))):
            raise ValueError(f"轨迹选择超出范围，共 {len(rows)} 条")
        ids = [row["episode_id"] for row in rows]
        if any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("无效或重复的 episode_id")
        if source_ids is None:
            source_ids = ids
        if (len(source_ids) != len(ids) or any(type(i) is not int or i < 0 for i in source_ids)
                or len(set(source_ids)) != len(source_ids)):
            raise ValueError("原始回合映射不完整或重复")
        self.source_ids = dict(zip(ids, source_ids, strict=True))
        for row in rows:
            seed = row["episode_seed"] = _seed(row)
            row["reset_kwargs"] = dict(row.get("reset_kwargs") or {}, seed=seed)

        self.origins = load_origins(path, rows)
        self.rows = rows[start:] if count is None else rows[start:start + count]

    def settings(self):
        """动作和物理参数跟随原始轨迹，渲染设备与插件由运行方指定。"""
        cfg = dict(self.recorded)
        for key in ("modules", "policy", "render_device", "checkpoint", "dataset", "replay",
                    "teleop_port", "teleop_input", "attempts", "per_cell", "fixed_steps", "reset_options",
                    "inference_hz", "action_hz", "timing_sources", "action_spec", "scheduler",
                    "operation", "config_sources", "model_name", "observation_source", "timing_origin",
                    "config_file", "config_overrides", "runtime_versions", "parallel", "select_from", "data_version",
                    "sampling_seed", "origin_digest", "benchmark", "strategy", "cadence", "blend_steps",
                    "latency_ms", "jitter_ms"):
            cfg.pop(key, None)
        if self.native and not self.recorded:
            kwargs = dict(self.env_info.get("env_kwargs") or {})
            sim = dict(kwargs.pop("sim_config", {}) or {})
            sensors = dict(kwargs.pop("sensor_configs", {}) or {})
            for name in ("sim_backend", "render_backend", "num_envs", "obs_mode", "render_mode",
                         "reward_mode", "shader_dir", "viewer_camera_configs", "human_render_camera_configs"):
                kwargs.pop(name, None)
            robot = kwargs.pop("robot_uids", None)
            control = self.rows[0].get("control_mode", kwargs.get("control_mode"))
            native_control = kwargs.pop("control_mode", None)
            if isinstance(control, dict):
                control = native_control
            cfg.update(robot=robot, control=control)
            # 部分任务的默认频率不同，清单缺省时让任务自己选择，再从实际环境读取。
            cfg["native_rates"] = []
            for key, field in (("physics_hz", "sim_freq"), ("control_hz", "control_freq")):
                if field in sim:
                    cfg[key] = sim.pop(field)
                else:
                    cfg["native_rates"].append(key)
            if sim:
                kwargs["sim_config"] = sim
            sensors.pop("width", None)
            sensors.pop("height", None)
            if sensors:
                kwargs["sensor_configs"] = sensors
            cfg["env_kwargs"] = kwargs
            cfg["camera_hz"] = min(cfg.get("control_hz", 20), 20)
        cfg.update(env_id=self.env_info["env_id"], seed=self.rows[0]["episode_seed"],
                   episodes=len(self.rows), steps=max(row["elapsed_steps"] for row in self.rows),
                   refresh=1, delay_ms=0, mode="step", stop_on_done=False, policy="replay")
        return cfg

    @contextmanager
    def open(self):
        if self.native:
            import h5py
            with h5py.File(self.path, "r") as data:
                yield data
        else:
            with np.load(self.path, allow_pickle=False) as data:
                yield data

    def read(self, data, row, env, require_success=False):
        steps, seed = row["elapsed_steps"], row["episode_seed"]
        if not self.native:
            return Episode(seed, _actions(data["actions"], env.single_action_space, steps),
                           options=self.recorded.get("reset_options"), initial=data["initial"])
        group = data[f"traj_{row['episode_id']}"]
        if row["control_mode"] != env.agent.control_mode:
            raise ValueError(f"示范控制器 {row['control_mode']} 与当前环境 {env.agent.control_mode} 不符")
        if require_success and (row.get("success") is False or ("success" in group and not group["success"][-1])):
            raise ValueError(f"轨迹 {row['episode_id']} 标记为失败，不能写入训练集")
        if row["episode_id"] in self.origins:
            lineage(self, row, group["actions"])
        actions = _actions(group["actions"], env.single_action_space, steps)
        return Episode(seed, actions, row["reset_kwargs"].get("options"),
                       states=group.get("env_states"), qpos=group.get("obs/agent/qpos"))


def merge_native(paths, out, *, allow_single=False):
    """在官方合并器写入前校验接口；合并后用新编号索引每条原始记录。"""
    from mani_skill.trajectory.merge_trajectory import merge_trajectories

    from ..recorder import output_directory

    archives = [Trajectories(p) for p in paths]
    inputs = [a.path for a in archives]
    if len(inputs) < (1 if allow_single else 2) or any(p.suffix != ".h5" for p in inputs):
        raise ValueError("合并需要至少两组 .h5 + .json 文件")
    if len({(p.stat().st_dev, p.stat().st_ino) for p in inputs}) != len(inputs):
        raise ValueError("不能重复合并同一份轨迹")
    first = archives[0]
    control = first.rows[0]["control_mode"]

    def action_layout(group, steps):
        if hasattr(group, "keys"):
            return {key: action_layout(value, steps) for key, value in group.items()}
        if (len(group.shape) != 2 or not steps or group.shape[0] != steps or not group.shape[1]
                or not np.isfinite(group[:]).all()):
            raise ValueError("合并前检查到原始动作长度、维度或取值有误")
        return group.shape[1]

    layout = None
    origins = []
    for archive in archives:
        if archive.env_info != first.env_info or any(row["control_mode"] != control for row in archive.rows):
            raise ValueError("合并要求同一任务、场景配置、机器人、控制器和观测格式")
        for field in ("robot_spec", "ik_guard_version"):
            if (field in first.recorded) != (field in archive.recorded):
                raise ValueError(f"合并的轨迹 {field} 不一致")
        if archive.recorded and first.recorded:
            ms.check_interface(first.recorded, archive.recorded)
            if first.recorded.get("instruction") != archive.recorded.get("instruction"):
                raise ValueError("任务指令不一致，不能合并")
        with archive.open() as data:
            for row in archive.rows:
                idx = row["episode_id"]
                if f"traj_{idx}/actions" not in data:
                    raise ValueError(f"缺少轨迹 {archive.path} / traj_{idx} 的动作")
                group = data[f"traj_{idx}"]
                if row.get("success") is False or ("success" in group and not group["success"][-1]):
                    raise ValueError(f"轨迹 {idx} 标记为失败，不能合并入示范")
                current = action_layout(group["actions"], row["elapsed_steps"])
                if not current or (layout is not None and layout != current):
                    raise ValueError("原始动作布局不一致，不能合并")
                layout = current
                origins.append(lineage(archive, row, group["actions"], output_id=len(origins)))
    with output_directory(out) as work:
        work.mkdir()
        write_origins(work, origins)
        merge_trajectories(str(work / "trajectory.h5"), [str(p) for p in inputs])
        # 上游默认沿用第一份归档的来源描述。不同采集方式合并时按回合保留来源。
        manifest = work / "trajectory.json"
        meta = json.loads(manifest.read_text())
        if any(a.source_type != first.source_type for a in archives):
            meta["source_type"] = "mixed"
        meta["source_desc"] = "StarVLA 合并轨迹，逐回合来源见 sources.jsonl"
        manifest.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        merged = Trajectories(work)
        with merged.open() as data:
            for row, origin in zip(merged.rows, origins, strict=True):
                idx = origin["episode_id"]
                if (row["episode_id"] != idx or row["episode_seed"] != origin["seed"]
                        or row["elapsed_steps"] != origin["steps"] or f"traj_{idx}" not in data):
                    raise ValueError("合并后编号、种子或长度不一致")
                lineage(merged, row, data[f"traj_{idx}/actions"])
        if first.recorded:
            cfg = first.settings()
            cfg.update(episodes=len(origins), steps=max(r["steps"] for r in origins))
            (work / "record.json").write_text(json.dumps(dict(cfg=cfg, saved=len(origins),
                                                              data_version=1), indent=2))
    return len(origins)


def _replayed_qpos(group, cfg):
    """纯状态回放不一定保留 RGB 归档中的 obs/agent/qpos。"""
    if "obs/agent/qpos" in group:
        return group["obs/agent/qpos"][:]
    joints = group.get("env_states/articulations", {})
    key = cfg.get("robot_type")
    if key not in joints and len(joints) == 1:
        key = next(iter(joints))
    if key not in joints:
        raise ValueError("回放缺少可核对的关节轨迹")
    state = joints[key]
    return state[:, 13:13+(state.shape[1]-13)//2]


def conversion_metrics(before, after, source, target):
    """不同控制器不逐元素比较命令。按物理时间对齐，报告共同时间内的误差和总时长。"""
    hz, other = source["control_hz"], target["control_hz"]
    n, m = len(before["actions"]), len(after["actions"])
    if not n or not m or not np.isfinite(after["actions"][:]).all():
        raise ValueError("转换后动作为空或非有限值")
    result = dict(input_seconds=n/hz, output_seconds=m/other, actors={}, joints={})
    steps = np.arange(m+1)*hz/other
    steps = steps[steps <= n]

    def compare(x, y, field, name):
        if (x.ndim != 2 or not x.shape[1] or len(x) != n+1 or len(y) != m+1
                or x.shape[1:] != y.shape[1:] or not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise ValueError(f"{name} 轨迹长度或物理状态错误")
        _check(x[0], y[0], name+" 初态", 1e-3)
        expected = np.column_stack([np.interp(steps, np.arange(n+1), v) for v in x.T])
        norm = 2 if field == "actors" else np.inf
        result[field][name] = dict(
            peak=float(np.linalg.norm(expected-y[:len(steps)], ord=norm, axis=1).max()),
            final=float(np.linalg.norm(x[-1]-y[-1], ord=norm)))

    for kind, field in (("actors", "actors"), ("articulations", "joints")):
        left = before.get("env_states/"+kind, {})
        right = after.get("env_states/"+kind, {})
        if set(left)-set(right):
            raise ValueError("控制器转换缺失原始场景对象")
        for name, orig in left.items():
            qdim = (orig.shape[1]-13)//2
            part = slice(0, 3) if kind == "actors" else slice(13, 13+qdim)
            compare(orig[:, part], right[name][:, part], field, name)
    if not result["joints"]:
        key = "obs/agent/qpos"
        if key not in before:
            raise ValueError("缺少可核对的关节轨迹，不能验证控制器转换")
        compare(before[key][:], _replayed_qpos(after, target), "joints", "qpos")
    return result


def replay_official(source, cfg, make, out, *, target_control=None, rgb=False):
    """调用上游 CPU 回放与控制器转换。原文件始终只读，回放结果写入新目录。"""
    from ..recorder import output_directory

    # 上游会逐回合落盘，全部核验通过后才让输出目录可见。
    if target_control and target_control == source.rows[0].get("control_mode"):
        target_control = None
    with output_directory(out, allow_empty=True) as work:
        target = _replay_official(source, cfg, make, work, target_control, rgb)
    return Trajectories(out), target


def _replay_official(source, cfg, make, out, target_control, rgb):
    from contextlib import ExitStack

    import gymnasium as gym
    from mani_skill.trajectory import replay_trajectory as official


    if not source.native:
        raise ValueError("官方回放需要 HDF5，NPZ 请选择 StarVLA 回放")
    args = official.Args(traj_path=str(source.path), sim_backend="physx_cpu", save_traj=True,
                         obs_mode="rgb" if rgb else "none", max_retry=0, target_control_mode=target_control)
    target = dict(cfg)
    if target_control:
        target["control"] = target_control
        target.pop("ik_guard_version", None)
        mark_sources(target, "cli", "control")
    with ExitStack() as stack:
        original = None
        if target_control:
            original = make(cfg)
            stack.callback(original.close)
        env = make(target, camera=rgb)
        if isinstance(env.single_action_space, gym.spaces.Dict):
            env.close()
            raise ValueError("多臂 Dict 动作请使用 StarVLA 回放，官方 CPU 回放只接受扁平动作")
        try:
            ms.configure(env, target)
            if original is not None or source.recorded:
                baseline = dict(cfg)
                ms.configure(original if original is not None else env, baseline)
                if source.recorded:
                    ms.check_interface(source.recorded, baseline, replay=True)
            recorded = native_recorder(env, out, "replay", "ManiSkill replay_cpu_sim")
        except BaseException:
            env.close()
            raise
        stack.callback(recorded.close)
        data = stack.enter_context(source.open())
        for row in source.rows:
            source.read(data, row, original if original is not None else env, require_success=True)
        # 原生策略按原方式批量重放。带保护的末端策略每回合从实测关节重建限速器。
        batches = [[r] for r in source.rows] if "ik_guard_version" in cfg else [source.rows]
        successes = 0
        for batch in batches:
            actor = original if original is not None else env
            with ms.guarded_ik(actor, cfg=cfg, after_reset=True) as guard:
                result = official.replay_cpu_sim(args, recorded, original, None, deepcopy(batch), data)
            if guard and guard.rejections:
                raise RuntimeError(f"回合 {batch[0]['episode_id']} 官方回放手臂拒绝 {guard.rejections} 次，"
                                   f"未发布数据集，原因 {dict(guard.counts)}")
            successes += result.successful_replays
        if successes != len(source.rows):
            raise RuntimeError(f"官方重放只通过 {successes}/{len(source.rows)}，未发布数据集")
    replayed = Trajectories(out)
    if len(replayed.rows) != len(source.rows):
        raise RuntimeError("官方回放输出数量不符")
    mappings = []
    with source.open() as raw, replayed.open() as new:
        for before, after in zip(source.rows, replayed.rows, strict=True):
            if _seed(before) != _seed(after) or after.get("success") is not True:
                raise ValueError("官方回放种子或成功判定不符")
            a, b = raw[f"traj_{before['episode_id']}"], new[f"traj_{after['episode_id']}"]
            origin = lineage(source, before, a["actions"], output_id=after["episode_id"],
                             control=after["control_mode"], output_actions=b["actions"])
            mappings.append(origin)
            if after["control_mode"] != target.get("actual_control", target.get("control")):
                raise ValueError("官方回放实际控制器不符")
            if not target_control:
                _check(b["actions"][:], a["actions"][:], "官方回放动作", 0)
                for name, pose in a.get("env_states/actors", {}).items():
                    _check(b["env_states/actors"][name][-1, :3], pose[-1, :3], name, 1e-3)
                if "obs/agent/qpos" in a and not a.get("env_states/articulations"):
                    _check(_replayed_qpos(b, target), a["obs/agent/qpos"][:], "官方回放 qpos", 1e-3)
                for name, state in a.get("env_states/articulations", {}).items():
                    n = (state.shape[1] - 13) // 2
                    _check(b["env_states/articulations"][name][:, 13:13 + n], state[:, 13:13 + n], name, 1e-3)
            else:
                origin["conversion"] = conversion_metrics(a, b, baseline, target)
    write_origins(out, mappings)
    (out / "record.json").write_text(json.dumps(dict(cfg=target, data_version=1, source=str(source.path),
                                                     source_ids=[source.source_ids[r["episode_id"]]
                                                                 for r in source.rows]), indent=2))
    return target


@contextmanager
def recording_output(out):
    """录制器关闭并核对清单后再发布原生轨迹。失败保留尝试日志，不暴露部分 HDF5。"""
    from tempfile import TemporaryDirectory

    marker = out/".recording"
    if any((out/k).exists() for k in ("trajectory.h5", "trajectory.json", "record.json", "sources.jsonl")):
        raise FileExistsError(out)
    with TemporaryDirectory(prefix=".raw-", dir=out) as tmp:
        stage = Path(tmp)
        yield stage
        info = json.loads((stage/"record.json").read_text())
        if not info["saved"]:
            return
        archive = Trajectories(stage, _staging=True)
        origins = []
        with archive.open() as handle:
            for row in archive.rows:
                group = handle[f"traj_{row['episode_id']}"]
                if (row.get("success") is False or ("success" in group and not group["success"][-1])
                        or not row["elapsed_steps"]):
                    raise ValueError("原生录制包含失败或空轨迹")
                check_length(group["actions"], row["elapsed_steps"])
                item = lineage(archive, row, group["actions"])
                item.update(path=str(out/"trajectory.h5"), source_path=str(out/"trajectory.h5"))
                origins.append(item)
        write_origins(stage, origins)
        # 多个文件不能一起 rename。异常退出时读取方必须拒绝尚未提交的归档。
        marker.touch(exist_ok=False)
        for p in stage.iterdir():
            if (out/p.name).exists():
                raise FileExistsError(out/p.name)
            p.rename(out/p.name)
        marker.unlink()


def check_length(actions, n):
    if hasattr(actions, "keys"):
        if not actions:
            raise ValueError("空动作组")
        for child in actions.values():
            check_length(child, n)
    elif not n or actions.ndim != 2 or len(actions) != n:
        raise ValueError("动作长度与原始清单不匹配")


def native_recorder(env, path, kind="scripted", description="StarVLA"):
    """单环境录制器。仅在确认成功后显式 flush，关闭时不补写未完成的轨迹。"""
    import gymnasium as gym
    from mani_skill.utils.wrappers.record import RecordEpisode

    if any((path / ("trajectory" + suffix)).exists() for suffix in (".h5", ".json")):
        raise FileExistsError(path)
    wrapper = RecordEpisode
    if isinstance(env.single_action_space, gym.spaces.Dict):
        # ManiSkill 3.0.1 的 RecordEpisode.reset 对占位动作调用 numpy.repeat。
        # 上游 FlattenActionSpaceWrapper 让录制器看到 Box，物理层仍收到按本体分组的动作。
        from mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper

        class MultiArmRecorder(RecordEpisode):
            def step(self, action):
                if isinstance(action, dict):
                    action = gym.spaces.flatten(self.unwrapped.single_action_space, action)
                return super().step(action)

        env = FlattenActionSpaceWrapper(env)
        wrapper = MultiArmRecorder
    return wrapper(env, output_dir=path, trajectory_name="trajectory", save_video=False,
                   save_on_reset=False, record_reward=False, source_type=kind, source_desc=description)


def restore(env, seed, initial, options=None):
    import torch
    env.reset(seed=seed, **({"options": deepcopy(options)} if options else {}))
    actual = env.get_state().cpu().numpy()
    if not np.array_equal(initial, actual):
        env.set_state(torch.from_numpy(initial.copy()))
        np.testing.assert_allclose(env.get_state().cpu().numpy(), initial, atol=1e-5)


def _actor_positions(env):
    """只比较末帧位置，不向策略公开场景真值。"""
    actors = env.get_state_dict().get("actors", {}) if hasattr(env, "get_state_dict") else {}
    return {k: v.cpu().numpy().reshape(-1)[:3].copy() for k, v in actors.items()}


def verify(env, seed, initial, frames, cfg, recording=None):
    """在原回合结束时调用。保存末态后重置，只重放动作，不逐步写回状态。"""
    actions = np.stack([a for _, a in frames])
    states = np.stack([obs["current_state"] for obs, _ in frames] + [ms.state(env)])
    if not np.isfinite(actions).all() or not np.isfinite(states).all():
        raise ValueError("轨迹出现非有限值")
    actors = _actor_positions(env)
    if recording is None:
        restore(env, seed, initial, cfg.get("reset_options"))
    else:
        import gymnasium as gym
        recording.reset(seed=seed, **({"options": deepcopy(cfg["reset_options"])} if cfg.get("reset_options") else {}))
        np.testing.assert_allclose(env.get_state().cpu().numpy(), initial, atol=1e-5, rtol=0)
    joints = cfg["qdim"]
    ms.check_base(env, cfg)
    replayed = [ms.state(env)[:joints].copy()]
    with ms.guarded_ik(env, cfg=cfg) as guard:
        for a in actions:
            if guard:
                guard.begin_step()
            if recording is None:
                success = ms.step(env, a, cfg).success
            else:
                *_, raw = recording.step(gym.spaces.unflatten(env.single_action_space, a))
                success = bool(raw["success"].item()) if "success" in raw else None
            replayed.append(ms.state(env)[:joints].copy())
    error = float(np.max(np.abs(np.stack(replayed)-states[:, :joints])))
    final = _actor_positions(env)
    if actors.keys() != final.keys():
        raise ValueError("回放末帧的物体集合与原回合不一致")
    actor_error = float(np.max([np.abs(final[k]-v) for k, v in actors.items()], initial=0.))
    rejected = guard.rejections if guard else 0
    passed = success if success is not None else bool(env.evaluate()["success"].item())
    dq = np.diff(states[:, :joints], axis=0) * cfg["control_hz"]
    names = cfg.get("action_names", ())
    switches = None
    if "gripper" in names:
        switches = (np.flatnonzero(np.diff(np.signbit(actions[:, names.index("gripper")])))+1).tolist()
    return dict(replay_success=bool(passed) and not rejected and error < 1e-3 and actor_error < 1e-3,
                replay_arm_rejections=rejected, replay_action_guard=dict(guard.counts) if guard else {},
                replay_actor_max_error_m=actor_error,
                replay_joint_max_error=error, max_joint_speed=float(np.abs(dq).max(initial=0)),
                static_ratio=float(np.mean(np.linalg.norm(dq, axis=1)<.01)) if len(dq) else 0.,
                gripper_switch_steps=switches,
                mean_action_change=float(np.linalg.norm(np.diff(actions, axis=0), axis=1).sum()
                                         / max(1, len(actions)-1)))
