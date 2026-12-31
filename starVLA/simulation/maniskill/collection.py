"""整回合示范和在线控制共用录制器、回放检查与 LeRobot 输出。"""
import json
from contextlib import ExitStack, closing
from functools import partial

import numpy as np

from .. import maniskill as ms, recorder
from ..evaluator import run_episode, video
from ..policy import load_policy
from ..renderer import Camera
from ..scheduling import ActionSpec, Scheduler
from .rendering import Replica
from .trajectory import native_recorder, verify


def record_solutions(cfg, make, out):
    """录制上游或插件自行推进物理的解法。失败尝试保留日志，不进入训练轨迹。"""
    with ExitStack() as stack:
        env = make(cfg, camera=cfg.get("teleop_port") is not None)
        owner = stack.enter_context(ExitStack())
        owner.callback(env.close)
        ms.configure(env, cfg)
        solver = ms.solver(cfg["policy"])(env, cfg)
        if hasattr(solver, "close"):
            stack.callback(solver.close)
        count = cfg["episodes"]
        limit = cfg.get("attempts", max(20, 10 * count))
        if limit < count:
            raise ValueError("尝试次数必须覆盖请求的轨迹数")
        rec = native_recorder(env, out, getattr(solver, "source_type", "scripted"), cfg["policy"])
        owner.pop_all()  # RecordEpisode.close 会关闭底层环境。
        stack.callback(rec.close)
        (out / "config.json").write_text(json.dumps(cfg, indent=2))
        log = stack.enter_context((out / "attempts.jsonl").open("x"))
        stopped = False
        successes, seed = 0, cfg["seed"]
        for _ in range(limit):
            row = solver(rec, seed)
            if row is None:
                seed += 1
                continue
            row = dict(row, seed=seed, steps=int(env.elapsed_steps.item()))
            ok = row["ok"] = bool(row["ok"] and row["steps"] and env.evaluate()["success"].item())
            if ok:
                ms.check_base(env, cfg)
            rec.flush_trajectory(save=ok)
            if ok:
                row["episode"] = successes
                successes += 1
            print(json.dumps(row), file=log, flush=True)
            print(seed, ok, row["steps"], successes, flush=True)
            stopped = row.get("stop", False)
            if successes == count or stopped:
                break
            if not row.get("restart"):
                seed += 1
        metadata = solver.metadata() if hasattr(solver, "metadata") else {}
        (out / "record.json").write_text(json.dumps(dict(cfg=cfg, saved=successes, **metadata), indent=2))
        if successes < count and not (stopped and cfg["policy"] == "teleop"):
            raise RuntimeError(f"采集提前结束，完成 {successes}/{count}，检查 attempts.jsonl")
        return successes


def _report(out, cfg, results, stats, trace, frames):
    stem = out / f"episode_{len(results):04d}"
    stem.with_suffix(".json").write_text(json.dumps(dict(stats=stats, **trace)))
    if cfg["video"]:
        video(stem.with_suffix(".mp4"), frames, cfg["control_hz"])
    results.append(stats)
    summary = dict(successes=sum(x["success"] is True for x in results), completed=len(results),
                   requested=cfg["episodes"], episodes=results)
    if "replay_success" in stats or any("episode_index" in item for item in results):
        summary["verified"] = sum(x.get("replay_success") is True for x in results)
    (out / "results.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(stats), flush=True)


def _checked_spec(controller, cfg, scheduler_factory):
    """在打开相机、录制器或数据集前，以策略声明核对实际执行窗口。"""
    spec = ActionSpec.resolve(controller, cfg, len(cfg["action_names"]))
    validate = getattr(scheduler_factory, "validate_window", None)
    if validate is not None:
        validate(cfg, spec.horizon, spec.action_hz)
    return spec


def run_series(cfg, make, out, *, source=None, record=False, dataset=None, checkpoint=None,
               scheduler_factory=Scheduler):
    """评测、在线采集和离线回放共用同一时钟及渲染器。HDF5 写入不占用实时控制周期。"""
    results = []
    with ExitStack() as stack:
        env = make(cfg)
        owner = stack.enter_context(ExitStack())
        owner.callback(env.close)
        ms.configure(env, cfg)
        if source and source.recorded:
            ms.check_interface(source.recorded, cfg, replay=True)
        policy = load_policy(checkpoint, cfg) if checkpoint else None
        raw = stack.enter_context(source.open()) if source else None
        recording = add = None
        for i in range(cfg["episodes"]):
            settings = cfg.copy()
            seed = cfg["seed"] + i
            adapter = ms.Environment(env, settings)
            if source:
                row = source.rows[i]
                ep = source.read(raw, row, env, require_success=dataset is not None)
                ep.reset(env)
                seed = ep.seed
                settings.update(steps=len(ep.actions), reset_options=ep.options)
                controller = ep.controller(cfg["horizon"])
            else:
                adapter.reset(seed, settings.get("reset_options"))
                controller = policy if policy is not None else ms.controller_for(env, cfg, seed)
                if hasattr(controller, "plan") and not cfg.get("fixed_steps"):
                    settings["steps"] = max(cfg["steps"], len(controller.plan) + 10)
            # 插件可以在场景重置后才确定动作布局。创建数据集前必须取得实际策略声明。
            if i == 0:
                spec = _checked_spec(controller, cfg, scheduler_factory)
                origin = "checkpoint" if checkpoint else "policy" if hasattr(controller, "action_spec") else None
                spec.bind(cfg, origin)
                settings.update({key: cfg[key] for key in ("horizon", "action_hz", "action_spec", "timing_sources")})
                (out/"config.json").write_text(json.dumps(
                    dict(cfg, checkpoint=checkpoint, dataset=dataset, replay=source.path if source else None),
                    default=str, indent=2))
                if not source and (record or dataset is not None):
                    # 关闭录制器时由 RecordEpisode 关闭底层环境。
                    kind = "policy" if checkpoint else "scripted"
                    desc = f"{cfg.get('model_name', 'ACT')} {checkpoint}" if checkpoint else f"{cfg['policy']} action replay"
                    recording = native_recorder(env, out, kind=kind, description=desc)
                    owner.pop_all()
                    stack.callback(recording.close)
                camera = stack.enter_context(closing(Camera(partial(Replica, make), cfg)))
                add = stack.enter_context(recorder.dataset_writer(dataset, cfg))
            if recording or source:
                ms.check_base(env, cfg)
                initial = env.get_state().cpu().numpy().copy()
            stats, trace, frames = run_episode(adapter, camera, settings, controller, seed,
                                               warmup=policy is not None, scheduler_factory=scheduler_factory)
            if source:
                index = row["episode_id"]
                stats.update(replay_episode=index, source_episode=source.source_ids[index],
                             **ep.check(env, frames, settings))
                stats["replay_success"] = (bool(stats["success"]) and not stats["dropped"]
                                           and not stats.get("arm_rejections"))
                # NPZ 或精简 HDF5 缺少关节参考时，独立重放一次检查可复现性。
                if add and ep.qpos is None and stats["replay_success"]:
                    stats.update(verify(env, seed, initial, frames, settings))
                if add and not stats["replay_success"]:
                    raise ValueError(f"轨迹 {row['episode_id']} 重放失败，未发布数据集")
            elif recording:
                stats["replay_success"] = False
                if stats["success"] and not stats.get("arm_rejections"):
                    stats.update(verify(env, seed, initial, frames, settings, recording=recording))
                    recording.flush_trajectory(save=stats["replay_success"])
                    if stats["replay_success"]:
                        np.savez(out / f"episode_{i:04d}.npz", seed=seed, initial=initial,
                                 actions=np.stack([a for _, a in frames]), settings=json.dumps(settings))
            if add and stats.get("replay_success"):
                stats["episode_index"] = add(frames, trace, stats)
            _report(out, cfg, results, stats, trace, frames)
        if recording:
            count = sum(item["replay_success"] for item in results)
            (out / "record.json").write_text(json.dumps(dict(cfg=cfg, saved=count), indent=2))
            if not count:
                raise RuntimeError("没有成功且可复现的轨迹，详见 results.json")


def convert_official(path, cfg, source):
    """官方转换器提取原生 RGB 和 qpos，保留原始传感器命名和存储顺序。"""
    import pyarrow.parquet as pq
    from mani_skill.trajectory import convert_to_lerobot as converter

    # 官方脚本按 HDF5 键顺序遍历，traj_10 排在 traj_2 前。记录显式映射，避免错配种子。
    with recorder.output_dataset(path) as work, source.open() as h5:
        episodes = {row["episode_id"]: row for row in source.rows}
        order = [int(s[5:]) for s in h5 if s.startswith("traj_")]
        if not order or sorted(order) != list(range(len(episodes))):
            raise ValueError("原生回放没有完整的连续回合")
        sample = h5["traj_0"]
        cameras = converter.detect_rgb_cameras(sample["obs"])
        if not cameras or "obs/agent/qpos" not in sample or "actions" not in sample:
            raise ValueError("官方格式需要单臂 RGB、qpos 和连续动作，请选 StarVLA 格式")
        if set(cameras) != set(cfg["cameras"].values()):
            raise ValueError("官方格式保留所有原始相机，不支持仅导出部分视角")
        converter.main(converter.Args(traj_path=str(source.path), output_dir=str(work),
                                       task_name=cfg["instruction"], fps=cfg["control_hz"],
                                       image_size=str(cfg["size"]), robot_type=cfg["robot_type"]))
        info = json.loads((work / "meta/info.json").read_text())
        if info["total_episodes"] != len(order):
            raise ValueError("导出回合数不一致")
        # 训练仍记录完整环境接口，策略输入只取关节，别名按真实传感器名映射。
        spec = dict(cfg, observation="qpos", camera_hz=cfg["control_hz"], alignment="latest",
                    dataset_format="maniskill", native_cameras=cameras)
        (work / "meta/starvla.json").write_text(json.dumps(spec, indent=2))
        rows = []
        for file in sorted((work / "data").rglob("*.parquet")):
            table = pq.read_table(file, columns=["episode_index", "action", "observation.state"])
            for group in np.split(np.arange(len(table)), np.flatnonzero(np.diff(table["episode_index"])) + 1):
                i = int(table["episode_index"][int(group[0])].as_py())
                j = order[i]
                g = h5[f"traj_{j}"]
                record = table.slice(int(group[0]), len(group))
                np.testing.assert_array_equal(np.array(record["action"].to_pylist(), np.float32), g["actions"][:])
                np.testing.assert_array_equal(np.array(record["observation.state"].to_pylist(), np.float32),
                                              g["obs/agent/qpos"][:-1])
                rows.append(dict(episode=i, replay_episode=j, source_episode=source.source_ids[j],
                                 seed=episodes[j]["episode_seed"], steps=len(group), verified=True))
        if len(rows) != len(order) or info["total_frames"] != sum(row["steps"] for row in rows):
            raise ValueError("导出的数据行与实际回放不符")
        (work / "meta/replay.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def select_checkpoint(root, out, cfg, make, *, scheduler_factory=Scheduler):
    """同一组场景比较已完整保存的检查点，成功率相同优先留出集误差更低者。"""

    scores = {}
    for line in (root/"validation.jsonl").read_text().splitlines():
        row = json.loads(line)
        scores[row["step"]] = row["val_l1"]
    candidates = {}
    for marker in (root/"checkpoints").glob("steps_*_state/complete.json"):
        record = json.loads(marker.read_text())
        candidates[record["step"]] = marker.parent.parent/record["model"]
    if (root/"best_loss.json").exists():
        best = json.loads((root/"best_loss.json").read_text())
        candidates[best["step"]] = root/"best_loss.pt"
    if not candidates:
        raise FileNotFoundError(f"未找到完整权重 {root}")
    results = []
    with ExitStack() as stack:
        env = stack.enter_context(closing(make(cfg)))
        ms.configure(env, cfg)
        (out/"config.json").write_text(json.dumps(cfg, indent=2))
        camera = None
        for step, checkpoint in sorted(candidates.items()):
            # 每个候选单独保存权重路径和加载时恢复的 IK 保护版本。
            settings = dict(cfg, checkpoint=str(checkpoint))
            policy = load_policy(checkpoint, settings)
            _checked_spec(policy, settings, scheduler_factory)
            if camera is None:
                camera = stack.enter_context(closing(Camera(partial(Replica, make), cfg)))
            sub = out/f"step_{step}"
            sub.mkdir()
            (sub/"config.json").write_text(json.dumps(settings, indent=2))
            trials = []
            for i in range(cfg["episodes"]):
                seed = cfg["seed"]+i
                adapter = ms.Environment(env, settings)
                adapter.reset(seed, settings.get("reset_options"))
                stats, trace, frames = run_episode(adapter, camera, settings, policy, seed,
                                                   warmup=i == 0, scheduler_factory=scheduler_factory)
                trials.append(stats)
                stem = sub/f"episode_{i:04d}"
                stem.with_suffix(".json").write_text(json.dumps(dict(stats=stats, **trace)))
                if cfg["video"]:
                    video(stem.with_suffix(".mp4"), frames, cfg["control_hz"])
            result = dict(step=step, checkpoint=str(checkpoint), val_l1=scores.get(step),
                          successes=sum(x["success"] is True for x in trials), episodes=len(trials))
            results.append(result)
            print(json.dumps(result), flush=True)
            (out/"results.json").write_text(json.dumps(results, indent=2))
            del policy
    best = min(results, key=lambda x: (-x["successes"], scores.get(x["step"], float("inf"))))
    (out/"best_success.json").write_text(json.dumps(best, indent=2))
