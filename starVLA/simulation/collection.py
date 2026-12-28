"""整回合示范和在线控制共用录制器、回放检查与 LeRobot 输出。"""
import json
from contextlib import ExitStack, closing

import numpy as np

from . import maniskill as ms
from . import recorder
from .evaluator import verify, video
from .policy import controller_for, load_policy
from .renderer import Camera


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
        rec = recorder.native_recorder(env, out, getattr(solver, "source_type", "scripted"), cfg["policy"])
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


def run_series(cfg, make, out, run_episode, *, source=None, record=False, dataset=None, checkpoint=None):
    """评测、在线采集和离线回放共用同一时钟及渲染器。HDF5 写入不占用实时控制周期。"""
    results = []
    with ExitStack() as stack:
        env = make(cfg)
        owner = stack.enter_context(ExitStack())
        owner.callback(env.close)
        ms.configure(env, cfg)
        if source and "controller_classes" in source.recorded:
            ms.check_interface(source.recorded, cfg)
        policy = load_policy(checkpoint, cfg) if checkpoint else None
        codec = getattr(policy, "codec", None)
        if codec and codec.fmt.space == "eef":
            cfg["ik_guard_version"] = 1
        (out / "config.json").write_text(json.dumps(
            dict(cfg, checkpoint=checkpoint, dataset=dataset, replay=source.path if source else None),
            default=str, indent=2))
        raw = stack.enter_context(source.open()) if source else None
        add = stack.enter_context(recorder.dataset_writer(dataset, cfg))
        recording = None
        if not source and (record or add):
            # 在线策略的动作与图像按实际时刻入库。另在独立物理重放时保存原生轨迹。
            if checkpoint:
                recording = recorder.native_recorder(env, out, kind="policy", description=f"ACT {checkpoint}")
            else:
                recording = recorder.native_recorder(env, out, description=f"{cfg['policy']} action replay")
            owner.pop_all()
            stack.callback(recording.close)
        camera = stack.enter_context(closing(Camera(make, cfg)))
        for i in range(cfg["episodes"]):
            settings = cfg.copy()
            seed = cfg["seed"] + i
            if source:
                row = source.rows[i]
                ep = source.read(raw, row, env, require_success=add is not None)
                ep.reset(env)
                seed = ep.seed
                settings.update(steps=len(ep.actions), reset_options=ep.options)
                controller = ep.controller(cfg["horizon"])
            else:
                env.reset(seed=seed)
                controller = policy if policy is not None else controller_for(env, cfg, seed)
                if hasattr(controller, "plan") and not cfg.get("fixed_steps"):
                    settings["steps"] = max(cfg["steps"], len(controller.plan) + 10)
            if recording or source:
                ms.check_base(env, cfg)
                initial = env.get_state().cpu().numpy().copy()
            stats, trace, frames = run_episode(env, camera, settings, controller, seed, warmup=policy is not None)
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
