"""整回合示范和在线控制共用录制器、回放检查与 LeRobot 输出。"""
from hashlib import sha256
import json
from contextlib import ExitStack, closing, contextmanager
from functools import partial
from time import monotonic

import numpy as np

from .. import maniskill as ms, recorder
from ..execution.latency import clock_kind
from ..evaluation import protocol
from ..evaluator import run_episode, video
from ..data.provenance import action_id, dataset_meta, lineage
from ..policy import load_policy
from ..policy.checkpoint import checkpoint_candidates
from ..settings import mark_sources
from ..renderer import Camera
from ..scheduling import ActionSpec, Scheduler
from .export import convert_official  # noqa: F401
from .rendering import Replica
from .trajectory import native_recorder, recording_output, verify


def _source_type(controller, cfg, checkpoint=None):
    """内置解法有明确来源，插件可声明来源，未声明时不推测操作者或模型。"""
    if checkpoint is not None:
        return "policy"
    default = "scripted" if cfg["policy"] in ("pick", "push", "table", "feedback") else "plugin"
    kind = getattr(controller, "source_type", default)
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError("示范来源 source_type 必须是非空字符串")
    return kind


def record_solutions(cfg, make, out):
    """录制上游或插件自行推进物理的解法。失败尝试保留日志，不进入训练轨迹。"""
    with ExitStack() as stack:
        env = make(cfg, camera=cfg.get("teleop_port") is not None)
        owner = stack.enter_context(ExitStack())
        owner.callback(env.close)
        ms.configure(env, cfg)
        solver = ms.solver(cfg["policy"])(env, cfg)
        if cfg.get("per_cell"):
            mark_sources(cfg, "solver", "episodes")
        if hasattr(solver, "close"):
            stack.callback(solver.close)
        count = cfg["episodes"]
        limit = cfg.get("attempts", max(20, 10 * count))
        if limit < count:
            raise ValueError("尝试次数必须覆盖请求的轨迹数")
        stage = stack.enter_context(recording_output(out))
        source_type = _source_type(solver, cfg)
        rec = native_recorder(env, stage, source_type, cfg["policy"])
        owner.pop_all()  # RecordEpisode.close 会关闭底层环境。
        stack.callback(rec.close)
        (out / "config.json").write_text(json.dumps(cfg, indent=2))
        log = stack.enter_context((out / "attempts.jsonl").open("x"))
        stopped = False
        successes, seed = 0, cfg["seed"]
        for attempt in range(limit):
            started = monotonic()
            common = dict(attempt=attempt, seed=seed, source_type=source_type)
            try:
                row = solver(rec, seed)
            except BaseException as exc:
                failure = dict(common, status="error", ok=False, error=type(exc).__name__,
                               wall_seconds=monotonic()-started)
                print(json.dumps(failure), file=log, flush=True)
                raise
            common.update(wall_seconds=monotonic()-started)
            if row is None:
                print(json.dumps(dict(common, status="quota_skip", ok=False, steps=0)), file=log, flush=True)
                seed += 1
                continue
            row = dict(row, **common, steps=int(env.elapsed_steps.item()))
            ok = row["ok"] = bool(row["ok"] and row["steps"] and env.evaluate()["success"].item())
            row["status"] = ("success" if ok else "restart" if row.get("restart") else
                             "cancel" if row.get("stop") else "planning_failed" if row.get("error") ==
                             "planning failed" else "execution_failed")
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
        (stage/"record.json").write_text(json.dumps(dict(cfg=cfg, saved=successes, data_version=1,
                                                        **metadata), indent=2))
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


@contextmanager
def evaluation_session(cfg, make, checkpoint):
    """整套对照只装载一次模型和渲染进程。各组只覆盖调度参数，每回合重置场景与策略。"""
    with ExitStack() as stack:
        env = stack.enter_context(closing(make(cfg)))
        ms.configure(env, cfg)
        policy = load_policy(checkpoint, cfg) if checkpoint else None
        camera = stack.enter_context(closing(Camera(partial(Replica, make), cfg)))

        def evaluate(settings, out, identity):
            camera.blocking = clock_kind(settings) != "wall"
            run_series(settings, make, out, checkpoint=checkpoint, identity=identity, session=(env, policy, camera))

        yield evaluate


def run_series(cfg, make, out, *, source=None, record=False, dataset=None, checkpoint=None,
               scheduler_factory=Scheduler, partition=False, identity=None, session=None):
    """评测、在线采集和离线回放共用同一时钟及渲染器。HDF5 写入不占用实时控制周期。"""
    results = []
    if identity is None and cfg.get("operation") == "evaluate" and not (source or record or dataset):
        identity = protocol.run_identity(cfg, checkpoint)
    protocol_id = None
    with ExitStack() as stack:
        if session is None:
            env = make(cfg)
            owner = stack.enter_context(ExitStack())
            owner.callback(env.close)
            ms.configure(env, cfg)
            if source and source.recorded:
                ms.check_interface(source.recorded, cfg, replay=True)
            policy = load_policy(checkpoint, cfg) if checkpoint else None
        else:
            if source or dataset or record:
                raise ValueError("共享评测资源不能用于录制或回放")
            env, policy, camera = session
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
                resolved = dict(cfg, checkpoint=str(checkpoint) if checkpoint else None,
                                dataset=str(dataset) if dataset else None, replay=str(source.path) if source else None)
                (out/"config.json").write_text(json.dumps(resolved, default=str, indent=2))
                if identity is not None:
                    protocol_id = protocol.bind(out, resolved, identity, controller, env)
                add = stack.enter_context(recorder.dataset_writer(
                    dataset, dataset_meta(cfg, "replay" if source else "online")))
                if not source and (record or dataset is not None):
                    # 关闭录制器时由 RecordEpisode 关闭底层环境。原生轨迹先于数据集完成校验。
                    stage = stack.enter_context(recording_output(out))
                    kind = _source_type(controller, cfg, checkpoint)
                    desc = f"{cfg.get('model_name', 'ACT')} {checkpoint}" if checkpoint else f"{cfg['policy']} action replay"
                    recording = native_recorder(env, stage, kind=kind, description=desc)
                    owner.pop_all()
                    stack.callback(recording.close)
                if session is None:
                    camera = stack.enter_context(closing(Camera(partial(Replica, make), cfg)))
            if recording and _source_type(controller, cfg, checkpoint) != kind:
                raise ValueError("同一原生录制内的示范来源发生变化")
            if recording or source:
                ms.check_base(env, cfg)
                initial = env.get_state().cpu().numpy().copy()
            if protocol_id:
                initial_hash = sha256(env.get_state().cpu().numpy().tobytes()).hexdigest()
            stats, trace, frames = run_episode(adapter, camera, settings, controller, seed,
                                               warmup=policy is not None, scheduler_factory=scheduler_factory)
            if protocol_id:
                trace.update(protocol_id=protocol_id, initial_state_sha256=initial_hash)
                if hasattr(controller, "plan") and not cfg.get("fixed_steps"):
                    trace["episode"]["plan_steps"] = len(controller.plan)
                outcome = getattr(env, "starvla_outcome", None)
                if outcome:
                    trace["outcome"] = outcome()
            if source:
                index = row["episode_id"]
                origin = lineage(source, row, raw[f"traj_{index}/actions"] if source.native else ep.actions)
                stats.update(replay_episode=index, source_episode=origin["source_episode"],
                             source_type=origin["source_type"], source_uid=origin["source_uid"],
                             action_uid=origin["action_uid"], source_path=origin["source_path"],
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
                        commands = np.stack([a for _, a in frames])
                        uid = action_id(cfg["env_id"], seed, cfg["actual_control"], commands)
                        stats.update(source_uid=uid, action_uid=uid, source_episode=sum(
                            item["replay_success"] for item in results), source_type=kind, online_episode=i)
                        np.savez(stage / f"episode_{i:04d}.npz", seed=seed, initial=initial,
                                 actions=commands, settings=json.dumps(settings), source_type=kind,
                                 source_uid=uid, source_episode=stats["source_episode"])
            if add and stats.get("replay_success"):
                stats["episode_index"] = add(frames, trace, stats)
            _report(out, cfg, results, stats, trace, frames)
        if protocol_id:
            protocol.save(out/"finish.json", dict(hardware=protocol.workload(), completed=len(results)))
        if recording:
            count = sum(item["replay_success"] for item in results)
            (stage/"record.json").write_text(json.dumps(dict(cfg=cfg, saved=count, data_version=1), indent=2))
            # 分区内零成功仍是有效的尝试记录，整批是否为空由父进程判断。
            if not count and not partition:
                raise RuntimeError("没有成功且可复现的轨迹，详见 results.json")


def select_checkpoint(root, out, cfg, make, *, scheduler_factory=Scheduler):
    """同一组场景比较已完整保存的检查点，成功率相同优先留出集误差更低者。"""

    scores, candidates = checkpoint_candidates(root)
    results = []
    with ExitStack() as stack:
        env = stack.enter_context(closing(make(cfg)))
        ms.configure(env, cfg)
        camera = None
        for step, checkpoint in sorted(candidates.items()):
            # 每个候选单独保存权重路径和加载时恢复的 IK 保护版本。
            settings = dict(cfg, checkpoint=str(checkpoint))
            mark_sources(settings, "selection", "checkpoint")
            policy = load_policy(checkpoint, settings)
            _checked_spec(policy, settings, scheduler_factory)
            if camera is None:
                # 顶层记录实际解析出的策略和时钟，具体文件只属于各候选。
                summary = {k: v for k, v in settings.items() if k != "checkpoint"}
                mark_sources(summary, "cli", "select_from")
                (out/"config.json").write_text(json.dumps(summary, indent=2))
                camera = stack.enter_context(closing(Camera(partial(Replica, make), summary)))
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
