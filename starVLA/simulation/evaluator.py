"""在 ManiSkill 环境中执行闭环评测、回放验证与检查点筛选。"""
import json
from time import perf_counter

import numpy as np

from . import maniskill as ms
from .policy import load_policy
from .renderer import Camera
from .runtime import Actions, Clock, ObservationHistory, arm_applied, inference_stats


def run_episode(env, camera, cfg, policy, seed, warmup=False):
    reset = dict(seed=seed, options=cfg["reset_options"]) if cfg.get("reset_options") else seed
    if getattr(policy, "codec", None) or "ik_guard_version" in cfg:
        ms.check_base(env, cfg)
    initial = camera.reset(env, reset)
    history = ObservationHistory(camera, lambda: ms.state(env), ms.state(env), cfg.get("alignment", "latest"))
    actions = Actions(policy, cfg, ms.action_layout(env, cfg))
    if warmup:
        obs = dict(initial, step=0, state=ms.state(env))
        try:
            if cfg["mode"] == "step":
                policy(obs)
            else:
                actions.executor.submit(policy, obs).result()
        except BaseException:
            actions.close()
            raise
        camera.reset(env, reset)
    elif cfg["mode"] != "step":
        # 不调用策略，仅在计时前启动工作线程。
        actions.executor.submit(perf_counter).result()
    frames, controls = [], []
    clock = Clock(cfg, history.capture, camera.receive)
    info = {}
    try:
        with ms.guarded_ik(env, actions.guard, cfg) as guard, ms.clock_hooks(env, clock):
            for k in range(cfg["steps"]):
                if guard:
                    guard.begin_step()
                obs = history.observe(k, clock.ticks)
                t = perf_counter()
                action, source = actions.get(obs)
                issued = perf_counter()
                info = ms.step(env, action, cfg)
                end = perf_counter()
                frames.append((obs, action))
                controls.append(dict(step=k, frame_tick=obs["tick"], source=source,
                                     state_tick=obs["state_tick"], observed=t, issued=issued,
                                     applied=clock.applied, end=end))
                if guard:
                    controls[-1].update(guard=guard.events.copy(), arm_rejected=guard.rejected)
                if info.get("done") and cfg.get("stop_on_done", True):
                    break
        elapsed = end - clock.start
    finally:
        actions.close()
    camera.receive(True)
    success = info["success"] if info else bool(env.evaluate()["success"].item())
    sim_seconds = clock.ticks / clock.hz
    stats = dict(seed=seed, success=success, step_budget=cfg["steps"], steps=len(frames),
                 sim_seconds=sim_seconds, wall_seconds=elapsed,
                 rtf=sim_seconds/elapsed, physics_overruns=clock.overruns,
                 frames=len(camera.events), dropped=camera.dropped,
                 holds=sum(row["source"] < 0 for row in controls),
                 control_overruns=sum(row["end"]-clock.start > (row["step"]+1)/cfg["control_hz"]
                                      for row in controls) if clock.realtime else None)

    def latency(values):
        return dict(zip(("p50", "p95", "p99", "max"), np.percentile(values, [50, 95, 99, 100]).tolist(),
                        strict=True))

    if guard:
        stats["action_guard"] = dict(guard.counts)
        stats["arm_rejections"] = sum(row["arm_rejected"] for row in controls)
        stats["accepted_arm_targets"] = sum(arm_applied(row) for row in controls)
        stats["gripper_only_steps"] = sum(row["source"] >= 0 and row["arm_rejected"] for row in controls)
    stats.update(requests=actions.requests, unaccepted=actions.requests-len(actions.events),
                 **inference_stats(actions.events, controls))
    if clock.realtime:
        stats["clock_wait"] = clock.wait_mode
        stats["image_age_ms"] = latency([(row["observed"]-obs["captured"])*1000
                                         for row, (obs, _) in zip(controls, frames, strict=True)])
        ages = [(row["applied"]-frames[row["source"]][0]["captured"])*1000
                for row in controls if arm_applied(row)]
        if ages:
            stats["action_image_age_ms"] = latency(ages)
        stats["physics_late_ms"] = latency(clock.lateness_ms)
        stats["action_late_ms"] = latency([max(0., (r["applied"] - clock.start - r["step"]/cfg["control_hz"])*1000)
                                          for r in controls])
    if camera.events:
        stats["rgb_readback"] = camera.events[0].get("readback", "native")
        stats["camera_requests"] = len(camera.events)+camera.dropped
    if len(camera.events) > 1:
        stats["render_ms"] = latency([(r["rendered"]-r["captured"])*1000 for r in camera.events[1:]])
        stats["camera_ms"] = latency([(r["available"]-r["captured"])*1000 for r in camera.events[1:]])
    trace = dict(start=clock.start, camera=camera.events, inference=actions.events, control=controls)
    return stats, trace, frames


def restore(env, seed, initial):
    import torch
    env.reset(seed=seed)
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
        restore(env, seed, initial)
    else:
        import gymnasium as gym
        recording.reset(seed=seed)
        np.testing.assert_allclose(env.get_state().cpu().numpy(), initial, atol=1e-5, rtol=0)
    joints = cfg.get("qdim", 9)
    ms.check_base(env, cfg)
    replayed = [ms.state(env)[:joints].copy()]
    with ms.guarded_ik(env, cfg=cfg) as guard:
        for a in actions:
            if guard:
                guard.begin_step()
            if recording is None:
                info = ms.step(env, a, cfg)
            else:
                *_, raw = recording.step(gym.spaces.unflatten(env.single_action_space, a))
                info = {"success": bool(raw["success"].item())} if "success" in raw else {}
            replayed.append(ms.state(env)[:joints].copy())
    error = float(np.max(np.abs(np.stack(replayed)-states[:, :joints])))
    final = _actor_positions(env)
    if actors.keys() != final.keys():
        raise ValueError("回放末帧的物体集合与原回合不一致")
    actor_error = float(np.max([np.abs(final[k]-v) for k, v in actors.items()], initial=0.))
    rejected = guard.rejections if guard else 0
    passed = info["success"] if info else bool(env.evaluate()["success"].item())
    dq = np.diff(states[:, :joints], axis=0) * cfg["control_hz"]
    switches = np.flatnonzero(np.diff(np.signbit(actions[:, -1])))
    return dict(replay_success=bool(passed) and not rejected and error < 1e-3 and actor_error < 1e-3,
                replay_arm_rejections=rejected, replay_action_guard=dict(guard.counts) if guard else {},
                replay_actor_max_error_m=actor_error,
                replay_joint_max_error=error, max_joint_speed=float(np.abs(dq).max(initial=0)),
                static_ratio=float(np.mean(np.linalg.norm(dq, axis=1)<.01)) if len(dq) else 0.,
                gripper_switch_steps=(switches+1).tolist() if cfg.get("env_id", ms.PICK) == ms.PICK else None,
                mean_action_change=float(np.linalg.norm(np.diff(actions, axis=0), axis=1).sum()
                                         / max(1, len(actions)-1)))


def video(path, frames, fps):
    import imageio.v2 as iio
    with iio.get_writer(str(path), fps=fps, codec="libx264", macro_block_size=1,
                        ffmpeg_params=["-threads", "2"]) as writer:
        for obs, _ in frames:
            writer.append_data(np.concatenate(obs["image"], axis=1))


def select_checkpoint(root, out, cfg, make):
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
    camera = env = None
    results = []
    try:
        env = make(cfg)
        ms.configure(env, cfg)
        (out/"config.json").write_text(json.dumps(cfg, indent=2))
        camera = Camera(make, cfg)
        for step, checkpoint in sorted(candidates.items()):
            settings = cfg.copy()  # 原生权重可能带有各自的 IK 保护版本。
            policy = load_policy(checkpoint, settings)
            sub = out/f"step_{step}"
            sub.mkdir()
            (sub/"config.json").write_text(json.dumps(settings, indent=2))
            trials = []
            for i in range(cfg["episodes"]):
                seed = cfg["seed"]+i
                env.reset(seed=seed)
                stats, trace, frames = run_episode(env, camera, settings, policy, seed, warmup=i == 0)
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
    finally:
        if camera:
            camera.close()
        if env is not None:
            env.close()
    best = min(results, key=lambda x: (-x["successes"], scores.get(x["step"], float("inf"))))
    (out/"best_success.json").write_text(json.dumps(best, indent=2))
