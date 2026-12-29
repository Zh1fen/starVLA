"""后端无关的闭环。调用方只重置一次场景，策略和渲染副本按回合重置。"""
from contextlib import closing
from time import perf_counter

import numpy as np

from .environment import SimulationEnv
from .runtime import Actions, Clock, arm_applied, inference_stats


def run_episode(env: SimulationEnv, camera, cfg, policy, seed, warmup=False):
    """执行已初始化的回合。外层负责关闭跨回合复用的相机和主环境。"""
    if cfg["steps"] < 1:
        raise ValueError("回合至少执行一个控制步")
    alignment = cfg.get("alignment", "latest")
    if alignment not in ("latest", "aligned"):
        raise ValueError(f"未知观测对齐方式 {alignment}")
    reset = dict(seed=seed, options=cfg.get("reset_options"))
    initial = camera.reset(env, reset)
    frames, controls = [], []
    with closing(Actions(policy, cfg, env.action_layout())) as actions:
        # 只有声明了无副作用预热接口的模型才预热，避免消耗脚本的第一步。
        if warmup and getattr(policy, "supports_warmup", False):
            obs = dict(initial, step=0, state=env.observe())
            if cfg["mode"] == "step":
                policy(obs)
            else:
                actions.executor.submit(policy, obs).result()
            camera.refresh_initial()
        elif cfg["mode"] != "step":
            actions.executor.submit(perf_counter).result()
        if hasattr(policy, "reset"):
            policy.reset()
        clock = Clock(cfg, camera.capture, camera.receive)
        with env.bind(clock, actions.guard) as guard:
            for k in range(cfg["steps"]):
                if guard:
                    guard.begin_step()
                obs = camera.observe(k, clock.ticks, alignment)
                t = perf_counter()
                action, source = actions.get(obs)
                issued = perf_counter()
                result = env.step(action)
                end = perf_counter()
                frames.append((obs, action))
                controls.append(dict(step=k, episode_id=obs["episode_id"], frame_id=obs["frame_id"],
                                     frame_tick=obs["tick"], source=source, state_tick=obs["state_tick"],
                                     observed=t, issued=issued, applied=clock.applied, end=end,
                                     terminated=result.terminated, truncated=result.truncated))
                if guard:
                    controls[-1].update(guard=guard.events.copy(), arm_rejected=guard.rejected)
                if result.done and cfg.get("stop_on_done", True):
                    break
        elapsed = end - clock.start
    camera.receive(True)
    success = result.success if result.success is not None else env.success()
    sim_seconds = clock.ticks / clock.hz
    stats = dict(seed=seed, success=success, terminated=result.terminated, truncated=result.truncated,
                 step_budget=cfg["steps"], steps=len(frames),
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
    trace = dict(start=clock.start, camera=camera.events, skipped_frames=camera.skipped,
                 inference=actions.events, control=controls)
    return stats, trace, frames


def video(path, frames, fps):
    import imageio.v2 as iio
    with iio.get_writer(str(path), fps=fps, codec="libx264", macro_block_size=1,
                        ffmpeg_params=["-threads", "2"]) as writer:
        for obs, _ in frames:
            writer.append_data(np.concatenate(obs["image"], axis=1))
