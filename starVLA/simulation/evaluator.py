"""后端无关的闭环。调用方只重置一次场景，策略和渲染副本按回合重置。"""
from contextlib import closing
from time import perf_counter, process_time, thread_time

import numpy as np

from .environment import SimulationEnv
from .runtime import Actions, Clock
from .timing import arm_applied, inference_stats, request_stats, realtime_stats, percentiles_ms
from .scheduling import Scheduler


def run_episode(env: SimulationEnv, camera, cfg, policy, seed, warmup=False, *, scheduler_factory=Scheduler):
    """执行已初始化的回合。外层负责关闭跨回合复用的相机和主环境。"""
    if cfg["steps"] < 1:
        raise ValueError("回合至少执行一个控制步")
    alignment = cfg.get("alignment", "latest")
    if alignment not in ("latest", "aligned"):
        raise ValueError(f"未知观测对齐方式 {alignment}")
    reset = dict(seed=seed, options=cfg.get("reset_options"))
    frames, controls = [], []
    with closing(Actions(policy, cfg, env.action_layout(), scheduler_factory=scheduler_factory)) as actions:
        initial = camera.reset(env, reset)
        # 只有声明了无副作用预热接口的模型才预热，避免消耗脚本的第一步。
        if warmup and getattr(policy, "supports_warmup", False):
            obs = dict(initial, step=0, state=env.observe())
            actions.warmup(obs)
            camera.refresh_initial()
        elif cfg["mode"] != "step":
            actions.warmup()
        if hasattr(policy, "reset"):
            policy.reset()
        if hasattr(policy, "set_episode_seed"):
            policy.set_episode_seed(seed)
        cpu_start, thread_start = process_time(), thread_time()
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
                                     action_index=actions.action_index,
                                     observed=t, issued=issued, applied=clock.applied, end=end,
                                     terminated=result.terminated, truncated=result.truncated))
                if guard:
                    controls[-1].update(guard=guard.events.copy(), arm_rejected=guard.rejected)
                if result.done and cfg.get("stop_on_done", True):
                    break
        elapsed = end - clock.start
        cpu_control, cpu_process = thread_time()-thread_start, process_time()-cpu_start
    camera.receive(True)
    success = result.success if result.success is not None else env.success()
    sim_seconds = clock.ticks / clock.hz
    stats = dict(seed=seed, success=success, terminated=result.terminated, truncated=result.truncated,
                 step_budget=cfg["steps"], steps=len(frames),
                 sim_seconds=sim_seconds, wall_seconds=elapsed,
                 rtf=sim_seconds/elapsed, physics_overruns=clock.overruns,
                 frames=len(camera.events), dropped=camera.dropped,
                 holds=sum(row["source"] < 0 for row in controls),
                 control_overruns=None, cpu_control_s=cpu_control, cpu_process_s=cpu_process,
                 action_spec=actions.spec.metadata(cfg["control_hz"]),
                 scheduler=type(actions.scheduler).__qualname__, warmup=bool(warmup and getattr(
                     policy, "supports_warmup", False)))
    if guard:
        stats["action_guard"] = dict(guard.counts)
        stats["arm_rejections"] = sum(row["arm_rejected"] for row in controls)
        stats["accepted_arm_targets"] = sum(arm_applied(row) for row in controls)
        stats["gripper_only_steps"] = sum(row["source"] >= 0 and row["arm_rejected"] for row in controls)
    stats.update(unaccepted=actions.requests-len(actions.events),
                 **inference_stats(actions.events, controls),
                 **request_stats(actions.submissions, actions.missed, controls, sim_seconds, end))
    if clock.realtime:
        stats.update(realtime_stats(clock, controls, frames, camera.events))
    if camera.events:
        stats["rgb_readback"] = camera.events[0].get("readback", "native")
        stats["camera_requests"] = len(camera.events)+camera.dropped
    if len(camera.events) > 1:
        stats["render_ms"] = percentiles_ms([r["rendered"]-r["captured"] for r in camera.events[1:]])
        stats["camera_ms"] = percentiles_ms([r["available"]-r["captured"] for r in camera.events[1:]])
    trace = dict(start=clock.start, camera=camera.events, skipped_frames=camera.skipped,
                 physics=dict(started=clock.started, ended=clock.ended),
                 requests=actions.submissions, missed=actions.missed, inference=actions.events, control=controls)
    return stats, trace, frames


def video(path, frames, fps):
    import imageio.v2 as iio
    with iio.get_writer(str(path), fps=fps, codec="libx264", macro_block_size=1,
                        ffmpeg_params=["-threads", "2"]) as writer:
        for obs, _ in frames:
            writer.append_data(np.concatenate(obs["image"], axis=1))
