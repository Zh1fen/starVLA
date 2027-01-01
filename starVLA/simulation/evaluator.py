"""后端无关的闭环。调用方只重置一次场景，策略和渲染副本按回合重置。"""
from contextlib import closing
from time import perf_counter, process_time, thread_time

import numpy as np

from .environment import SimulationEnv
from .runtime import Actions, Clock
from .timing import request_status
from .evaluation.metrics import summarize
from .execution.latency import clock_kind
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
    with closing(Actions(policy, cfg, env.action_layout(), scheduler_factory=scheduler_factory, seed=seed)) as actions:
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
                                     success=result.success, terminated=result.terminated, truncated=result.truncated))
                if actions.target is not None:
                    controls[-1]["target"] = actions.target.tolist()
                if getattr(actions.scheduler, "parts", None):
                    controls[-1]["mix"] = actions.scheduler.parts
                if guard:
                    controls[-1].update(guard=guard.events.copy(), arm_rejected=guard.rejected)
                if result.done and cfg.get("stop_on_done", True):
                    break
        elapsed = end - clock.start
        cpu_control, cpu_process = thread_time()-thread_start, process_time()-cpu_start
    camera.receive(True)
    success = result.success if result.success is not None else env.success()
    controls[-1]["success"] = success
    for row, (obs, command) in zip(controls, frames, strict=True):
        row.update(state=np.asarray(obs["current_state"]).tolist(), command=np.asarray(command).tolist())
    for req in actions.submissions:
        req["status"] = request_status(req, len(controls), end)
    spec = cfg.get("robot_spec", {})
    episode = dict(version=1, seed=seed, step_budget=cfg["steps"], ticks=clock.ticks,
                   clock=clock_kind(cfg), clock_wait=clock.wait_mode, control_hz=cfg["control_hz"],
                   physics_hz=cfg["physics_hz"], action_spec=actions.spec.metadata(cfg["control_hz"]),
                   arm_dof=spec.get("robot", {}).get("dof"), joint_commands=spec.get("controller")=="pd_joint_pos",
                   guard_counts=dict(guard.counts) if guard else {}, cpu_control_s=cpu_control,
                   cpu_process_s=cpu_process, scheduler=type(actions.scheduler).__qualname__,
                   warmup=bool(warmup and getattr(policy, "supports_warmup", False)))
    trace = dict(episode=episode, start=clock.start, camera=camera.events, skipped_frames=camera.skipped,
                 physics=dict(started=clock.started, ended=clock.ended),
                 requests=actions.submissions, missed=actions.missed, inference=actions.events,
                 control=controls, final_state=np.asarray(env.observe()).tolist())
    if actions.chunks is not None:
        # 保留接收时已解码的目标。控制环只收引用，序列化在回合结束后进行。
        trace["decoded_chunks"] = {key: block.tolist() for key, block in actions.chunks.items()}
        episode.update(target_space=actions.target_space, hold_keep=actions.hold.keep.tolist(),
                       neutral=np.asarray(actions.layout["neutral"], dtype=np.float32).tolist())
    return summarize(trace), trace, frames


def video(path, frames, fps):
    import imageio.v2 as iio
    with iio.get_writer(str(path), fps=fps, codec="libx264", macro_block_size=1,
                        ffmpeg_params=["-threads", "2"]) as writer:
        for obs, _ in frames:
            writer.append_data(np.concatenate(obs["image"], axis=1))
