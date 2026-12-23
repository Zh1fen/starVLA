"""从 StarVLA 根目录运行 python -m examples.simBenchmarks.ManiSkill.run。"""
import argparse
import json
from pathlib import Path
from time import perf_counter, strftime
from uuid import uuid4

import numpy as np
import yaml

from starVLA.simulation.renderer import Camera
from starVLA.simulation.runtime import Actions, Clock


def run_episode(env, camera, cfg, policy, seed, warmup=False):
    from .task import state
    initial = camera.reset(env)
    actions = Actions(policy, cfg)
    if warmup:
        obs = dict(initial, step=0, state=state(env))
        try:
            if cfg["mode"] == "step":
                policy(obs)
            else:
                actions.executor.submit(policy, obs).result()
        except BaseException:
            actions.close()
            raise
        camera.reset(env)
    frames, controls = [], []
    clock = Clock(cfg, camera.capture)
    env.tick, env.after_tick = clock.wait, clock.finish
    try:
        for k in range(cfg["steps"]):
            clock.wait()
            obs = dict(camera.receive(), step=k, state=state(env))
            t = perf_counter()
            action, source = actions.get(obs)
            applied = perf_counter()
            env._step_action(action)
            end = perf_counter()
            frames.append((obs, action))
            controls.append(dict(step=k, frame_tick=obs["tick"], source=source,
                                 observed=t, applied=applied, end=end))
        elapsed = end - clock.start
    finally:
        env.tick = env.after_tick = None
        actions.close()
    camera.receive(True)
    success = bool(env.evaluate()["success"].item())
    sim_seconds = clock.ticks / clock.hz
    stats = dict(seed=seed, success=success, sim_seconds=sim_seconds, wall_seconds=elapsed,
                 rtf=sim_seconds/elapsed, physics_overruns=clock.overruns,
                 frames=len(camera.events), dropped=camera.dropped,
                 holds=sum(row["source"] < 0 for row in controls),
                 control_overruns=sum(row["end"]-clock.start > (row["step"]+1)/cfg["control_hz"]
                                      for row in controls) if clock.realtime else None)
    trace = dict(start=clock.start, camera=camera.events, inference=actions.events, control=controls)
    return stats, trace, frames


def video(path, frames, fps):
    import imageio.v2 as iio
    with iio.get_writer(str(path), fps=fps, codec="libx264", macro_block_size=1,
                        ffmpeg_params=["-threads", "2"]) as writer:
        for obs, _ in frames:
            writer.append_data(np.concatenate(obs["image"], axis=1))


def main():
    from .task import make, Expert, JointExpert, TASK
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("panda.yaml"))
    parser.add_argument("--collect", type=Path, help="新建 LeRobot 数据集的根目录")
    parser.add_argument("--control", choices=["pd_ee_delta_pose", "pd_joint_pos"])
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", choices=["step", "realtime_sync", "realtime_async"])
    for name in ["episodes", "seed", "steps", "delay_ms", "refresh"]:
        parser.add_argument("--"+name.replace("_", "-"), dest=name, type=int)
    parser.add_argument("--video", action=argparse.BooleanOptionalAction)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    cfg.update({k:v for k,v in vars(args).items() if k in cfg and v is not None})
    if cfg["control"] not in {"pd_joint_pos","pd_ee_delta_pose"}:
        parser.error("未知 Panda 控制器")
    if cfg["mode"] not in {"step","realtime_sync","realtime_async"}:
        parser.error("未知执行模式")
    if not (0 < cfg["refresh"] <= cfg["horizon"] and cfg["episodes"] > 0 and cfg["steps"] > 0
            and cfg["delay_ms"] >= 0 and cfg["physics_hz"] > 0 and cfg["control_hz"] > 0
            and cfg["physics_hz"] % cfg["control_hz"] == 0
            and 0 < cfg["camera_hz"] <= cfg["control_hz"]):
        parser.error("频率、步数、延迟或动作块配置无效")
    if args.collect and (args.checkpoint or args.collect.exists()):
        parser.error("专家采集需要全新的数据集目录，不能同时指定权重")
    run_id = strftime("maniskill_%Y%m%d_%H%M%S_") + uuid4().hex[:6]
    out = args.output or Path("playground/Checkpoints/experiments") / run_id
    out.mkdir(parents=True, exist_ok=False)
    print("输出", out, flush=True)
    (out/"config.json").write_text(json.dumps(dict(cfg, checkpoint=args.checkpoint,
                                                  dataset=args.collect), default=str, indent=2))
    policy = dataset = env = camera = None
    results = []
    try:
        if args.checkpoint:
            from .train import load_policy
            policy = load_policy(args.checkpoint, cfg)
        if args.collect:
            from starVLA.simulation.recorder import create_dataset, save_episode
            dataset = create_dataset(args.collect, cfg)
        camera = Camera(make, cfg)
        env = make(cfg)
        for i in range(cfg["episodes"]):
            seed = cfg["seed"] + i
            env.reset(seed=seed)
            controller = policy
            episode_cfg = cfg.copy()
            if controller is None:
                if cfg["control"] == "pd_joint_pos":
                    controller = JointExpert(env, cfg["horizon"])
                    if args.steps is None:
                        episode_cfg["steps"] = max(cfg["steps"], len(controller.plan)+10)
                else:
                    controller = Expert(env, cfg["horizon"])
            stats, trace, frames = run_episode(env, camera, episode_cfg, controller, seed,
                                               warmup=policy is not None)
            if dataset is not None and stats["success"]:
                stats["episode_index"] = dataset.num_episodes
                save_episode(dataset, frames, TASK, trace)
            stem = out/f"episode_{i:04d}"
            stem.with_suffix(".json").write_text(json.dumps(dict(stats=stats, **trace)))
            if cfg["video"]:
                video(stem.with_suffix(".mp4"), frames, cfg["control_hz"])
            results.append(stats)
            summary = dict(successes=sum(x["success"] for x in results), completed=len(results),
                           requested=cfg["episodes"], episodes=results)
            (out/"results.json").write_text(json.dumps(summary, indent=2))
            print(json.dumps(stats), flush=True)
    finally:
        try:
            if camera:
                camera.close()
        finally:
            if env is not None:
                env.close()
            if dataset is not None:
                dataset.finalize()


if __name__ == "__main__":
    main()
