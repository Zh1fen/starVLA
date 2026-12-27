"""复用 RMBench 的 XPolicyLab 串行评测协议。策略由 StarVLA 提供。"""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import yaml

from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy
from examples.simBenchmarks.RMBench.eval_files.model2rmbench_interface import RMBenchPolicy


def task_names(task):
    names = yaml.safe_load(Path("env_cfg/eval/all_tasks.yml").read_text())["tasks"]
    if task == "all":
        return names
    if task not in names:
        raise ValueError(f"Unknown task {task}. Available: {names}")
    return [task]


def evaluate(args, client, task):
    from scripts import eval_policy_xpolicylab as rt

    out = args.output / task
    out.mkdir(parents=True, exist_ok=False)
    opts = dict(
        task_name=task,
        task_config="demo_clean",
        policy_name="StarVLA",
        ckpt_setting="lingbot-vla-v2",
        instruction_type=args.instruction_type,
        action_type="joint",
        expert_check=True,
    )
    cfg, robot = rt.load_task_args(opts)
    if robot != "aloha-agilex":
        raise ValueError(f"Unsupported embodiment: {robot}")
    instruction = rt.resolve_eval_instruction(opts, cfg)
    cfg["eval_video_log"] = not args.no_video
    cfg["eval_video_save_dir"] = None if args.no_video else out
    env = rt.class_decorator(task)
    model = RMBenchPolicy(client)
    next_seed, successes = rt.eval_remote_policy(
        task,
        env,
        cfg,
        model,
        100000 * (1 + args.seed),
        usr_args=opts,
        test_num=args.episodes,
        instruction_type=instruction,
        video_size=f"{cfg['head_camera_w']}x{cfg['head_camera_h']}",
    )
    # 官方循环可能跳过尚未执行动作的异常回合。禁止把跳过的回合写入正式结果。
    if len(model.trials) != args.episodes or sum(t["success"] for t in model.trials) != successes:
        raise RuntimeError("Inconsistent trial count, inspect eval.log before reporting results")
    if not args.no_video:
        for i in range(args.episodes):
            video = out / f"episode{i}.mp4"
            if not video.is_file() or not video.stat().st_size:
                raise RuntimeError(f"Missing or empty video: {video}")
    result = dict(
        task=task,
        config=cfg["task_config"],
        seed=args.seed,
        next_seed=next_seed,
        instruction_type=instruction,
        episodes=args.episodes,
        successes=successes,
        success_rate=successes / args.episodes,
        server=model.metadata,
        trials=model.trials,
    )
    (out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"{task}: {successes}/{args.episodes}")


def run_task(args, task):
    client = WebsocketClientPolicy(host="127.0.0.1", port=args.port)
    try:
        evaluate(args, client, task)
    finally:
        client.close()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="put_back_block", help="RMBench task or all")
    parser.add_argument("--episodes", type=int, default=1, help="Episodes per task")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--instruction-type", choices=["seen", "unseen"], default=None)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535")
    # 官方串行循环每个有效回合最多尝试 50 个种子。NumPy 取 uint32。
    if args.episodes < 1 or args.seed < 0 or (args.seed + 1) * 100000 + 50 * args.episodes > 2**32:
        parser.error("Invalid episode count or seed")
    try:
        args.tasks = task_names(args.task)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main():
    args = parse_args()
    if args.task != "all":
        run_task(args, args.task)
        return

    # 每项使用独立进程。退出时一并回收 SAPIEN 和双臂规划进程。模型服务保持在线。
    ctx = mp.get_context("spawn")
    for task in args.tasks:
        worker = ctx.Process(target=run_task, args=(args, task))
        worker.start()
        worker.join()
        if worker.exitcode != 0 or not (args.output / task / "result.json").is_file():
            raise RuntimeError(f"RMBench failed on {task} (exit {worker.exitcode})")
        worker.close()


if __name__ == "__main__":
    main()
