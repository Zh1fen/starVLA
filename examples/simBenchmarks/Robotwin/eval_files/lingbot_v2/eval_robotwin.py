"""Run the native RoboTwin 2.0 evaluator with a StarVLA WebSocket policy."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy


# Only these compound collision meshes have been investigated. Keep robot
# links, tables and unrelated tasks on the upstream solver settings.
CONTACT_ASSETS = {
    "stack_bowls_two": ("002_bowl",),
    "stack_bowls_three": ("002_bowl",),
    "place_can_basket": ("110_basket", "071_can"),
    "place_object_basket": ("110_basket", "057_toycar", "081_playingcards"),
    "place_bread_basket": ("076_breadbasket", "075_bread"),
}
MAX_DEPENETRATION_M_S = 0.5


def configure_physics(env, task, profile):
    """Configure this task instance before the expert and policy create their scenes."""
    assets = CONTACT_ASSETS.get(task)
    info = {"requested": profile, "effective": "official"}
    if profile == "official" or not assets:
        return info

    import sapien

    if not hasattr(sapien.physx.PhysxRigidDynamicComponent, "max_depenetration_velocity"):
        raise RuntimeError("The stable profile requires PhysX max_depenetration_velocity")
    info.update(
        effective="stable",
        max_depenetration_velocity_m_s=MAX_DEPENETRATION_M_S,
        assets=assets,
        sapien_version=sapien.__version__,
    )
    load_actors = env.load_actors

    def load_with_contact_limits():
        result = load_actors()
        # RoboTwin rebuilds the scene on every reset. Apply before check_stable()
        # and before adding distractors. This limits penetration correction only.
        for body in env.scene.physx_system.rigid_dynamic_components:
            if body.entity.name in assets and not body.kinematic:
                body.max_depenetration_velocity = min(body.max_depenetration_velocity, MAX_DEPENETRATION_M_S)
        return result

    env.load_actors = load_with_contact_limits
    return info


class Client:
    def __init__(self, port):
        self.policy = WebsocketClientPolicy(host="127.0.0.1", port=port)
        self.metadata = self.policy.get_server_metadata()
        if self.metadata.get("policy") != "lingbot-vla-v2-robotwin":
            raise ValueError(f"Unexpected server on port {port}: {self.metadata}")
        self.reset = True


def reset_model(model):
    model.reset = True


def eval(env, model, observation):
    """RoboTwin callback. The StarVLA service returns joint-space actions."""
    cameras = observation["observation"]
    sample = {
        "image": [cameras[f"{name}_camera"]["rgb"] for name in ("head", "left", "right")],
        "state": np.asarray(observation["joint_action"]["vector"], dtype=np.float32),
        "lang": str(env.get_instruction()),
    }
    if model.reset:
        print(f"Instruction: {sample['lang']}")
    response = model.policy.predict_action({"examples": [sample], "reset": model.reset})
    if not response.get("ok"):
        raise RuntimeError(response)
    actions = np.asarray(response["data"]["actions"])
    if actions.shape != (model.metadata["chunk_size"], 14) or not np.isfinite(actions).all():
        raise ValueError(f"Invalid action chunk: {actions.shape}, finite={np.isfinite(actions).all()}")
    model.reset = False
    for i, action in enumerate(actions):
        if env.eval_success or env.take_action_cnt >= env.step_lim:
            break
        if i and env.eval_video_path is not None:
            env.get_obs()  # take_action records the cached frame, even within a chunk.
        env.take_action(action)


def run(args):
    # Run from ROBOTWIN_PATH. The official CLI hard-codes 100 episodes in main(),
    # but its evaluator exposes test_num and keeps expert filtering and scoring.
    from script import eval_policy as rt

    configs = Path("task_config")
    tasks = yaml.safe_load((configs / "_eval_step_limit.yml").read_text())
    names = list(tasks) if args.task == "all" else [args.task]
    if args.task != "all" and args.task not in tasks:
        raise ValueError(f"Unknown task {args.task}")
    if args.config == "demo_randomized" and not Path("assets/background_texture").is_dir():
        raise FileNotFoundError("Missing RoboTwin assets/background_texture")
    base = yaml.safe_load((configs / f"{args.config}.yml").read_text())
    if base["embodiment"] != ["aloha-agilex"]:
        raise ValueError("This checkpoint requires aloha-agilex")
    robot = yaml.safe_load((configs / "_embodiment_config.yml").read_text())["aloha-agilex"]["file_path"]
    camera = rt.get_camera_config(base["camera"]["head_camera_type"])
    model = Client(args.port)
    try:
        for task in names:
            out = args.output / task
            out.mkdir(parents=True)
            config = dict(
                base,
                task_name=task,
                task_config=args.config,
                policy_name="eval_robotwin",
                ckpt_setting="lingbot-vla-v2",
                left_robot_file=robot,
                right_robot_file=robot,
                dual_arm_embodied=True,
                head_camera_h=camera["h"],
                head_camera_w=camera["w"],
                left_embodiment_config=rt.get_embodiment_config(robot),
                right_embodiment_config=rt.get_embodiment_config(robot),
                eval_video_log=not args.no_video,
                eval_video_save_dir=None if args.no_video else out,
            )
            env = rt.class_decorator(task)
            physics = configure_physics(env, task, args.physics)
            print(f"RoboTwin physics [{task}] {physics}")
            next_seed, successes = rt.eval_policy(
                task,
                env,
                config,
                model,
                100000 * (1 + args.seed),
                test_num=args.episodes,
                video_size=f"{camera['w']}x{camera['h']}",
                instruction_type=args.instruction_type,
            )
            if not args.no_video:
                for i in range(args.episodes):
                    video = out / f"episode{i}.mp4"
                    if not video.exists() or not video.stat().st_size:
                        raise RuntimeError(f"Missing or empty video: {video}")
            result = dict(
                task=task,
                config=args.config,
                seed=args.seed,
                next_seed=next_seed,
                instruction_type=args.instruction_type,
                episodes=args.episodes,
                successes=successes,
                success_rate=successes / args.episodes,
                server=model.metadata,
                physics=physics,
            )
            (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
            print(result)
    finally:
        model.policy.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", default="click_bell", help="RoboTwin task name or all")
    parser.add_argument("--config", choices=["demo_clean", "demo_randomized"], default="demo_clean")
    parser.add_argument("--instruction-type", choices=["seen", "unseen"], default="unseen")
    parser.add_argument("--episodes", type=int, default=1, help="Number of episodes per task")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--physics",
        choices=["stable", "official"],
        default="stable",
        help="Limit PhysX penetration correction on bowl and basket tasks. Use official for upstream comparisons.",
    )
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    run(args)
