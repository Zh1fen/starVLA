"""单臂桌面抓放。目标托盘有实体底板和四周挡边。"""
import numpy as np
import sapien
import torch
from mani_skill.envs.tasks.tabletop.pick_cube import PickCubeEnv
from mani_skill.utils.building import actors

TRAY = np.array([0.0, 0.145, 0.025], dtype=np.float32)
TASK = "Pick up the red cube and place it in the green tray."


class PickPlace(PickCubeEnv):
    SUPPORTED_ROBOTS = ["panda_wristcam"]
    tick = None
    after_tick = None

    def _load_scene(self, options):
        super()._load_scene(options)
        for i, (x, y, z, a, b, c) in enumerate([
            (0, 0, .002, .076, .076, .002),
            (-.073, 0, .012, .003, .076, .012),
            (.073, 0, .012, .003, .076, .012),
            (0, -.073, .012, .07, .003, .012),
            (0, .073, .012, .07, .003, .012),
        ]):
            actors.build_box(self.scene, [a, b, c], [0.08, .6, .14, 1.],
                             name=f"tray_{i}", body_type="static",
                             initial_pose=sapien.Pose([x, float(TRAY[1])+y, z]))

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        xyz = self.cube.pose.sp.p.copy()
        xyz[0] *= .65
        xyz[1] = xyz[1] * .45 - .06
        self.cube.set_pose(sapien.Pose(xyz))
        self.goal_site.set_pose(sapien.Pose(TRAY))

    def evaluate(self):
        info = super().evaluate()
        delta = (self.cube.pose.p - torch.as_tensor(TRAY, device=self.device)).abs()
        inside = (delta[:, :2] < .047).all(dim=1) & (delta[:, 2] < .006)
        still = self.cube.is_static(lin_thresh=.025, ang_thresh=.25)
        info.update(is_obj_placed=inside, success=inside & still & ~info["is_grasped"])
        return info

    def _before_simulation_step(self):
        if self.tick:
            self.tick()

    def _after_simulation_step(self):
        if self.after_tick:
            self.after_tick()


def make(cfg, camera=False):
    return PickPlace(
        num_envs=1, robot_uids="panda_wristcam", robot_init_qpos_noise=0.,
        sim_backend="physx_cpu", render_backend=cfg["render_device"],
        sensor_configs=dict(width=cfg["size"], height=cfg["size"]),
        obs_mode="rgb" if camera else "state", control_mode=cfg["control"],
        sim_config=dict(sim_freq=cfg["physics_hz"], control_freq=cfg["control_hz"]),
        reward_mode="sparse",
    )


def state(env):
    # 不向学习策略提供物体真值。7 关节、2 指、TCP 的 xyz 和 wxyz。
    return np.concatenate((env.agent.robot.get_qpos()[0].numpy(),
                           env.agent.tcp.pose.raw_pose[0].numpy())).astype(np.float32)


def waypoints(cube):
    return [(cube, .14, 1, 35), (cube, .020, 1, 36), (cube, .020, -1, 24),
            (cube, .16, -1, 38), (TRAY, .16, -1, 48), (TRAY, .044, -1, 34),
            (TRAY, .044, 1, 22), (TRAY, .15, 1, 32)]


class Expert:
    """按物体初始位置生成笛卡尔轨迹，每次返回一段增量动作。"""
    def __init__(self, env, horizon):
        self.path = waypoints(env.cube.pose.sp.p.copy())
        self.horizon = horizon

    def __call__(self, obs):
        phase = obs["step"]
        pos = obs["state"][9:12].copy()
        actions = []
        for k in range(phase, phase+self.horizon):
            for goal, z, g, duration in self.path:
                if k < duration:
                    break
                k -= duration
            target = np.array([*goal[:2], z])
            delta = np.clip((target-pos)*.9, -.055, .055)
            pos += delta * .17
            actions.append([*(delta/.1), 0, 0, 0, g])
        return np.array(actions, dtype=np.float32)


class JointExpert:
    """按当前场景的真实初始位姿离线生成关节轨迹。"""
    def __init__(self, env, horizon):
        import json
        import os
        from pathlib import Path
        import subprocess
        import sys

        self.horizon = horizon
        python = os.getenv("MANISKILL_PLANNER_PYTHON",
                           Path(sys.prefix).with_name("maniskill-planner")/"bin/python")
        request = dict(urdf=str(env.agent.urdf_path), dt=env.control_timestep,
                       base=env.agent.robot.pose.raw_pose[0].tolist(),
                       qpos=env.agent.robot.get_qpos()[0].tolist(),
                       rotation=env.agent.tcp.pose.sp.q.tolist(),
                       path=[[float(goal[0]), float(goal[1]), z, g]
                             for goal, z, g, _ in waypoints(env.cube.pose.sp.p)])
        result = subprocess.run([python, "-I", str(Path(__file__).with_name("plan.py"))],
                                input=json.dumps(request), text=True, stdout=subprocess.PIPE,
                                timeout=90, check=True)
        self.plan = np.asarray(json.loads(result.stdout.strip().splitlines()[-1]), dtype=np.float32)

    def __call__(self, obs):
        idx = np.arange(self.horizon) + obs["step"]
        return self.plan[np.minimum(idx, len(self.plan)-1)]
