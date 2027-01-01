"""单臂桌面抓放。目标托盘有实体底板和四周挡边。"""
import numpy as np
import sapien
import torch
from mani_skill.envs.tasks.tabletop.pick_cube import PickCubeEnv
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from starVLA.simulation.maniskill import PICK

TRAY = np.array([0.0, 0.145, 0.025], dtype=np.float32)
TASK = "Pick up the red cube and place it in the green tray."


@register_env(PICK, max_episode_steps=300, robot_uids="panda_wristcam", robot_init_qpos_noise=0.)
class PickPlace(PickCubeEnv):
    SUPPORTED_ROBOTS = ["panda_wristcam"]
    starvla_fixed_horizon = True

    def starvla_fields(self, joints, actions):
        # 保持原有 Panda 示范和权重的字段协议。
        joints[-2:] = ["finger_l", "finger_r"]
        if self.agent.control_mode == "pd_ee_delta_pose":
            actions = ["dx", "dy", "dz", "drx", "dry", "drz", "gripper"]
        elif self.agent.control_mode == "pd_joint_pos":
            actions = joints[:7] + ["gripper"]
        return joints, actions

    @staticmethod
    def starvla_neutral(neutral):
        neutral[-1] = 1.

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

    def starvla_outcome(self):
        return dict(rule="tray", position=self.cube.pose.p[0].tolist(), goal=list(map(float, TRAY)),
                    grasped=bool(self.agent.is_grasping(self.cube).item()),
                    still=bool(self.cube.is_static(lin_thresh=.025, ang_thresh=.25).item()))

    def evaluate(self):
        info = super().evaluate()
        delta = (self.cube.pose.p - torch.as_tensor(TRAY, device=self.device)).abs()
        inside = (delta[:, :2] < .047).all(dim=1) & (delta[:, 2] < .006)
        still = self.cube.is_static(lin_thresh=.025, ang_thresh=.25)
        info.update(is_obj_placed=inside, success=inside & still & ~info["is_grasped"])
        return info
