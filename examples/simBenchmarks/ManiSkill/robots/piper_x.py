"""AgileX PiPER X，官方六轴本体和 AGX 平行夹爪。仅用于仿真。"""
import numpy as np
import sapien
import torch
from mani_skill.agents.base_agent import BaseAgent, Keyframe
from mani_skill.agents.controllers import (
    PDJointPosControllerConfig, PDJointPosMimicControllerConfig, PDEEPoseControllerConfig,
)
from mani_skill.agents.registration import register_agent
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils

from ..tools.prepare_piper_x import OUTPUT


@register_agent()
class PiperX(BaseAgent):
    uid = "piper_x"
    urdf_path = str((OUTPUT/"piper_x.urdf").absolute())
    arm_joint_names = [f"joint{i}" for i in range(1, 7)]
    gripper_joint_names = ["gripper_joint1", "gripper_joint2"]
    ee_link_name = "tcp"
    keyframes = dict(rest=Keyframe(
        qpos=np.array([0., 1.876766, -1.648677, 1.429799, 0., 0., .04, -.04]),
        pose=sapien.Pose([-.38, 0, 0])))
    urdf_config = dict(
        _materials=dict(pad=dict(static_friction=1.6, dynamic_friction=1.4, restitution=0.)),
        link={k: dict(material="pad", patch_radius=.009, min_patch_radius=.005)
              for k in ("gripper_link1", "gripper_link2")})

    def _load_articulation(self, *args, **kwargs):
        if not (OUTPUT/"piper_x.urdf").is_file():
            raise FileNotFoundError("请先按 ManiSkill README 准备 PiPER X 资产")
        super()._load_articulation(*args, **kwargs)

    @property
    def _controller_configs(self):
        arm = dict(joint_names=self.arm_joint_names, stiffness=1000., damping=85., force_limit=100.)
        def pair(controller):
            fingers = PDJointPosMimicControllerConfig(
                self.gripper_joint_names, lower=0., upper=.05, stiffness=1300., damping=45.,
                force_limit=10., normalize_action=True,
                mimic={"gripper_joint2": dict(joint="gripper_joint1", multiplier=-1.)})
            return dict(arm=controller, gripper=fingers)
        return dict(
            pd_joint_delta_pos=pair(PDJointPosControllerConfig(**arm, lower=-.1, upper=.1, use_delta=True)),
            pd_joint_pos=pair(PDJointPosControllerConfig(**arm, lower=None, upper=None, normalize_action=False)),
            pd_ee_delta_pose=pair(PDEEPoseControllerConfig(**arm, ee_link=self.ee_link_name,
                urdf_path=self.urdf_path, pos_lower=-.1, pos_upper=.1, rot_lower=-.1, rot_upper=.1)))

    def _after_init(self):
        self.tcp = self.robot.links_map[self.ee_link_name]
        self.fingers = [self.robot.links_map[f"gripper_link{i}"] for i in (1, 2)]

    @property
    def _sensor_configs(self):
        # 虚拟腕部 RGB，外参相对夹爪基座，非真机标定。
        return [CameraConfig("hand_camera", sapien_utils.look_at([.075, 0, .016], [0, 0, .158]),
                             128, 128, 1.48, .01, 5., mount=self.robot.links_map["gripper_base"])]

    @property
    def tcp_pose(self):
        return self.tcp.pose

    def is_static(self, threshold=.2):
        return self.robot.get_qvel()[:, :6].abs().amax(1) <= threshold

    def is_grasping(self, object, min_force=.4, max_angle=85):
        # 双指受到的反力分别指向夹爪基座的 -Y 和 +Y。
        axis = self.robot.links_map["gripper_base"].pose.to_transformation_matrix()[:, :3, 1]
        checks = []
        for sign, link in zip((-1, 1), self.fingers):
            force = self.scene.get_pairwise_contact_forces(link, object)
            norm = torch.linalg.vector_norm(force, dim=1)
            checks.append((norm >= min_force) & ((force*axis).sum(1)*sign >= norm*np.cos(np.deg2rad(max_angle))))
        return checks[0] & checks[1]


def initialize_tabletop(agent, env_idx):
    rest = agent.keyframes["rest"]
    agent.reset(np.tile(rest.qpos, (len(env_idx), 1)))
    agent.robot.set_pose(rest.pose)
