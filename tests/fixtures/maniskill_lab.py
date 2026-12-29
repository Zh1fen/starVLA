"""外部插件测试用例。独立加载本体、桌面任务、逐步策略和整回合专家。"""
import numpy as np
import sapien
from mani_skill.agents.registration import register_agent
from mani_skill.agents.robots.panda.panda_wristcam import PandaWristCam
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env

from examples.simBenchmarks.ManiSkill.tasks.tabletop import Tabletop
from starVLA.simulation.maniskill import action_layout, register_policy, register_solver
from starVLA.simulation.scheduling import ActionSpec, Scheduler


@register_agent()
class LabArm(PandaWristCam):
    uid = "starvla_lab_arm"


def initialize(agent, env_idx):
    agent.reset(np.array([[0., .39, 0., -1.96, 0., 2.36, -.78, .04, .04]]))
    agent.robot.set_pose(sapien.Pose([-.615, 0, 0]))


@register_env("StarVLA-Lab-v1", max_episode_steps=8)
class LabTask(Tabletop):
    SUPPORTED_ROBOTS = [LabArm.uid]
    _table_adapters = {}
    starvla_fixed_horizon = False

    def _load_scene(self, options):
        super()._load_scene(options)
        self.starvla_scene_version = options.get("version", 0)
        self.blocker = actors.build_box(self.scene, [.05]*3, [.08, .08, .08, 1.],
                                        name="occluder", body_type="kinematic", add_collision=False,
                                        initial_pose=sapien.Pose([.3, .8, .2]))
        if self.starvla_scene_version:
            actors.build_box(self.scene, [.03]*3, [0., .8, 0., 1.], name="extra",
                             body_type="kinematic", add_collision=False,
                             initial_pose=sapien.Pose([0., -.17, .03]))

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        self.blocker.set_pose(sapien.Pose([.3, .8, .2]))
        self.paint([.9, .01, .01, 1.])

    def paint(self, rgba):
        self.rgba = list(rgba)
        body = self.cube._objs[0].find_component_by_type(sapien.render.RenderBodyComponent)
        body.render_shapes[0].material.base_color = self.rgba

    def starvla_visual_state(self, tick):
        return dict(color=self.rgba, tick=tick)

    def starvla_apply_visual_state(self, payload, tick):
        assert tick == payload["tick"]
        self.paint(payload["color"])

    def starvla_rebuild_scene(self, version, payload):
        self.reset(seed=42, options=dict(reconfigure=True, version=version))

    def evaluate(self):
        # 只验证静止物体在桌面上的短程保持与可重放性。
        pos = self.cube.pose.p
        info = super().evaluate()
        info["success"] = (pos[:, 2] > .01) & (pos[:, 2] < .04) & (pos[:, 0].abs() < .05)
        return info


LabTask.register_robot(LabArm.uid, initialize=initialize)


@register_policy("lab_steps")
def policy(env, cfg):
    hold = action_layout(env, cfg)["neutral"]
    def predict(obs):
        return np.tile(hold, (5, 1))

    predict.action_spec = ActionSpec(5, cfg["control_hz"]//2, len(hold))
    return predict


class LabScheduler(Scheduler):
    def request(self, k, busy):
        return not busy and k % 2 == 0


@register_solver("lab_episode")
def solver(env, cfg):
    def run(rec, seed):
        rec.reset(seed=seed)
        hold = action_layout(env, cfg)["neutral"]
        for _ in range(cfg["steps"]):
            rec.step(hold)
        return dict(ok=True)
    return run
