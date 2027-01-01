"""可配置的单臂桌面任务。用原生 TableSceneBuilder 和 ActorBuilder 装配。"""
from pathlib import Path

import numpy as np
import sapien
import torch
from mani_skill.envs.tasks.tabletop.pick_cube import PickCubeEnv
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose

from starVLA.simulation.maniskill import register_policy


def build_object(scene, spec, name, pose, body="dynamic"):
    """尺寸单位为米。网格原点与碰撞体共用局部位姿，凹形物体可提供多个凸件。"""
    builder = scene.create_actor_builder()
    builder.initial_pose = pose
    material = sapien.render.RenderMaterial(base_color=spec.get("color", [.09, .44, .95, 1.]))
    offset = sapien.Pose(spec.get("offset", [0, 0, 0]), spec.get("rotation", [1, 0, 0, 0]))
    density = float(spec.get("density", 600))
    friction = float(spec.get("friction", .7))
    if density <= 0 or friction < 0:
        raise ValueError("密度必须为正，摩擦系数不能为负")
    physical = sapien.physx.PhysxMaterial(friction, friction, 0.)
    collision = dict(material=physical, density=density, pose=offset)
    shape = spec.get("shape", "box")
    if shape == "mesh":
        root = Path(spec.get("root", ".")).expanduser()
        scale = np.broadcast_to(spec.get("scale", 1.), (3,)).tolist()
        visual = str((root/spec["visual"]).resolve(strict=True))
        builder.add_visual_from_file(filename=visual, scale=scale, pose=offset)
        files = spec.get("collision")
        if not files and body != "visual":
            raise ValueError("可交互网格必须提供 collision，支持一个或多个凸碰撞网格")
        for part in ([files] if isinstance(files, str) else files or []):
            builder.add_convex_collision_from_file(filename=str((root/part).resolve(strict=True)),
                                                   scale=scale, **collision)
    elif shape in ("box", "sphere"):
        dims = dict(half_size=spec["half_size"]) if shape == "box" else dict(radius=spec["radius"])
        getattr(builder, f"add_{shape}_visual")(**dims, material=material, pose=offset)
        if body != "visual":
            getattr(builder, f"add_{shape}_collision")(**dims, **collision)
    else:
        raise ValueError(f"未知几何类型 {shape}")
    if body not in ("visual", "static", "dynamic"):
        raise ValueError(f"未知刚体类型 {body}")
    return (builder.build_dynamic if body == "dynamic" else builder.build_static)(name=name)


@register_env("StarVLA-Tabletop-v1", max_episode_steps=150)
class Tabletop(PickCubeEnv):
    SUPPORTED_ROBOTS = ["panda", "panda_wristcam", "so100", "fetch"]
    SUPPORTED_REWARD_MODES = ["sparse", "none"]
    starvla_fixed_horizon = True
    starvla_presets = {"so100": {"spawn": [-.48, -.05], "goal": [-.48, .07]}}
    _table_adapters = {}

    @classmethod
    def register_robot(cls, uid, *, initialize=None, expert=None, preset=None):
        """本体模块提供额外的桌面初始化和专家。原生本体可沿用场景默认初始化。"""
        if uid in cls._table_adapters:
            raise ValueError(f"桌面本体重复注册 {uid}")
        if (preset or {}).get("cube") and not callable(expert):
            raise ValueError("方块示范预设需要配套专家")
        if any(fn is not None and not callable(fn) for fn in (initialize, expert)):
            raise TypeError("初始化函数和专家工厂必须可调用")
        if uid not in cls.SUPPORTED_ROBOTS:
            if initialize is None:
                raise ValueError(f"新本体 {uid} 需要桌面初始化函数")
            cls.SUPPORTED_ROBOTS.append(uid)
        cls._table_adapters[uid] = (initialize, expert)
        if preset is not None:
            cls.starvla_presets[uid] = preset

    def __init__(self, *args, item=None, props=(), spawn=(0., -.08, .02), jitter=(0., 0.),
                 goal=(0., .14, .02), objective="place", tolerance=.055, **kwargs):
        if objective not in ("place", "push", "lift") or tolerance <= 0:
            raise ValueError("请指定 place、push 或 lift 和正的容差")
        self.item = item or dict(shape="box", half_size=[.02]*3)
        self.props = props
        self.spawn, self.jitter, self.goal = spawn, jitter, goal
        self.objective, self.tolerance = objective, tolerance
        kwargs.setdefault("robot_init_qpos_noise", 0.)
        super().__init__(*args, **kwargs)

    def _load_scene(self, options):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        self.cube = build_object(self.scene, self.item, "item", sapien.Pose(self.spawn))
        for i, spec in enumerate(self.props):
            build_object(self.scene, spec, f"prop_{i}", sapien.Pose(spec["position"]), spec.get("body", "static"))
        self.goal_site = actors.build_sphere(self.scene, radius=.01, color=[0, 1, 0, 1],
                                            name="goal_site", add_collision=False, body_type="kinematic",
                                            initial_pose=sapien.Pose(self.goal))
        self._hidden_objects.append(self.goal_site)
        if self.objective != "lift":
            actors.build_red_white_target(self.scene, radius=self.tolerance, thickness=.0001,
                                          name="goal_region", body_type="static", add_collision=False,
                                          initial_pose=sapien.Pose([*self.goal[:2], .00015],
                                                                   [.70710678, 0, .70710678, 0]))

    def _initialize_episode(self, env_idx, options):
        self.table_scene.initialize(env_idx)
        initialize, _ = self._table_adapters.get(self.robot_uids, (None, None))
        if initialize is not None:
            initialize(self.agent, env_idx)
        if not hasattr(self, "was_lifted"):
            self.was_lifted = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.was_lifted[env_idx] = False
        xyz = torch.tensor(self.spawn, device=self.device, dtype=torch.float32).repeat(len(env_idx), 1)
        xyz[:, :2] += (torch.rand((len(env_idx), 2), device=self.device)*2-1)*torch.tensor(
            self.jitter, device=self.device)
        self.cube.set_pose(Pose.create_from_pq(p=xyz))
        goal = torch.tensor(self.goal, device=self.device, dtype=torch.float32).expand(len(env_idx), -1)
        self.goal_site.set_pose(Pose.create_from_pq(p=goal))

    def evaluate(self):
        pos = self.cube.pose.p
        grasped = self.agent.is_grasping(self.cube)
        dist = torch.linalg.norm(pos[:, :2]-self.goal_site.pose.p[:, :2], dim=1)
        on_goal = (dist <= self.tolerance) & ((pos[:, 2]-self.goal[2]).abs() < .012)
        if self.objective == "lift":
            success = grasped & (pos[:, 2] >= self.goal[2])
        else:
            success = on_goal & ~grasped & self.cube.is_static(lin_thresh=.025, ang_thresh=.25)
            if self.objective == "push":
                success = success & ~self.was_lifted
        return dict(success=success, is_grasped=grasped, is_obj_placed=on_goal,
                    is_robot_static=self.agent.is_static(.2))

    def starvla_outcome(self):
        """评测用原始判定量。只在控制环结束后读取，不送给策略。"""
        return dict(rule="tabletop", objective=self.objective, position=self.cube.pose.p[0].tolist(),
                    goal=self.goal_site.pose.p[0].tolist(), tolerance=self.tolerance,
                    grasped=bool(self.agent.is_grasping(self.cube).item()),
                    still=bool(self.cube.is_static(lin_thresh=.025, ang_thresh=.25).item()),
                    lifted=bool(self.was_lifted.item()))

    def _after_simulation_step(self):
        super()._after_simulation_step()
        if self.objective == "push":
            self.was_lifted |= self.cube.pose.p[:, 2] > self.spawn[2]+.025


@register_policy("table")
def table_expert(env, cfg):
    if not isinstance(env, Tabletop):
        raise ValueError("table 专家仅适用于 StarVLA-Tabletop-v1")
    _, expert = env._table_adapters.get(env.robot_uids, (None, None))
    if expert is None:
        raise ValueError(f"{env.robot_uids} 未提供桌面专家，请指定自定义策略或使用 hold 预览")
    return expert(env, cfg)
