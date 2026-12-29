"""复用 ManiSkill 原生注册表，适配单场景异步策略与 LeRobot。"""
import importlib
import inspect
import re
from contextlib import contextmanager

import numpy as np

PICK = "StarVLA-PickPlace-v1"
_POLICIES = {}
_SOLVERS = {}
# ManiSkill 这两个便捷类自行传 robot_uids，不能在构造时再传一次。
_FIXED_ROBOTS = {"PickCubeSO100-v1": "so100", "PickCubeWidowXAI-v1": "widowxai"}


def _register(name, table):
    if not re.fullmatch(r"[A-Za-z_][\w-]*", name) or name in {"hold", "random", "replay"}:
        raise ValueError(f"无效或保留的策略名 {name}")

    def register(fn):
        for registered in (_POLICIES, _SOLVERS):
            if name in registered and (registered is not table or registered[name] is not fn):
                raise ValueError(f"策略名已注册 {name}")
        table[name] = fn
        return fn
    return register


def register_policy(name):
    """注册逐次接收观测并返回动作块的策略工厂。"""
    return _register(name, _POLICIES)


def register_solver(name):
    """注册整回合示范工厂 (env, cfg) -> (recorder, seed) -> dict。"""
    return _register(name, _SOLVERS)


def solver(name):
    return _SOLVERS.get(name)


def registry(modules=()):
    import mani_skill.envs  # noqa: F401
    from mani_skill.agents.registration import REGISTERED_AGENTS
    from mani_skill.utils.registration import REGISTERED_ENVS
    for module in modules:
        importlib.import_module(module)
    return REGISTERED_ENVS, REGISTERED_AGENTS


def _supported(spec):
    if spec.uid in _FIXED_ROBOTS:
        return [_FIXED_ROBOTS[spec.uid]]
    return spec.cls.SUPPORTED_ROBOTS


def catalog(modules=()):
    tasks, agents = registry(modules)
    from mani_skill.utils.scene_builder.registration import REGISTERED_SCENE_BUILDERS
    result = {
        "scenes": sorted(REGISTERED_SCENE_BUILDERS),
        "policies": sorted(["hold", "random", *_POLICIES]),
        "solvers": sorted(_SOLVERS),
        "tasks": {uid: dict(robots=_supported(spec), steps=spec.max_episode_steps,
                            assets=spec.asset_download_ids or [], module=spec.cls.__module__)
                  for uid, spec in sorted(tasks.items())},
        "robots": {uid: dict(assets=spec.asset_download_ids or [], module=spec.agent_cls.__module__)
                   for uid, spec in sorted(agents.items())},
    }
    for uid, spec in tasks.items():
        presets = getattr(spec.cls, "starvla_presets", None)
        if presets:
            result["tasks"][uid]["presets"] = presets
    return result


def create(env_id, *, modules=(), **kwargs):
    """原生入口保留 Gym 包装器、向量化、后端及场景参数。下载由用户单独执行。"""
    import gymnasium as gym
    from mani_skill.utils import assets
    tasks, agents = registry(modules)
    if env_id not in tasks:
        raise ValueError(f"未注册任务 {env_id}，检查 modules 或 --list")
    spec = tasks[env_id]
    requested = kwargs.get("robot_uids")
    required = list(spec.asset_download_ids or [])
    explicit = requested is not None
    supported = _supported(spec)
    if not explicit:
        param = inspect.signature(spec.cls.__init__).parameters.get("robot_uids")
        if len(supported or []) == 1:
            requested = supported[0]
        elif param and param.default is not inspect.Parameter.empty:
            requested = param.default
    if requested is not None and requested != "none":
        if isinstance(requested, list):
            requested = kwargs["robot_uids"] = tuple(requested)
        robots = requested if isinstance(requested, tuple) else (requested,)
        for uid in robots:
            if uid not in agents:
                raise ValueError(f"未注册机器人 {uid}")
            required.extend(agents[uid].asset_download_ids or [])
        if explicit and supported and requested not in supported:
            raise ValueError(f"{env_id} 支持 {supported}，收到 {requested}")
        if env_id in _FIXED_ROBOTS:
            kwargs.pop("robot_uids", None)
    for group in required:
        ids = (assets.expand_data_group_into_individual_data_source_ids(group)
               if group in assets.DATA_GROUPS else [group])
        if any(not assets.is_data_source_downloaded(i) for i in ids):
            raise FileNotFoundError(f"缺少资产，请先运行 python -m mani_skill.utils.download_asset {group}")
    return gym.make(env_id, **kwargs)


def build(cfg, camera=False):
    kwargs = dict(cfg.get("env_kwargs", {}))
    if cfg.get("robot"):
        kwargs["robot_uids"] = cfg["robot"]
    if cfg.get("control"):
        kwargs["control_mode"] = cfg["control"]
    sim = dict(kwargs.pop("sim_config", {}))
    for key, field in (("physics_hz", "sim_freq"), ("control_hz", "control_freq")):
        if key not in cfg.get("native_rates", ()):
            sim[field] = cfg[key]
    sensors = dict(kwargs.pop("sensor_configs", {}), width=cfg["size"], height=cfg["size"])
    tasks, _ = registry(cfg.get("modules", []))
    spec = tasks.get(cfg["env_id"])
    if spec and "none" in spec.cls.SUPPORTED_REWARD_MODES:
        kwargs.setdefault("reward_mode", "none")
    obs = "none" if spec and "none" in spec.cls.SUPPORTED_OBS_MODES and kwargs.get("reward_mode") in (
        "none", "sparse") else "state"
    wrapped = create(cfg["env_id"], modules=cfg.get("modules", []),
                     num_envs=1, sim_backend="physx_cpu", render_backend=cfg["render_device"],
                     sim_config=sim, sensor_configs=sensors, obs_mode="rgb" if camera else obs, **kwargs)
    env = wrapped.unwrapped
    return env


def agents(env):
    return getattr(env.agent, "agents", [env.agent])


def _array(t):
    return t.detach().cpu().numpy().reshape(-1)


def _tcp(agent):
    if hasattr(agent, "tcp_pose"):
        return agent.tcp_pose
    return getattr(getattr(agent, "tcp", None), "pose", None)


def state(env):
    # 先全部关节，再末端。禁止把物体或目标的真值泄漏给策略。
    arms = agents(env)
    values = [_array(a.robot.get_qpos()) for a in arms]
    values += [_array(pose.raw_pose) for a in arms if (pose := _tcp(a)) is not None]
    return np.concatenate(values).astype(np.float32, copy=False)


def _controllers(env):
    import gymnasium as gym
    if isinstance(env.single_action_space, gym.spaces.Dict):
        arms = [env.agent.agents_dict[k] for k in env.single_action_space.spaces]
    else:
        arms = [env.agent]
    for i, a in enumerate(arms):
        parts = getattr(a.controller, "controllers", {"main": a.controller})
        for key, c in parts.items():
            yield (f"arm{i}_" if len(arms)>1 else "")+key, c


def _robot_spec(agent, hz):
    """只为核对过的原生控制器发布物理语义。其他本体继续走原生路径。"""
    if agent.uid not in ("panda", "panda_wristcam", "piper_x"):
        return None
    from pathlib import Path
    from .robot.action import MODES, describe
    from .robot.embodiment import embodiment

    mode = agent.control_mode
    if mode not in MODES:
        return None
    robot = embodiment(agent.uid)
    if Path(agent.urdf_path).read_bytes() != robot.xml or agent.ee_link_name != robot.tcp:
        raise ValueError("仿真本体 URDF 或 TCP 与动作描述不一致")
    controllers = agent.controller.controllers
    if tuple(controllers) != ("arm", "gripper"):
        raise ValueError("控制器顺序应为 arm、gripper")
    arm, fingers = (controllers[k].config for k in controllers)
    if (tuple(j.name for j in agent.robot.active_joints) != robot.arm+robot.fingers
            or tuple(arm.joint_names) != robot.arm or tuple(fingers.joint_names) != robot.fingers):
        raise ValueError("仿真关节顺序与 URDF 描述不匹配")
    mimic = fingers.mimic[robot.fingers[1]]
    if (not fingers.normalize_action or fingers.use_delta or (fingers.lower, fingers.upper) != robot.finger_range
            or mimic["joint"] != robot.fingers[0] or mimic.get("multiplier", 1) != robot.mimic
            or mimic.get("offset", 0) != 0):
        raise ValueError("夹爪范围或双指联动不匹配")
    spec = describe(robot, mode, hz, _array(agent.robot.pose.raw_pose))
    delta = spec["reference"] != "absolute"
    if (arm.normalize_action != delta or arm.use_delta != delta
            or arm.use_target != (spec["reference"] == "previous_target")):
        raise ValueError("原生控制器的增量参考或缩放不匹配")
    if spec["space"] == "eef":
        if arm.ee_link != robot.tcp or arm.frame != "root_translation:root_aligned_body_rotation":
            raise ValueError("末端控制器坐标系不匹配")
        if delta and (arm.pos_lower, arm.pos_upper, arm.rot_lower, arm.rot_upper) != (-.1, .1, -.1, .1):
            raise ValueError("末端控制器增量比例不匹配")
    elif delta and (arm.lower, arm.upper) != (-.1, .1):
        raise ValueError("关节控制器增量比例不匹配")
    return spec


def validate_layout(meta):
    """按已核对的本体和原生控制器检查列顺序，避免两份元数据一起写错。"""
    from .robot.action import validate_spec

    spec = meta.get("robot_spec")
    mode = meta["actual_control"]
    robot = validate_spec(spec, meta["robot_type"], mode, meta["control_hz"])
    joints = [f"joint_{i+1}" for i in range(robot.qdim)]
    tcp = ["tcp_x", "tcp_y", "tcp_z", "qw", "qx", "qy", "qz"]
    width = robot.dof if spec["space"] == "joint" else 6
    actions = [[f"arm_{i}" for i in range(width)] + ["gripper_0"]]
    states = [joints+tcp, list(robot.arm+robot.fingers)+["x", "y", "z", "w", "qx", "qy", "qz"]]
    if spec["space"] == "joint":
        actions.append(list(robot.arm)+["grip"])
    if meta.get("env_id") == PICK and robot.uid in ("panda", "panda_wristcam"):
        states.append(joints[:-2]+["finger_l", "finger_r"]+tcp)
        if mode == "pd_ee_delta_pose":
            actions.append(["dx", "dy", "dz", "drx", "dry", "drz", "gripper"])
        elif mode == "pd_joint_pos":
            actions.append(joints[:robot.dof]+["gripper"])
    if meta.get("qdim", robot.qdim) != robot.qdim or meta["state_names"] not in states:
        raise ValueError("state_names 与本体关节、夹爪或末端顺序不匹配")
    if meta["action_names"] not in actions:
        raise ValueError("action_names 与原生控制器顺序不匹配")


def check_guard_version(cfg):
    if "ik_guard_version" in cfg:
        version = cfg["ik_guard_version"]
        if type(version) is not int or version != 1 or cfg.get("actual_control") != "pd_ee_delta_pose":
            raise ValueError("轨迹使用未知的末端控制保护版本或控制器")
        if not cfg.get("robot_spec"):
            raise ValueError("末端控制保护缺少本体描述")


def check_base(env, cfg):
    """版本 1 的数据要求固定基座。任务重置若改变外参，拒绝写出错误的目标。"""
    if "robot_spec" in cfg:
        from .robot.action import base_matrix
        from .robot.kinematics import pose_matrix
        actual = pose_matrix(_array(env.agent.robot.pose.raw_pose))
        expected = base_matrix(cfg["robot_spec"])
        if not np.allclose(actual, expected, atol=1e-6, rtol=0):
            raise ValueError("基座位姿已改变，不能沿用采集或训练时的本体描述")


@contextmanager
def guarded_ik(env, guard=None, cfg=None):
    """新末端策略与其回放共用同一限速器。原生控制器仅求解一次，失败时保持实测关节。"""
    if cfg is not None:
        check_guard_version(cfg)
    if guard is None and cfg is not None and "ik_guard_version" in cfg:
        from .robot.action import ActionCodec, ActionFormat, CommandGuard
        guard = CommandGuard(ActionCodec(cfg["robot_spec"], ActionFormat("eef")))
    if guard is None or guard.codec.fmt.space != "eef":
        yield guard
        return
    from time import perf_counter

    arm = env.agent.controller.controllers["arm"]
    solver = arm.kinematics
    original = solver.compute_ik
    overridden = "compute_ik" in vars(solver)

    def reject(reason):
        if reason:
            guard.report(reason, rejected=True)
        # ManiSkill 在 IK 返回 None 时保持当前实测值，下一步从实测关节重新限速。
        guard.last = None
        return None

    def checked(*args, **kwargs):
        start = perf_counter()
        result = original(*args, **kwargs)
        if perf_counter()-start > guard.codec.spec["dt"]:
            return reject("ik_timeout")
        if result is None:
            return reject("ik_failed")
        q = _array(result)
        if not np.isfinite(q).all():
            return reject("ik_nonfinite")
        if hasattr(solver, "pmodel"):
            # CPU Pinocchio 的关节链已按原生控制器排序，不额外建模或重复求逆解。
            chain = _array(kwargs["q0"][:, solver.pmodel_active_joint_indices]).copy()
            indices = _array(solver.pmodel_controlled_joint_indices)
            chain[indices] = q
            jac = solver.pmodel.compute_single_link_local_jacobian(chain, solver.end_link_idx)[:, indices]
            if not np.isfinite(jac).all() or np.linalg.svd(jac, compute_uv=False)[-1] < 1e-6:
                return reject("ik_singular")
        safe = guard.joint_goal(q, _array(arm.qpos))
        return reject(None) if safe is None else result.new_tensor(safe).reshape_as(result)

    solver.compute_ik = checked
    try:
        yield guard
    finally:
        if overridden:
            solver.compute_ik = original
        else:
            del solver.compute_ik


def configure(env, cfg):
    """从环境推断数据格式。只写入可序列化字段，不把仿真实例传到渲染进程。"""
    import gymnasium as gym
    space = gym.spaces.flatten_space(env.single_action_space)
    if cfg.pop("native_rates", ()):
        cfg.update(physics_hz=env.sim_freq, control_hz=env.control_freq)
        cfg["camera_hz"] = min(cfg["camera_hz"], cfg["control_hz"])
    names, qnames, tcp = [], [], []
    arms = agents(env)
    for i, a in enumerate(arms):
        prefix = f"arm{i}_" if len(arms)>1 else ""
        qnames += [prefix+f"joint_{j+1}" for j in range(a.robot.get_qpos().shape[-1])]
        if _tcp(a) is not None:
            tcp.extend(prefix+k for k in ("tcp_x", "tcp_y", "tcp_z", "qw", "qx", "qy", "qz"))
    for key, c in _controllers(env):
        names.extend(f"{key}_{j}" for j in range(c.single_action_space.shape[0]))
    if not isinstance(space, gym.spaces.Box) or space.shape != (len(names),) or not names:
        raise ValueError("异步动作块只支持连续 Box 或由 Box 组成的多机器人 Dict")
    cameras = cfg.get("cameras")
    if cameras is None:
        aliases = {"base_camera": "front", "hand_camera": "wrist"}
        cameras = {aliases.get(k, re.sub(r"\W", "_", k)): k for k in env._sensor_configs}
    if not isinstance(cameras, dict) or not cameras or any(
            not re.fullmatch(r"[\w-]+", k) or v not in env._sensor_configs for k, v in cameras.items()):
        raise ValueError(f"cameras 应将视角名映射到 {list(env._sensor_configs)}")
    # 旧数据集可能约定了专用字段名。只有相应任务可以覆盖通用布局。
    if hasattr(env, "starvla_fields"):
        qnames, names = env.starvla_fields(qnames, names)
        if len(names) != space.shape[0]:
            raise ValueError("任务定义的动作字段数与动作空间不符")
    cfg.update(robot_type="+".join(a.uid for a in arms), action_names=names,
               state_names=qnames+tcp, qdim=len(qnames), cameras=cameras,
               actual_control=env.agent.control_mode,
               controller_classes={k: f"{type(c).__module__}.{type(c).__qualname__}"
                                   for k, c in _controllers(env)})
    cfg.pop("robot_spec", None)
    if len(arms) == 1:
        spec = _robot_spec(arms[0], cfg["control_hz"])
        if spec is not None:
            cfg["robot_spec"] = spec
    if len(qnames+tcp) != state(env).size:
        raise ValueError("本体状态维度与关节、末端配置不符")
    if not cfg.get("instruction"):
        cfg["instruction"] = cfg["env_id"]


def check_interface(recorded, current):
    """训练、评测和动作重放共用字段约定。旧记录可能缺少控制器类名。"""
    for key in ("robot_type", "actual_control", "action_names", "state_names", "cameras", "controller_classes"):
        if key == "controller_classes" and key not in recorded:
            continue
        if key not in recorded or key not in current or recorded[key] != current[key]:
            raise ValueError(f"示范和运行环境的 {key} 不一致")
    check_guard_version(recorded)
    check_guard_version(current)
    if recorded.get("ik_guard_version") != current.get("ik_guard_version"):
        raise ValueError("示范和运行环境的 IK 保护版本不一致")
    if "robot_spec" in recorded:
        from .robot.action import base_matrix
        a, b = dict(recorded["robot_spec"]), dict(current.get("robot_spec") or {})
        if ("world_from_base" not in a or "world_from_base" not in b
                or not np.allclose(base_matrix(a), base_matrix(b), atol=1e-6, rtol=0)):
            raise ValueError("示范和运行环境的基座位姿不一致")
        del a["world_from_base"], b["world_from_base"]
        if a != b:
            raise ValueError("示范和运行环境的本体或控制器不一致")
    if list(recorded["cameras"]) != list(current["cameras"]):
        raise ValueError("示范和运行环境的相机顺序不一致")


def action_layout(env, cfg):
    """重置后从控制器计算初始保持动作。过期时只保持绝对目标，增量归零。"""
    import gymnasium as gym
    space = gym.spaces.flatten_space(env.single_action_space)
    neutral = np.zeros(space.shape, dtype=np.float32)
    keep = np.zeros(space.shape, dtype=bool)
    if "neutral_action" in cfg:
        neutral = np.asarray(cfg["neutral_action"], dtype=np.float32)
        indices = cfg.get("hold_indices", [])
        if not isinstance(indices, (tuple, list)) or any(
                type(i) is not int or not 0 <= i < len(keep) for i in indices):
            raise ValueError("hold_indices 必须是有效的动作下标")
        keep[indices] = True
    else:
        offset = 0
        for name, c in _controllers(env):
            n = c.single_action_space.shape[0]
            section = slice(offset, offset+n)
            offset += n
            if not n or getattr(c.config, "use_delta", False):
                continue
            kind = type(c).__name__
            if kind in ("PDJointPosController", "PDJointPosMimicController"):
                q = c.qpos[0]
                q = _array(q[getattr(c, "control_joint_indices", slice(None))])
                if c.config.normalize_action:
                    lo, hi = _array(c.action_space_low), _array(c.action_space_high)
                    q = 2*(q-lo)/np.maximum(hi-lo, 1e-8)-1
                neutral[section] = q
                keep[section] = True
            elif kind == "PDEEPoseController" and cfg.get("actual_control") == "pd_ee_pose" and "robot_spec" in cfg:
                from .robot.kinematics import pose_matrix, rotation_labels

                pose = pose_matrix(_array(c.ee_pose_at_base.raw_pose))
                neutral[section] = np.r_[pose[:3, 3], rotation_labels(pose[:3, :3], "euler_xyz")]
                keep[section] = True
            elif kind not in ("PDJointVelController", "PDBaseVelController", "PDBaseForwardVelController"):
                raise ValueError(f"{name} 的 {kind} 需要明确 neutral_action 与 hold_indices")
        if hasattr(env, "starvla_neutral"):
            env.starvla_neutral(neutral)
    if neutral.shape != space.shape or not np.isfinite(neutral).all():
        raise ValueError("neutral_action 与动作空间不匹配")
    return dict(neutral=neutral.clip(space.low, space.high), keep=keep, low=space.low, high=space.high)


@contextmanager
def clock_hooks(env, clock):
    """保留任务自己的物理回调，退出时恢复现场。"""
    before, after = env._before_simulation_step, env._after_simulation_step

    def pre():
        clock.wait()
        before()

    def post():
        after()
        clock.finish()

    env._before_simulation_step, env._after_simulation_step = pre, post
    try:
        yield
    finally:
        env._before_simulation_step, env._after_simulation_step = before, after


def step(env, action, cfg):
    # 只有明确支持末步判定的单臂任务才允许跳过逐步奖励和观测计算。
    if getattr(env, "starvla_fixed_horizon", False) and not cfg.get("stop_on_done", True):
        env._step_action(action)
        env._elapsed_steps += 1
        return {}
    import gymnasium as gym
    _, _, terminated, truncated, info = env.step(gym.spaces.unflatten(env.single_action_space, action))
    return dict(success=bool(info["success"].item()) if "success" in info else None,
                done=bool(terminated.item() or truncated.item()))


def factory(path):
    if path in _POLICIES:
        return _POLICIES[path]
    module, sep, attr = path.partition(":")
    if not sep:
        raise ValueError(f"未知策略 {path}，可选 {sorted(_POLICIES)} 或 package.module:factory")
    return getattr(importlib.import_module(module), attr)
