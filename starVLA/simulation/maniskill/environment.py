"""单场景 ManiSkill 后端。所有原生控制器和物理回调只在这里接入。"""
import re
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import sys

import numpy as np

from ..environment import StepResult
from ..settings import mark_sources
from ..robot.embodiment import check_guard_version
from .registry import create, factory, load_registry


def build(cfg, camera=False):
    # Linux 上反复建场后首次导入 PyArrow 25.0.1 可使 libarrow 的 jemalloc 线程崩溃。
    # ACT 和 LeRobot 都可能间接加载它。主场景先初始化，独立渲染进程保持轻量。
    if sys.platform == "linux" and not camera and str(cfg["render_device"]).startswith("sapien_cuda"):
        try:
            import pyarrow  # noqa: F401
        except ModuleNotFoundError as exc:
            if exc.name != "pyarrow":
                raise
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
    tasks, _ = load_registry(cfg.get("modules", []))
    spec = tasks.get(cfg["env_id"])
    if spec and "none" in spec.cls.SUPPORTED_REWARD_MODES:
        kwargs.setdefault("reward_mode", "none")
    obs = "none" if spec and "none" in spec.cls.SUPPORTED_OBS_MODES and kwargs.get("reward_mode") in (
        "none", "sparse") else "state"
    wrapped = create(cfg["env_id"], modules=cfg.get("modules", []),
                     num_envs=1, sim_backend="physx_cpu", render_backend=cfg["render_device"],
                     sim_config=sim, sensor_configs=sensors, obs_mode="rgb" if camera else obs, **kwargs)
    env = wrapped.unwrapped
    # 原生物理钩子需要裸环境。保留 TimeLimitWrapper 的实际时限，包括 gym.make 覆盖值。
    env._starvla_max_episode_steps = getattr(wrapped, "_max_episode_steps", getattr(spec, "max_episode_steps", None))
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
    from ..robot.action import MODES, describe
    from ..robot.embodiment import embodiment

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


def check_base(env, cfg):
    """版本 1 的数据要求固定基座。任务重置若改变外参，拒绝写出错误的目标。"""
    if "robot_spec" in cfg:
        from ..robot.action import base_matrix
        from ..robot.kinematics import pose_matrix
        actual = pose_matrix(_array(env.agent.robot.pose.raw_pose))
        expected = base_matrix(cfg["robot_spec"])
        if not np.allclose(actual, expected, atol=1e-6, rtol=0):
            raise ValueError("基座位姿已改变，不能沿用采集或训练时的本体描述")


@contextmanager
def _overrides(obj, **methods):
    """退出时还原原本的实例方法，类方法交还给描述符。"""
    with ExitStack() as stack:
        for key, value in methods.items():
            if key in vars(obj):
                stack.callback(setattr, obj, key, vars(obj)[key])
            else:
                stack.callback(delattr, obj, key)
            setattr(obj, key, value)
        yield


@contextmanager
def guarded_ik(env, guard=None, cfg=None, *, after_reset=False):
    """新末端策略与其回放共用同一限速器。原生控制器仅求解一次，失败时保持实测关节。"""
    if cfg is not None:
        check_guard_version(cfg)
    if guard is None and cfg is not None and "ik_guard_version" in cfg:
        from ..robot.action import ActionCodec, ActionFormat, CommandGuard
        guard = CommandGuard(ActionCodec(cfg["robot_spec"], ActionFormat("eef")))
    if guard is None or guard.codec.fmt.space != "eef":
        yield guard
        return
    if not after_reset:
        with _guard_solver(env, guard):
            yield guard
        return

    # replay_cpu_sim 内部调用 reset，可能重建机器人。旧求解器必须先解绑。
    reset = env.reset
    bound = False
    with ExitStack() as solver:
        def rebind(*args, **kwargs):
            nonlocal bound
            solver.close()
            result = reset(*args, **kwargs)
            if cfg is not None:
                check_base(env, cfg)
            guard.last = None
            solver.enter_context(_guard_solver(env, guard))
            bound = True
            return result

        with _overrides(env, reset=rebind):
            yield guard
            if not bound:
                raise RuntimeError("官方回放未执行 reset，无法确认 IK 保护")


@contextmanager
def _guard_solver(env, guard):
    from time import perf_counter

    arm = env.agent.controller.controllers["arm"]
    solver = arm.kinematics
    original = solver.compute_ik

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

    with _overrides(solver, compute_ik=checked):
        yield


def _warmup_ik(arm):
    """在控制计时之前加载原生逆解路径。只查询当前位姿，不写入任何驱动目标。"""
    pose = arm.ee_pose_at_base
    result = arm.kinematics.compute_ik(
        pose=pose, q0=arm.articulation.get_qpos().clone(), is_delta_pose=False,
        current_pose=pose, solver_config=arm.config.delta_solver_config,
    )
    return result is not None and bool(np.isfinite(_array(result)).all())


def configure(env, cfg):
    """从环境推断数据格式。只写入可序列化字段，不把仿真实例传到渲染进程。"""
    import gymnasium as gym
    space = gym.spaces.flatten_space(env.single_action_space)
    native = cfg.pop("native_rates", ())
    if native:
        sources = cfg["timing_sources"] = dict(cfg.get("timing_sources", {}))
        for key, actual in (("physics_hz", env.sim_freq), ("control_hz", env.control_freq)):
            if key in native:
                cfg[key] = actual
                sources[key] = "environment"
        if cfg["camera_hz"] > cfg["control_hz"] and sources.get("camera_hz") not in ("yaml", "cli"):
            cfg["camera_hz"] = cfg["control_hz"]
            sources["camera_hz"] = "environment"
    if cfg["physics_hz"] != env.sim_freq or cfg["control_hz"] != env.control_freq:
        raise ValueError("实际仿真频率或控制频率与配置不符")
    if "refresh" in cfg or "inference_hz" in cfg:
        from ..scheduling import validate_rates
        validate_rates(cfg, check_window=False)  # 策略可能在场景重置后才声明动作采样率。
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
    cfg.pop("ik_warmup_ok", None)
    if len(arms) == 1:
        spec = _robot_spec(arms[0], cfg["control_hz"])
        if spec is not None:
            cfg["robot_spec"] = spec
            if spec["space"] == "eef":
                cfg["ik_warmup_ok"] = _warmup_ik(arms[0].controller.controllers["arm"])
    if len(qnames+tcp) != state(env).size:
        raise ValueError("本体状态维度与关节、末端配置不符")
    if not cfg.get("instruction"):
        cfg["instruction"] = cfg["env_id"]
        mark_sources(cfg, "environment", "instruction")
    mark_sources(cfg, "environment", "robot_type", "state_names", "action_names", "actual_control",
                 "qdim", "controller_classes", "robot_spec", "ik_warmup_ok")
    if cfg.get("config_sources", {}).get("cameras", "derived") == "derived":
        mark_sources(cfg, "environment", "cameras")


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
                from ..robot.kinematics import pose_matrix, rotation_labels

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

    after_control = getattr(env, "_after_control_step", None)
    pending_tick = None

    def post():
        nonlocal pending_tick
        after()
        if after_control is None:
            clock.finish()
        else:
            pending_tick = clock.finish(defer_boundary=True)

    def control_done():
        nonlocal pending_tick
        after_control()
        # 末子步的曝光必须包含任务在控制步末更新的标记、相机和外观。
        if pending_tick is not None:
            clock.capture(pending_tick)
            pending_tick = None

    hooks = {"_before_simulation_step": pre, "_after_simulation_step": post}
    if after_control is not None:
        hooks["_after_control_step"] = control_done
    with _overrides(env, **hooks):
        yield


def step(env, action, cfg):
    # 只有明确支持末步判定的单臂任务才允许跳过逐步奖励和观测计算。
    fixed = getattr(env, "__dict__", {}).get("starvla_fixed_horizon", vars(type(env)).get("starvla_fixed_horizon"))
    # configure 只支持连续 Box 或由 Box 组成的多臂 Dict，后者的 shape 为 None。
    if fixed is True and not cfg.get("stop_on_done", True) and env.single_action_space.shape is not None:
        env._step_action(action)
        env._elapsed_steps += 1
        success, terminated, truncated = None, False, False
    else:
        import gymnasium as gym
        _, _, term, trunc, info = env.step(gym.spaces.unflatten(env.single_action_space, action))
        success = bool(info["success"].item()) if "success" in info else None
        terminated, truncated = bool(term.item()), bool(trunc.item())
    limit = getattr(env, "_starvla_max_episode_steps", None)
    if limit is not None:
        truncated = truncated or env.elapsed_steps.item() >= limit
    return StepResult(success, terminated, truncated)


class Environment:
    """主进程持有原生场景。录制时 RecordEpisode 接管场景的关闭。"""

    def __init__(self, raw, cfg):
        self.raw = raw
        self.cfg = cfg

    def reset(self, seed, options=None):
        self.raw.reset(seed=seed, options=deepcopy(options))

    def observe(self):
        return state(self.raw)

    def action_layout(self):
        return action_layout(self.raw, self.cfg)

    @contextmanager
    def bind(self, clock, guard):
        if guard or "ik_guard_version" in self.cfg:
            check_base(self.raw, self.cfg)
        with guarded_ik(self.raw, guard, self.cfg) as active, clock_hooks(self.raw, clock):
            yield active

    def step(self, action):
        return step(self.raw, action, self.cfg)

    def success(self):
        result = self.raw.evaluate()
        return bool(result["success"].item()) if "success" in result else None

    def capture_render_state(self, tick):
        from .rendering import snapshot
        return snapshot(self.raw, tick, self.cfg["cameras"].values())

    def close(self):
        self.raw.close()


def controller_for(env, cfg, seed):
    name = cfg["policy"]
    if name == "hold":
        action = action_layout(env, cfg)["neutral"]
        return lambda obs: np.tile(action, (cfg["horizon"], 1))
    if name == "random":
        import gymnasium as gym
        space = gym.spaces.flatten_space(env.single_action_space)
        space.seed(seed)
        return lambda obs: np.stack([space.sample() for _ in range(cfg["horizon"])])
    return factory(name)(env, cfg)
