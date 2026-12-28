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
