"""复用 ManiSkill 原生注册表，适配单场景异步策略与 LeRobot。"""
import importlib
import inspect
import re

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


def load_registry(modules=()):
    import mani_skill.envs  # noqa: F401
    from mani_skill.agents.registration import REGISTERED_AGENTS
    from mani_skill.utils.registration import REGISTERED_ENVS
    if not isinstance(modules, (list, tuple)):
        raise ValueError("modules 必须是模块名列表")
    for module in modules:
        if not isinstance(module, str) or not all(part.isidentifier() for part in module.split(".")):
            raise ValueError(f"无效的插件模块名 {module!r}")
        try:
            importlib.import_module(module)
        except ImportError as exc:
            raise ImportError(f"无法加载 --module {module}，检查插件及其依赖 ({exc})") from exc
    return REGISTERED_ENVS, REGISTERED_AGENTS


def _supported(spec):
    if spec.uid in _FIXED_ROBOTS:
        return [_FIXED_ROBOTS[spec.uid]]
    return spec.cls.SUPPORTED_ROBOTS


def catalog(modules=()):
    tasks, agents = load_registry(modules)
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
    tasks, agents = load_registry(modules)
    if env_id not in tasks:
        raise ValueError(f"未注册任务 {env_id}，检查 --module 或 --list")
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
                raise ValueError(f"未注册机器人 {uid}，检查 --module 或 --list")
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


def factory(path):
    if path in _POLICIES:
        return _POLICIES[path]
    module, sep, attr = path.partition(":")
    if not sep:
        raise ValueError(f"未知策略 {path}，可选 {sorted(_POLICIES)} 或 package.module:factory")
    return getattr(importlib.import_module(module), attr)
