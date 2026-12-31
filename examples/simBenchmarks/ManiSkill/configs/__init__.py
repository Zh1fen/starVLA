"""定位内置配方，保留原 examples 目录下的命令行路径。"""
from pathlib import Path

import yaml

from starVLA.simulation import maniskill as ms
from starVLA.simulation.settings import mark_sources

CONFIG_DIR = Path(__file__).resolve().parent


def config_path(value):
    path = Path(value)
    if not path.exists() and path.resolve().parent == CONFIG_DIR.parent:
        moved = CONFIG_DIR / path.name
        if moved.is_file() and moved.suffix == ".yaml":
            return moved
    return path


DEFAULT_CONFIG = CONFIG_DIR / "panda.yaml"


def resolve_config(raw, overrides, *, replay_yaml=()):
    defaults = yaml.safe_load(DEFAULT_CONFIG.read_text())
    cfg = {**defaults, **raw, **overrides}
    cfg.setdefault("rgb_readback", "auto")
    cfg.setdefault("clock_wait", "sleep")
    cfg.setdefault("stop_on_done", cfg["env_id"] != ms.PICK)
    if cfg["env_id"] != ms.PICK:
        for key, default in dict(control=None, robot=None, policy="hold", instruction=None,
                                 mode="step", physics_hz=100, control_hz=20).items():
            if key not in overrides and key not in raw:
                cfg[key] = default
        if "steps" not in overrides and "steps" not in raw:
            spec = ms.load_registry(cfg.get("modules", []))[0].get(cfg["env_id"])
            cfg["steps"] = (spec.max_episode_steps if spec else None) or 100
    supplied = set(raw) | set(overrides)
    if "inference_hz" in supplied and "refresh" not in supplied:
        cfg.pop("refresh", None)
    keys = ("horizon", "action_hz", "control_hz", "physics_hz", "camera_hz", "inference_hz", "refresh", "steps")
    origin = "trajectory" if cfg["policy"] == "replay" else "yaml"
    # 轨迹物理参数先绑定，只有明确允许的渲染字段可从 YAML 替换。
    fields = cfg["config_sources"] = {
        k: ("cli" if k in overrides else "yaml" if k in replay_yaml else origin if k in raw else "default")
        for k in cfg}
    cfg["config_overrides"] = {k: dict(value=raw[k], source="yaml" if k in replay_yaml else origin)
                               for k in raw.keys() & overrides.keys() if raw[k] != overrides[k]}
    sources = cfg["timing_sources"] = {k: fields[k] for k in keys if k in cfg}
    # 有显式步数时以该预算为准。单独覆盖控制频率时保留任务原定秒数。
    default_rate = defaults["control_hz"] if cfg["env_id"] == ms.PICK else 20
    original = raw.get("control_hz", default_rate) if "steps" in raw else default_rate
    if "steps" not in overrides and original != cfg["control_hz"] and cfg["policy"] != "replay":
        from starVLA.simulation.scheduling import positive_int
        prev = positive_int("control_hz", original)
        now = positive_int("control_hz", cfg["control_hz"])
        steps = positive_int("steps", cfg["steps"])
        cfg["steps"] = (steps*now+prev-1)//prev
        sources["steps"] = "duration"
    mark_sources(cfg, "default")
    return cfg
