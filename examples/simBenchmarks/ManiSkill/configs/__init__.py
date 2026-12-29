"""定位内置配方，保留原 examples 目录下的命令行路径。"""
from pathlib import Path

import yaml

from starVLA.simulation import maniskill as ms

CONFIG_DIR = Path(__file__).resolve().parent


def config_path(value):
    path = Path(value)
    if not path.exists() and path.resolve().parent == CONFIG_DIR.parent:
        moved = CONFIG_DIR / path.name
        if moved.is_file() and moved.suffix == ".yaml":
            return moved
    return path


DEFAULT_CONFIG = CONFIG_DIR / "panda.yaml"


def resolve_config(raw, overrides):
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
    sources = cfg["timing_sources"] = {k: "cli" if k in overrides else origin if k in raw else "default"
                                       for k in keys if k in cfg}
    # 有显式步数时以该预算为准。单独覆盖控制频率时保留任务原定秒数。
    if "control_hz" in overrides and "steps" not in overrides:
        original = raw.get("control_hz", defaults["control_hz"] if cfg["env_id"] == ms.PICK else 20)
    elif cfg["env_id"] == ms.PICK and "control_hz" in raw and "steps" not in supplied:
        original = defaults["control_hz"]
    else:
        original = cfg["control_hz"]
    if original != cfg["control_hz"]:
        from starVLA.simulation.scheduling import positive_int
        prev = positive_int("control_hz", original)
        now = positive_int("control_hz", cfg["control_hz"])
        steps = positive_int("steps", cfg["steps"])
        cfg["steps"] = (steps*now+prev-1)//prev
        sources["steps"] = "duration"
    return cfg
