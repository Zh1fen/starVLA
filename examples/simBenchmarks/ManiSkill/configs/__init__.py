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
    return cfg
