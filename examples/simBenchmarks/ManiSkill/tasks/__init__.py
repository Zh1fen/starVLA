"""内置任务和桌面本体适配。主进程和独立渲染进程共用 make。"""
import sys

import torch

from starVLA.simulation.maniskill import PICK, build

from ..experts import official, panda, piper_x, teleop  # 注册整回合专家
from ..robots.piper_x import PiperX, initialize_tabletop
from . import tabletop
from .pick_place import TASK, PickPlace  # 注册抓放环境并导出指令
from .tabletop import Tabletop

# 兼容旧 YAML 的策略路径和外部插件的 Tabletop 导入，避免重复注册本体。
_package = __package__.rpartition(".")[0]
sys.modules.setdefault(f"{_package}.piper_x", piper_x)
sys.modules.setdefault(f"{_package}.tabletop", tabletop)


def make(cfg, camera=False):
    if cfg.get("env_id", PICK) != PICK:
        return build(cfg, camera)
    options = dict(cfg, env_id=PICK)
    options["env_kwargs"] = {"reward_mode": "sparse", **cfg.get("env_kwargs", {})}
    env = build(options, camera)
    # 三种时钟模式都保留任务原生控制器。只预热逆解，不推进物理。
    if not camera and cfg["control"] == "pd_ee_delta_pose":
        zeros = torch.zeros((1, *env.single_action_space.shape), device=env.device)
        env.agent.set_action(zeros)
    return env


PIPER_X_PRESET = {
    "label": "PiPER X", "base": [-.38, 0], "control": "pd_joint_pos",
    "jitter": .018, "tolerance": .04,
    "cube": {"edge": .04, "place": 361, "lift": 361, "max_lift": .112},
}
Tabletop.register_robot(PiperX.uid, initialize=initialize_tabletop, expert=piper_x.PickExpert, preset=PIPER_X_PRESET)

PANDA_PRESET = {
    "label": "Panda", "base": [-.615, 0], "control": "pd_ee_delta_pose",
    "cube": {"edge": .04, "place": 300, "lift": 133, "max_lift": .16},
}
for uid in ("panda", "panda_wristcam"):
    Tabletop.register_robot(uid, expert=panda.panda_table_expert, preset=PANDA_PRESET)
