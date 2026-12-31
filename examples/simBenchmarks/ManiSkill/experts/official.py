"""ManiSkill 官方规划与遥操作。按实际本体加载上游实现，规划器使用单独的 NumPy 环境。"""
import importlib
import json
import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import numpy as np

from starVLA.simulation import maniskill as ms

_FAMILIES = {"panda": "panda", "panda_wristcam": "panda", "panda_stick": "panda",
             "so100": "so100", "xarm6_robotiq": "xarm6"}


def _family(cfg):
    uid = cfg["robot_type"]
    if uid not in _FAMILIES:
        raise ValueError(f"官方示例没有适配本体 {uid}，可选 --policy teleop --teleop-input - 或自定义专家")
    if cfg["actual_control"] != "pd_joint_pos":
        raise ValueError("官方规划与交互示例需要 --control pd_joint_pos")
    if int(np.__version__.split(".")[0]) != 1:
        raise RuntimeError("MPLib 0.1.1 需要独立的 NumPy 1.26 环境，请设置 MANISKILL_PLANNER_PYTHON")
    return _FAMILIES[uid]


@ms.register_solver("motionplanning")
class MotionPlanning:
    source_type = "motionplanning"

    def __init__(self, env, cfg):
        family = _family(cfg)
        upstream = importlib.import_module(f"mani_skill.examples.motionplanning.{family}.run")
        if cfg["env_id"] not in upstream.MP_SOLUTIONS:
            raise ValueError(f"{family} 没有 {cfg['env_id']} 的官方解法，可选 {sorted(upstream.MP_SOLUTIONS)}")
        self.solve = upstream.MP_SOLUTIONS[cfg["env_id"]]

    def __call__(self, rec, seed):
        result = self.solve(rec, seed=seed, debug=False, vis=False)
        if isinstance(result, int) and result == -1:
            return dict(ok=False, error="planning failed")
        return dict(ok=bool(result[-1]["success"].item()))


def viewer_solver(cfg):
    if sys.platform.startswith("linux") and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        raise RuntimeError("交互窗口需要图形会话。无头仿真请指定 --teleop-port 0 或 --teleop-input -")
    module = importlib.import_module(f"mani_skill.examples.teleoperation.interactive_{_family(cfg)}")
    print("按 H 查看拖拽和键盘操作，C 提交回合，Q 退出。只保留成功示范。", flush=True)
    return module.solve


def needs_planner(cfg):
    return cfg["policy"] == "motionplanning" or (cfg["policy"] == "teleop"
            and not cfg.get("teleop_input") and cfg.get("teleop_port") is None)


def _worker(destination):
    """只在规划环境中导入 MPLib。列目录时直接读取本机安装版本的 MP_SOLUTIONS。"""
    if not destination:
        families = sorted(set(_FAMILIES.values()))
        result = {}
        for family in families:
            module = importlib.import_module(f"mani_skill.examples.motionplanning.{family}.run")
            result[family] = dict(robots=sorted(k for k, v in _FAMILIES.items() if v == family),
                                  tasks=sorted(module.MP_SOLUTIONS))
        print(json.dumps(result, indent=2))
        return

    from examples.simBenchmarks.ManiSkill import tasks
    from starVLA.simulation.maniskill.collection import record_solutions
    out = Path(destination)
    from starVLA.simulation.settings import runtime_versions
    cfg = json.loads((out / "config.json").read_text())
    import mplib  # noqa: F401
    cfg.setdefault("runtime_versions", {})["planner"] = runtime_versions()
    record_solutions(cfg, tasks.make, out)


def run_planner(out=None):
    """子进程先加载规划环境的 NumPy 和 MPLib，再补充主环境的 SAPIEN 和 ManiSkill。"""
    python = Path(os.getenv("MANISKILL_PLANNER_PYTHON",
                            Path(sys.prefix).with_name("maniskill-planner") / "bin/python"))
    if not python.is_file():
        raise FileNotFoundError(f"缺少独立规划环境 {python}，请按 README 创建 maniskill-planner")
    bootstrap = """
import site, sys
site.addsitedir(sys.argv[1])
sys.path.insert(0, sys.argv[3])
from examples.simBenchmarks.ManiSkill.experts.official import _worker
_worker(sys.argv[2])
"""
    # 使用调用方的工作目录和显式模块搜索路径，保证子进程可加载同一个自定义任务。
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(Path.cwd()), os.getenv("PYTHONPATH")])))
    subprocess.run([str(python), "-B", "-u", "-c", bootstrap, sysconfig.get_path("purelib"), str(out or ""),
                    str(Path(__file__).resolve().parents[4])],
                   env=env, check=True)
    if out is not None:
        record = out/"record.json"
        return json.loads(record.read_text())["saved"] if record.exists() else 0
