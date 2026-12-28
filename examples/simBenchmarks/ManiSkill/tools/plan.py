"""MPLib 0.1.1 依赖 NumPy 1.x，独立解释器通过标准输入输出交换 JSON。"""
import json
import sys
from pathlib import Path

import numpy as np


def plan(request):
    if int(np.__version__.split(".")[0]) != 1:
        raise RuntimeError("请使用 NumPy 1.26 的规划环境")
    import mplib

    urdf = Path(request["urdf"])
    planner = mplib.Planner(urdf=str(urdf), srdf=str(urdf.with_suffix(".srdf")),
                            move_group="panda_hand_tcp")
    planner.set_base_pose(np.array(request["base"]))
    qpos = np.array(request["qpos"])
    path = []
    previous = None
    for x, y, z, grip in request["path"]:
        if previous != (x, y, z):
            result = planner.plan_screw(np.r_[x, y, z, request["rotation"]], qpos,
                                        time_step=request["dt"])
            if result["status"] != "Success":
                raise RuntimeError(f"到达 {(x,y,z)} 的规划失败 {result['status']}")
            path.extend([*q[:7], grip] for q in result["position"])
            qpos[:7] = path[-1][:7]
            pause = 8
        else:
            pause = 24
        path.extend([[*qpos[:7], grip]] * pause)
        qpos[7:] = .04 if grip > 0 else .02
        previous = (x, y, z)
    return path


if __name__ == "__main__":
    print(json.dumps(plan(json.load(sys.stdin))))
