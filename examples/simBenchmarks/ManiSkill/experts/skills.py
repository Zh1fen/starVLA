"""共享的桌面操作技能。只生成世界系目标或增量，运动学与碰撞检查交给各本体。"""
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np


@dataclass(frozen=True)
class PickProfile:
    # 高度均为桌面上方的米数。夹爪数值由本体自己的原生控制器解释。
    approach: float
    contact: float
    lift: float
    release: float
    withdraw: float
    durations: tuple
    opened: float = 1.
    closed: float = -1.
    settle: tuple = (0, 0, 0)  # 降低后、闭爪后、撤手后各自等待的步数


class Stage(NamedTuple):
    name: str
    position: np.ndarray
    grip: float
    steps: int

    def target(self):
        return np.r_[self.position, self.grip]


def box_contact(item):
    """未旋转、原点居中的实心小方块，从上方抓中心。网格需要独立的候选生成器。"""
    half = np.asarray(item.get("half_size", []), dtype=float)
    if (item.get("shape", "box") != "box" or half.shape != (3,) or not np.isfinite(half).all()
            or not np.allclose(half, half[0], atol=1e-7, rtol=0) or not .018 <= half[0] <= .020
            or not np.array_equal(item.get("offset", [0, 0, 0]), [0, 0, 0])
            or not np.array_equal(item.get("rotation", [1, 0, 0, 0]), [1, 0, 0, 0])):
        raise ValueError("下抓仅支持居中、轴对齐且边长 36–40 mm 的方块，其他物体须提供抓取候选")
    return float(half[2])


def pick_path(cube, goal, profile, *, objective="place", half_height=.020):
    """取物和放置共用提升前缀。由夹爪接触点相对物体中心的偏移换算高度。"""
    if objective not in ("lift", "place"):
        raise ValueError("抓取路径只支持 lift 和 place")
    p = profile
    correction = half_height-.020
    contact, release = p.contact+correction, p.release+correction
    stages = [
        ("approach", cube, p.approach, p.opened), ("lower", cube, contact, p.opened),
        ("close", cube, contact, p.closed), ("lift", cube, p.lift, p.closed),
        ("carry", goal, p.lift, p.closed), ("land", goal, release, p.closed),
        ("open", goal, release, p.opened), ("withdraw", goal, p.withdraw, p.opened),
    ]
    waits = dict(zip(("lower", "close", "withdraw"), p.settle, strict=True))
    path = []
    for (name, xy, z, grip), n in zip(stages, p.durations, strict=True):
        point = np.array([*xy[:2], z], dtype=float)
        if not np.isfinite(point).all() or type(n) is not int or n <= 0:
            raise ValueError("技能目标必须有限，时长必须是正整数")
        path.append(Stage(name, point, grip, n))
        if waits.get(name):
            path.append(Stage("settle_"+name, point.copy(), grip, waits[name]))
    if objective == "lift":
        return path[:1+next(i for i, s in enumerate(path) if s.name == "lift")]
    return path


def smooth_path(start, path, hz):
    """三次平滑插值。各段时长以 50 Hz 标定，起点仅出现一次。"""
    start = np.asarray(start)
    points = [start]
    dtype = np.result_type(start.dtype, np.float32)
    for stage in path:
        t = np.linspace(0., 1., max(1, round(stage.steps*hz/50))+1)[1:, None]
        # 保持原生 float32 端点。插值本身仍按 float64 计算。
        target = stage.target().astype(dtype)
        points.extend(points[-1] + t*t*(3-2*t)*(target-points[-1]))
    return np.array(points)


def push_targets(block, goal, steps, *, half_width=.02):
    """沿桌面上物体到目标的连线推进，留出手指和方块的接触距离。"""
    direction = np.asarray(goal[:2], float)-block[:2]
    distance = np.linalg.norm(direction)
    if not np.isfinite(distance) or distance <= 1e-6:
        raise ValueError("推块目标需要与初始位置分离")
    advance = np.minimum(distance-half_width-.015, -half_width-.055+.004*np.maximum(steps-65, 0))
    xy = block[:2]+advance[:, None]*(direction/distance)
    return np.column_stack((xy, np.where(steps < 32, .13, .021), np.full(len(steps), -1.)))


def cartesian_deltas(position, targets, *, gain, limit):
    """Panda 的 pd_ee_delta_pose 范围为 ±0.1 m。块内用一步响应近似，刷新时回到实测 TCP。"""
    pos = position.copy()
    actions = np.zeros((len(targets), 7), dtype=np.float32)
    actions[:, -1] = targets[:, 3]
    for action, target in zip(actions, targets[:, :3], strict=True):
        delta = np.maximum(-limit, np.minimum(limit, (target-pos)*gain))
        pos += delta*.17
        action[:3] = delta/.1
    return actions


def stage_done(name, t, delta, gap, grasped):
    """闭爪要求接触反馈，松爪要求实测开度。运动阶段按到位误差推进。"""
    if name == "close":
        return t >= 5 and gap < .022 and grasped()
    if name in ("open", "reopen"):
        return t >= 5 and gap > .034
    return t > 0 and np.max(abs(delta)) < (.003 if name in ("land", "lower") else .008)


def retry_pick(position, cube, goal, profile):
    """下探受阻或抓空后先松爪，再垂直撤离。不能在接触高度横扫物体。"""
    safe = np.array([*position[:2], max(position[2], profile.approach)])
    return [Stage("reopen", position.copy(), profile.opened, 20),
            Stage("retreat", safe, profile.opened, 35), *pick_path(cube, goal, profile)]
