"""动作块只用一次请求的观测解码。下发时才按原生控制器约定换算增量。"""
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .embodiment import embodiment
from .kinematics import (
    JOINT_ATOL, Kinematics, finite, inverse, pose_matrix, pose_vector, rotation_labels, rotation_matrix, transform,
)

# 仅支持这里验证过的单臂位置控制器。第二项指明增量的参考对象。
MODES = {
    "pd_joint_pos": ("joint", "absolute"),
    "pd_joint_delta_pos": ("joint", "measured"),
    "pd_joint_target_delta_pos": ("joint", "previous_target"),
    "pd_ee_pose": ("eef", "absolute"),
    "pd_ee_delta_pose": ("eef", "measured"),
    "pd_ee_target_delta_pose": ("eef", "previous_target"),
}


def describe(robot, mode, hz, base):
    """ManiSkill 3.0.1 的位置模式。原生旋转以 rot_lower 缩放，方向不能从平移推测。"""
    if mode not in MODES:
        raise ValueError(f"未验证的控制器 {mode}")
    space, reference = MODES[mode]
    if not np.isfinite(hz) or hz <= 0:
        raise ValueError("控制频率必须为正")
    if np.shape(base) != (7,):
        raise ValueError("需要唯一的固定基座位姿")
    pose = pose_vector(pose_matrix(base))
    spec = dict(version=1, robot=robot.describe(), world_from_base=pose.round(7).tolist(),
                units=["m", "rad", "s"], pose="xyz_wxyz", dt=1./hz, controller=mode,
                space=space, reference=reference, target_source="native_command",
                scale=1. if reference == "absolute" else .1)
    if space == "eef":
        spec.update(rotation="XYZ", composition="left" if reference != "absolute" else "absolute",
                    translation_frame="base",
                    rotation_scale=1. if reference == "absolute" else -.1)
    return spec


def base_matrix(spec):
    """按物理旋转比较基座。接近半圈时，舍入可能改变规范四元数的符号。"""
    pose = finite(spec["world_from_base"], 7)
    if pose.ndim != 1 or abs(np.linalg.norm(pose[3:])-1) > 1e-6:
        raise ValueError("基座姿态未归一化")
    return pose_matrix(pose)


def validate_spec(spec, uid, mode, hz):
    """避免仅按向量长度兼容两个 7 维、含义不同的动作。"""
    if mode not in MODES or not spec or spec.get("version") != 1 or "world_from_base" not in spec:
        raise ValueError("需要已知控制器及版本 1 的机器人描述")
    robot = embodiment(uid)
    expected = describe(robot, mode, hz, spec["world_from_base"])
    for k, value in expected.items():
        if k == "world_from_base":
            base_matrix(spec)
        elif k == "dt":
            if not np.isclose(spec.get("dt", 0), value, rtol=1e-10, atol=0):
                raise ValueError("动作间隔与控制频率不匹配")
        elif spec.get(k) != value:
            raise ValueError(f"本体或控制器描述不匹配 {k}")
    return robot


def _unit_ball(a):
    return a / np.maximum(1., np.linalg.norm(a, axis=-1, keepdims=True))


def _tcp(states, robot, base_from_world):
    return base_from_world @ pose_matrix(states[..., robot.qdim:])


def target_names(spec):
    """LeRobot 的 controller.target 使用物理关节名或基座系位姿。"""
    fields = spec["robot"]["arm"] if spec["space"] == "joint" else [
        "base_x", "base_y", "base_z", "qw", "qx", "qy", "qz"]
    return list(fields)+["gripper"]


def native_targets(spec, states, raw):
    """从一次重置开始的一整条轨迹还原控制目标。保留末维归一化夹爪，不覆盖原始指令。"""
    robot = spec["robot"]
    n = len(robot["arm"])
    x = finite(states, n+2+7)
    joint = spec["space"] == "joint"
    a = finite(raw, n+1 if joint else 7)
    if x.ndim != 2 or a.ndim != 2 or len(x) != len(a) or not len(x):
        raise ValueError("每行需要控制前的实测状态与原始动作")
    delta, previous = spec["reference"] != "absolute", spec["reference"] == "previous_target"
    arm = a[:, :-1]
    if joint:
        target = arm
        if delta:
            dq = np.clip(arm, -1., 1.) * spec["scale"]
            target = x[0, :n] + np.cumsum(dq, axis=0) if previous else x[:, :n]+dq
    else:
        p, r = arm[:, :3], arm[:, 3:]
        if delta:
            measured = inverse(pose_matrix(spec["world_from_base"])) @ pose_matrix(x[:, n+2:])
            dp = np.clip(p, -1., 1.) * spec["scale"]
            dr = rotation_matrix(_unit_ball(r)*spec["rotation_scale"], "euler_xyz")
            if previous:
                p = measured[0, :3, 3] + np.cumsum(dp, axis=0)
                last = measured[0, :3, :3]
                for i in range(len(dr)):
                    last = dr[i] @ last
                    dr[i] = last
                rot = dr
            else:
                p = measured[:, :3, 3]+dp
                rot = dr @ measured[:, :3, :3]
        else:
            rot = rotation_matrix(r, "euler_xyz")
        target = pose_vector(transform(p, rot))
    return np.column_stack([target, np.clip(a[:, -1], -1, 1)])


@dataclass(frozen=True)
class ActionFormat:
    space: str
    representation: str = "relative"
    frame: str = "base"
    rotation: str = "rotation_6d"
    gripper: str = "continuous"
    reference: str | None = None
    version: int = 1

    def __post_init__(self):
        if self.version != 1 or self.space not in ("joint", "eef"):
            raise ValueError("仅支持版本 1 的 joint 或 eef 动作")
        expected = "chunk_start" if self.representation == "relative" else "absolute"
        if self.reference is None:
            object.__setattr__(self, "reference", expected)
        if self.representation not in ("absolute", "relative") or self.reference != expected:
            raise ValueError("模型输出支持绝对或固定块起点相对动作")
        if self.frame not in ("base", "tool") or (self.frame == "tool" and
                                                  (self.space != "eef" or self.representation != "relative")):
            raise ValueError("工具坐标轴仅适用于相对末端动作")
        if self.rotation not in ("rotation_6d", "quat_wxyz", "rotvec", "euler_xyz"):
            raise ValueError("未知的旋转表示")
        if self.gripper not in ("continuous", "binary"):
            raise ValueError("夹爪仅支持连续指令或按零阈值二值化")

    @property
    def controller(self):
        return "pd_joint_pos" if self.space == "joint" else "pd_ee_delta_pose"


class ActionCodec:
    """模型动作 ⇄ 基座系物理目标。末端目标存成 xyz + wxyz，末维始终为夹爪。"""

    def __init__(self, spec, fmt):
        self.spec, self.fmt = spec, fmt
        if not np.isfinite(spec.get("dt", 0)) or spec.get("dt", 0) <= 0:
            raise ValueError("动作间隔必须为正")
        self.robot = validate_spec(spec, spec["robot"]["uid"], spec["controller"], 1./spec["dt"])
        self.base_from_world = inverse(pose_matrix(spec["world_from_base"]))
        joint = fmt.space == "joint"
        width = {"rotation_6d": 6, "quat_wxyz": 4, "rotvec": 3, "euler_xyz": 3}[fmt.rotation]
        self.dim = self.robot.dof+1 if joint else 4+width
        self.target_dim = self.robot.dof+1 if joint else 8

    def convert(self, native, measured, *, timeout_ms=1000.):
        """离线跨空间转换。单帧预算独立于执行周期，冗余臂逆解依赖当步实测初值。"""
        origin = self.spec["space"]
        src = finite(native, self.robot.dof+1 if origin == "joint" else 8)
        x = finite(measured, self.robot.qdim+7)
        if src.ndim != 2 or x.ndim != 2 or len(src) != len(x):
            raise ValueError("转换要求逐步对齐的目标与关节状态")
        if origin == self.fmt.space:
            return src.copy()
        model = Kinematics(self.robot)
        if origin == "joint":
            poses = np.stack([model.fk(row[:-1]) for row in src])
            return np.column_stack([pose_vector(poses), src[:, -1]])
        q = []
        for i, target in enumerate(pose_matrix(src[:, :-1])):
            result = model.ik(target, x[i, :self.robot.dof], timeout_ms=timeout_ms)
            if result.q is None:
                raise ValueError(f"第 {i} 步无法转换末端目标，IK {result.reason}")
            q.append(result.q)
        return np.column_stack([q, src[:, -1]])

    def _grip(self, v):
        if self.fmt.gripper == "binary":
            return np.where(v > self.spec["robot"]["binary_open_above"], 1., -1.)
        return np.clip(v, -1., 1.)

    def _origin(self, anchor, block):
        x = finite(anchor, self.robot.qdim+7)
        if x.shape[:-1] != block.shape[:-2] or block.ndim < 2:
            raise ValueError("每个动作块只能对应一个请求锚点")
        if self.fmt.space == "joint":
            return x[..., None, :self.robot.dof]
        return _tcp(x, self.robot, self.base_from_world)[..., None, :, :]

    def encode(self, targets, anchor):
        t = finite(targets, self.target_dim)
        origin = self._origin(anchor, t)
        relative = self.fmt.representation == "relative"
        if self.fmt.space == "joint":
            arm = t[..., :-1]-origin if relative else t[..., :-1]
        else:
            pose = pose_matrix(t[..., :-1])
            p, rot = pose[..., :3, 3], pose[..., :3, :3]
            if relative:
                p = p-origin[..., :3, 3]
                tr = origin[..., :3, :3].swapaxes(-1, -2)
                if self.fmt.frame == "tool":
                    p, rot = (tr @ p[..., None])[..., 0], tr @ rot
                else:
                    rot = rot @ tr
            arm = np.concatenate([p, rotation_labels(rot, self.fmt.rotation)], axis=-1)
        return np.concatenate([arm, self._grip(t[..., -1:])], axis=-1)

    def decode(self, labels, anchor):
        a = finite(labels, self.dim)
        origin = self._origin(anchor, a)
        relative = self.fmt.representation == "relative"
        if self.fmt.space == "joint":
            arm = a[..., :-1]+origin if relative else a[..., :-1]
        else:
            p = a[..., :3]
            rot = rotation_matrix(a[..., 3:-1], self.fmt.rotation)
            if relative:
                r = origin[..., :3, :3]
                if self.fmt.frame == "tool":
                    p, rot = (r @ p[..., None])[..., 0], r @ rot
                else:
                    rot = rot @ r
                p = p+origin[..., :3, 3]
            arm = pose_vector(transform(p, rot))
        return np.concatenate([arm, self._grip(a[..., -1:])], axis=-1)

    def control(self, target, current):
        """执行只接受对应的原生控制器。末端控制器本身完成 IK。"""
        if self.spec["controller"] != self.fmt.controller:
            raise ValueError(f"执行需要 {self.fmt.controller} 的运行时描述")
        t = finite(target, self.target_dim)
        x = finite(current, self.robot.qdim+7)
        if t.ndim != 1 or x.ndim != 1:
            raise ValueError("执行时需要单步动作与本体状态")
        if self.fmt.space == "joint":
            return np.r_[t[:-1], self._grip(t[-1])]
        obs = _tcp(x, self.robot, self.base_from_world)
        goal = pose_matrix(t[:-1])
        rel = goal[:3, :3] @ obs[:3, :3].T
        xyz = (goal[:3, 3]-obs[:3, 3])/self.spec["scale"]
        rot = rotation_labels(rel, "euler_xyz")/self.spec["rotation_scale"]
        return np.r_[xyz, rot, self._grip(t[-1])]


class CommandGuard:
    """每回合独立。区分位置伺服目标的变化率与机械臂的实测速度。"""

    def __init__(self, codec):
        if codec.spec["controller"] != codec.fmt.controller:
            raise ValueError(f"此模型应使用 {codec.fmt.controller}")
        self.codec = codec
        self.counts = Counter()
        self.rejections = 0
        self.events = []
        self.rejected = False
        self.last = None

    def report(self, reason, *, rejected=False):
        self.counts[reason] += 1
        if reason not in self.events:
            self.events.append(reason)
        self.rejections += int(rejected)
        self.rejected |= rejected

    def begin_step(self):
        self.events.clear()
        self.rejected = False

    def joint_goal(self, request, current):
        robot = self.codec.robot
        q = finite(request, robot.dof)
        if q.ndim != 1:
            raise ValueError("需要单个关节目标")
        lower, upper, velocity = robot.limits.T
        if self.last is None:
            initial = finite(current, robot.dof)
            if initial.ndim != 1:
                raise ValueError("需要单步关节状态")
            self.last = np.clip(initial, lower, upper)
        if (q < lower-JOINT_ATOL).any() or (q > upper+JOINT_ATOL).any():
            self.report("joint_limit", rejected=True)
            return None
        step = velocity*self.codec.spec["dt"]
        safe = np.clip(np.clip(q, lower, upper), self.last-step, self.last+step)
        if np.max(np.abs(safe-q)) > 1e-6:
            self.report("velocity_limited")
        self.last = safe
        return safe

    def command(self, target, state, *, hold=None):
        a = self.codec.control(target, state)
        if self.codec.fmt.space == "joint":
            q = self.joint_goal(a[:-1], state[:self.codec.robot.dof])
            if q is None:
                if hold is None:
                    return None
                # 仅手臂拒绝新目标，保留已解码的本步夹爪命令。
                q = hold[:-1]
            a[:-1] = q
        else:
            safe = np.r_[np.clip(a[:3], -1., 1.), _unit_ball(a[3:6])]
            if np.max(np.abs(safe-a[:6])) > 1e-6:
                self.report("delta_limited")
            a[:6] = safe
        return a.astype(np.float32)
