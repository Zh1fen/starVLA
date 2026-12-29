"""齐次变换与离线运动学。T_AB 把 B 系的点变到 A 系，长度用米，角度用弧度。"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


# float32 示范中的合法 URDF 边界可能向外舍入。离线逆解和在线驱动使用同一弧度容差。
JOINT_ATOL = 1e-6


def finite(x, size):
    a = np.asarray(x, dtype=np.float64)
    if a.shape[-1:] != (size,) or not np.isfinite(a).all():
        raise ValueError(f"需要末维为 {size} 的有限数组，收到 {a.shape}")
    return a


def rotation_matrix(x, kind):
    """6D 按第一列、第二列排列。XYZ 为内禀欧拉角，与 ManiSkill 末端控制器一致。"""
    widths = {"rotation_6d": 6, "quat_wxyz": 4, "rotvec": 3, "euler_xyz": 3}
    if kind not in widths:
        raise ValueError(f"未知旋转表示 {kind}")
    a = finite(x, widths[kind])
    flat = a.reshape(-1, a.shape[-1])
    if kind == "rotation_6d":
        def unit(x):
            n = np.linalg.norm(x, axis=-1, keepdims=True)
            if np.any(n < 1e-8) or not np.isfinite(n).all():
                raise ValueError("旋转 6D 的两轴必须非零且不共线")
            return x/n

        first = unit(a[..., :3])
        z = unit(np.cross(first, unit(a[..., 3:])))
        return np.stack((first, np.cross(z, first), z), axis=-1)
    if kind == "quat_wxyz":
        rot = Rotation.from_quat(np.roll(flat, -1, axis=-1))
    elif kind == "rotvec":
        rot = Rotation.from_rotvec(flat)
    else:
        rot = Rotation.from_euler("XYZ", flat)
    return rot.as_matrix().reshape(*a.shape[:-1], 3, 3)


def rotation_labels(matrix, kind):
    if kind == "rotation_6d":
        return np.concatenate([matrix[..., :, 0], matrix[..., :, 1]], axis=-1)
    rot = Rotation.from_matrix(matrix.reshape(-1, 3, 3))
    if kind == "quat_wxyz":
        a = np.roll(rot.as_quat(canonical=True), 1, axis=-1)
    elif kind == "rotvec":
        a = rot.as_rotvec()
    elif kind == "euler_xyz":
        a = rot.as_euler("XYZ")
    else:
        raise ValueError(f"未知旋转表示 {kind}")
    return a.reshape(*matrix.shape[:-2], -1)


def transform(position, rotation):
    out = np.zeros((*np.broadcast_shapes(position.shape[:-1], rotation.shape[:-2]), 4, 4))
    out[..., :3, :3], out[..., :3, 3], out[..., 3, 3] = rotation, position, 1
    return out


def pose_matrix(pose):
    x = finite(pose, 7)
    return transform(x[..., :3], rotation_matrix(x[..., 3:], "quat_wxyz"))


def pose_vector(t):
    return np.concatenate([t[..., :3, 3], rotation_labels(t[..., :3, :3], "quat_wxyz")], axis=-1)


def inverse(t):
    r = t[..., :3, :3].swapaxes(-1, -2)
    return transform(-(r @ t[..., :3, 3:4])[..., 0], r)


@dataclass(frozen=True)
class IKResult:
    q: np.ndarray | None
    reason: str
    elapsed_ms: float
    translation_m: float | None = None
    angle_rad: float | None = None
    bounded: bool = False


class Kinematics:
    """每个调用线程持有独立实例。FK、IK 在基座系工作，无需创建场景或渲染器。"""

    def __init__(self, robot):
        import sapien
        self.robot = robot
        self.pose = sapien.Pose
        self.model = sapien.PinocchioModel(robot.xml.decode(), [0, 0, -9.81])
        self.model.set_joint_order(list(robot.arm + robot.fingers))
        links = [x.get("name") for x in robot.tree.findall("link")]
        self.model.set_link_order(links)
        self.index = links.index(robot.tcp)
        self.mask = (np.arange(robot.qdim) < robot.dof).astype(np.int32)

    def _full(self, q):
        if np.shape(q) != (self.robot.dof,):
            raise ValueError("运动学输入只包含按本体顺序排列的手臂关节")
        return np.pad(finite(q, self.robot.dof), (0, len(self.robot.fingers)))

    def fk(self, q):
        self.model.compute_forward_kinematics(self._full(q))
        return self.model.get_link_pose(self.index).to_transformation_matrix().astype(float)

    def singular_values(self, q):
        jac = self.model.compute_single_link_local_jacobian(self._full(q), self.index)
        return np.linalg.svd(jac[:, :self.robot.dof], compute_uv=False)

    def ik(self, target, current, *, dt=None, timeout_ms=50., bounded=True):
        """以实测关节为初值。可选 dt 对单步关节位移做额外检查，不保证路径无碰撞。

        超时表示丢弃迟到的解，不能抢占 C++ 调用。约束重试仅供离线使用。
        """
        start = perf_counter()
        q0 = self._full(current)
        t = np.asarray(target, dtype=float)
        if (t.shape != (4, 4) or not np.isfinite(t).all() or not np.allclose(t[3], [0, 0, 0, 1])
                or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6)
                or np.linalg.det(t[:3, :3]) < 0):
            raise ValueError("IK 目标必须是有限的刚体变换")
        if not np.isfinite(timeout_ms) or timeout_ms < 0 or (dt is not None and (not np.isfinite(dt) or dt <= 0)):
            raise ValueError("超时应为有限非负数，动作间隔须为有限正数")
        lower, upper, velocity = self.robot.limits.T
        retry = False
        dp = dr = None

        def finish(reason, q=None):
            elapsed = (perf_counter()-start)*1000
            if elapsed >= timeout_ms:
                reason, q = "timeout", None
            return IKResult(q, reason, elapsed, dp, dr, retry)

        def outside(q):
            return (q < lower-JOINT_ATOL).any() or (q > upper+JOINT_ATOL).any()

        current = q0[:self.robot.dof]
        if outside(current):
            return finish("initial_limit")
        np.clip(current, lower, upper, out=current)  # current 是本地 q0 的切片，原始示范保持不变
        if timeout_ms == 0:
            return finish("timeout")
        goal = self.pose(t[:3, 3], pose_vector(t)[3:])
        sol, ok, _ = self.model.compute_inverse_kinematics(
            self.index, goal, initial_qpos=q0, active_qmask=self.mask, max_iterations=100)
        q = sol[:self.robot.dof]
        if not np.isfinite(q).all():
            return finish("nonfinite")
        if not ok:
            return finish("no_solution")
        if outside(q) and bounded:
            retry = True

            def residual(y):
                if (perf_counter()-start)*1000 >= timeout_ms:
                    raise TimeoutError
                actual = self.fk(y)
                rot = (actual[:3, :3]-t[:3, :3]).ravel()
                return np.r_[actual[:3, 3]-t[:3, 3], .14*rot, 1e-6*(y-current)]

            # 使用 Pinocchio 的局部雅可比。R 的每一列导数为 R(ω × eᵢ)，
            # 避免对 float32 的 SAPIEN 位姿做微小差分。
            def jacobian(y):
                r = self.fk(y)[:3, :3]
                j = self.model.compute_single_link_local_jacobian(self._full(y), self.index)[:, :len(y)]
                dr = r @ np.cross(j[3:].T[:, None], np.eye(3)).swapaxes(-1, -2)
                return np.vstack([r @ j[:3], .14*dr.reshape(len(y), 9).T, 1e-6*np.eye(len(y))])

            try:
                res = least_squares(residual, current, jac=jacobian, bounds=(lower, upper),
                                    max_nfev=80, ftol=1e-8, xtol=1e-7, gtol=1e-8)
            except TimeoutError:
                return finish("timeout")
            if not res.success:
                return finish("no_solution")
            q = res.x
        if outside(q):
            return finish("joint_limit")
        q = np.clip(q, lower, upper)
        actual = self.fk(q)
        dp = float(np.linalg.norm(actual[:3, 3]-t[:3, 3]))
        dr = float(Rotation.from_matrix(actual[:3, :3].T @ t[:3, :3]).magnitude())
        if dp > .0002 or dr > np.deg2rad(.02):
            return finish("residual")
        if self.singular_values(q)[-1] < 1e-6:
            return finish("singular")
        if dt is not None and (np.abs(q-current) > velocity*dt).any():
            return finish("velocity")
        return finish("ok", q)
