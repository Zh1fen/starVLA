"""固定基座单臂的物理描述。URDF 由本地注册表解析，数据文件不能指定任意模型路径。"""
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Embodiment:
    uid: str
    urdf: Path
    arm: tuple[str, ...]
    fingers: tuple[str, str]
    flange: str
    tcp: str
    mimic: int
    finger_range: tuple[float, float]  # 主指驱动范围，米。Panda 负端用于保持夹持力。

    @property
    def dof(self):
        return len(self.arm)

    @property
    def qdim(self):
        return self.dof + len(self.fingers)

    @cached_property
    def xml(self):
        return self.urdf.read_bytes()

    @cached_property
    def tree(self):
        root = ET.fromstring(self.xml)
        names = [j.get("name") for j in root.findall("joint") if j.get("type") != "fixed"]
        if sorted(names) != sorted(self.arm + self.fingers):
            raise ValueError(f"{self.uid} 的 URDF 关节集合不匹配")
        return root

    @cached_property
    def limits(self):
        """每行是一个手臂关节的下限、上限和速度上限，单位 rad 和 rad/s。"""
        joints = {j.get("name"): j.find("limit") for j in self.tree.findall("joint")}
        result = np.array([[float(joints[k].attrib[a]) for a in ("lower", "upper", "velocity")]
                           for k in self.arm])
        if not np.isfinite(result).all() or (result[:, 0] >= result[:, 1]).any() or (result[:, 2] <= 0).any():
            raise ValueError("URDF 关节限位非法")
        result.setflags(write=False)
        return result

    @cached_property
    def flange_from_tcp(self):
        """沿固定关节链计算将 TCP 坐标转换到法兰系的齐次矩阵。"""
        joints = {j.find("child").get("link"): j for j in self.tree.findall("joint")}
        result = np.eye(4)
        link, visited = self.tcp, set()
        while link != self.flange:
            if link in visited or link not in joints or joints[link].get("type") != "fixed":
                raise ValueError("TCP 与法兰之间必须是固定关节链")
            visited.add(link)
            j = joints[link]
            offset = np.eye(4)
            origin = j.find("origin")
            if origin is not None:
                offset[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                offset[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
            result = offset @ result
            link = j.find("parent").get("link")
        result.setflags(write=False)
        return result

    def opening(self, fingers):
        """由实测的双指关节行程求开度，可能与发给控制器的目标不同。"""
        q = np.asarray(fingers, dtype=float)
        if q.shape[-1:] != (2,) or not np.isfinite(q).all():
            raise ValueError("需要两个有限的手指位置")
        return np.clip(q[..., 0] + self.mimic * q[..., 1], 0, 2*self.finger_range[1])

    def finger_targets(self, command):
        """归一化指令 -1 夹紧，+1 全开。返回驱动目标，允许 Panda 的负预紧。"""
        u = np.asarray(command, dtype=float)
        if not np.isfinite(u).all():
            raise ValueError("无效的夹爪指令")
        low, high = self.finger_range
        x = low + (np.clip(u, -1., 1.) + 1.) * .5 * (high-low)
        return np.stack([x, self.mimic*x], axis=-1)

    def gripper_command(self, width):
        """物理开度转连续指令。零开度不包含额外夹持力信息。"""
        if not np.isfinite(width).all():
            raise ValueError("无效的夹爪开度")
        low, high = self.finger_range
        return 2 * (np.clip(np.asarray(width)*.5, 0., high)-low) / (high-low) - 1

    def describe(self):
        return dict(uid=self.uid, urdf_sha256=sha256(self.xml).hexdigest(), arm=list(self.arm), dof=self.dof,
                    fingers=list(self.fingers), limits=self.limits.tolist(), flange=self.flange, tcp=self.tcp,
                    flange_from_tcp=self.flange_from_tcp.tolist(), mimic=self.mimic,
                    finger_range=list(self.finger_range), gripper_range=[-1., 1.], open_positive=True,
                    binary_open_above=0., limit_columns=["min_rad", "max_rad", "max_rad_s"])


def embodiment(uid):
    if uid == "piper_x":
        path = Path("playground/Datasets/piper_x/680fa925/piper_x.urdf")
        return Embodiment(uid, path, tuple(f"joint{i}" for i in range(1, 7)),
                          ("gripper_joint1", "gripper_joint2"), "flange_link", "tcp", -1, (0., .05))
    if uid in ("panda", "panda_wristcam"):
        spec = find_spec("mani_skill")
        if spec is None:
            raise ImportError("Panda 需要安装 ManiSkill 的 URDF 资产")
        assets = Path(spec.origin).parent / "assets/robots/panda"
        path = assets / ("panda_v3.urdf" if uid == "panda_wristcam" else "panda_v2.urdf")
        return Embodiment(uid, path, tuple(f"panda_joint{i}" for i in range(1, 8)),
                          ("panda_finger_joint1", "panda_finger_joint2"), "panda_link8", "panda_hand_tcp",
                          1, (-.01, .04))
    raise ValueError(f"动作转换暂不支持本体 {uid}")
