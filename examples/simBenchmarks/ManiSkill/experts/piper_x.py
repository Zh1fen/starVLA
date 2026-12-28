"""PiPER X 在桌面任务上的解析逆解与抓放示范。"""
import numpy as np

from ..robots.piper_x import PiperX
# 原插件从同一个 PiPER X 模块导入资产、初始化和专家。保留加载旧插件所需的导出。
from ..robots.piper_x import OUTPUT as OUTPUT, initialize_tabletop as initialize_tabletop


def vertical_ik(xyz):
    """官方 URDF 的竖直下抓解析解。输入在基座系，TCP 朝下，夹爪沿 Y 轴开合。"""
    x, y, z = np.asarray(xyz).T
    yaw = np.arctan2(y, x)
    radius = np.hypot(x, y)
    height = z + .07466 + .035 + .0045 + .13 - .123
    a, b = .28503, .27364
    cos_elbow = (radius**2 + height**2 - a*a - b*b)/(2*a*b)
    if np.any(abs(cos_elbow) > 1):
        raise ValueError("PiPER X 目标超出竖直抓取范围")
    elbow = np.arccos(cos_elbow)
    pitch = np.arctan2(height, radius) + np.arctan2(b*np.sin(elbow), a+b*cos_elbow)
    j2, j3 = 3.005806-pitch, elbow-2.8380798
    j4 = 3.005806-2.8380798-.0806342+np.pi/2-j2-j3
    return np.stack((yaw, j2, j3, j4, yaw*0, yaw), axis=-1)


class PickExpert:
    """只在初始化时访问任务真值，不在推理线程操作环境或物体。"""

    def __init__(self, env, cfg):
        if (not isinstance(env.agent, PiperX) or cfg.get("actual_control", cfg.get("control")) != "pd_joint_pos"
                or cfg["env_id"] != "StarVLA-Tabletop-v1" or env.objective not in ("place", "lift")
                or env.item.get("shape", "box") != "box" or list(env.item["half_size"]) != [.02]*3):
            raise ValueError("PiPER X 专家适用于关节位置控制下的 4 cm 方块放置或抬升")
        self.horizon = cfg["horizon"]
        base = env.agent.robot.pose.sp.p
        start = env.agent.tcp.pose.sp.p
        pick = env.cube.pose.sp.p
        dest = env.goal_site.pose.sp.p
        points = [np.r_[start, .6]]
        for p, z, grip, steps in [
            (pick, .115, .6, 38), (pick, .019, .6, 40), (pick, .019, .6, 10),
            (pick, .019, -.72, 15), (pick, .019, -.72, 14), (pick, .112, -.72, 42),
            (dest, .112, -.72, 72), (dest, .026, -.72, 42), (dest, .026, .6, 22),
            (dest, .113, .6, 40), (dest, .113, .6, 15),
        ]:
            if p is dest and env.objective == "lift":
                break
            t = np.linspace(0., 1., max(1, round(steps*env.control_freq/50))+1)[1:, None]
            points.extend(points[-1] + t*t*(3-2*t)*(np.r_[p[:2], z, grip]-points[-1]))
        points = np.array(points)
        q = vertical_ik(points[:, :3]-base)
        self.plan = np.column_stack((q, points[:, 3])).astype(np.float32)
        if (self.plan < env.single_action_space.low).any() or (self.plan > env.single_action_space.high).any():
            raise ValueError("PiPER X 轨迹越过关节限位，请缩小桌面布局")
        if np.max(np.abs(np.diff(q, axis=0)))*env.control_freq > 5.:
            raise ValueError("关节轨迹超过 URDF 速度上限")

    def __call__(self, obs):
        indices = obs["step"]+np.arange(self.horizon)
        return self.plan[np.minimum(indices, len(self.plan)-1)]
