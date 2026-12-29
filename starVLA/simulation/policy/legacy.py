"""显式启用的 Panda XYZ 实验和辅助特征。默认 ACT 不需要颜色、时间或任务真值。"""
import numpy as np


def time_state(state, step, periods):
    """位置编码以回合内控制步为单位，推理和示范使用同一时间轴。"""
    if not periods:
        return state
    freq = np.asarray(periods, dtype=np.float32)
    if freq.ndim != 1 or not np.all(np.isfinite(freq) & (freq > 0)):
        raise ValueError("时间特征周期必须是正数")
    phase = np.asarray(step, dtype=np.float32)[..., None] * (2*np.pi/freq)
    return np.concatenate((state, np.sin(phase), np.cos(phase)), axis=-1)


def red_centroid(rgb):
    """按红通道相对其他通道的优势加权，返回归一化像素坐标。仅适用于单个显著红色目标。"""
    r, g, b = np.moveaxis(np.asarray(rgb, dtype=np.float32) / 255., -1, 0)
    weights = np.maximum(r - np.maximum(g, b), 0.) ** 8
    total = weights.sum()
    if total < 1e-6:
        raise ValueError("首帧缺少可用的红色视觉参照")
    h, w = weights.shape
    return np.asarray([weights.sum(0) @ np.arange(w) / w,
                       weights.sum(1) @ np.arange(h) / h], dtype=np.float32) / total


def check_tcp_layout(state_names, action_names, robot, alignment):
    """只支持 Panda 在基坐标轴下的 ±10 cm 归一化末端增量。"""
    if (robot not in ("panda", "panda_wristcam") or alignment != "latest"
            or list(state_names or [])[9:12] != ["tcp_x", "tcp_y", "tcp_z"]
            or list(action_names or []) != ["dx", "dy", "dz", "drx", "dry", "drz", "gripper"]):
        raise ValueError("末端目标配方需要 Panda、latest 本体状态和标准 pd_ee_delta_pose 字段")


def action_representation(data):
    """未指定时保留旧版原始控制标签及 tcp_targets 权重的语义。"""
    if data.get("tcp_targets") and "action_representation" in data:
        raise ValueError("tcp_targets 与 action_representation 不可同时出现")
    mode = data.get("action_representation", "absolute" if data.get("tcp_targets") else "native")
    if mode not in ("native", "absolute", "relative"):
        raise ValueError(f"未知动作表示 {mode}")
    return mode


def relative_tcp_chunk(targets, anchor, *, inverse=False):
    """同一动作块共享观测时刻的 TCP 原点，保留坐标轴、旋转增量及夹爪指令。"""
    result = targets.copy()
    offset = np.expand_dims(anchor, -2)
    result[..., :3] += offset if inverse else -offset
    return result


def tcp_targets(state, actions):
    """从实际 TCP 和控制指令恢复位置目标，旋转和夹爪仍按原控制约定。"""
    targets = actions.copy()
    targets[..., :3] = state[..., 9:12] + .1 * actions[..., :3]
    return targets


def tcp_control(target, obs):
    """在动作真正生效时，用最新本体状态将网络预测的米制位置换回控制增量。"""
    action = target.copy()
    action[:3] = (target[:3] - obs["current_state"][9:12]) / .1
    return action


def perturb_anchor(state, action, offset, state_scale, action_scale):
    """状态和标签已归一化。原点平移 offset 米，补偿整块相对标签以保持物理目标不变。"""
    x, a = state.copy(), action.copy()
    x[9:12] += offset / state_scale
    a[:, :3] -= offset / action_scale
    return x, a


class ObservationFeatures:
    """只在配置选择首帧参照或时间特征时启用。每次重置清空回合缓存。"""

    def __init__(self, data, cameras):
        self.periods = list(data.get("time_periods", ()))
        self.view = data.get("initial_red_view")
        if self.view and self.view not in cameras:
            raise ValueError(f"缺少首帧参照相机 {self.view}")
        self.index = list(cameras).index(self.view) if self.view else None
        self.reset()

    def reset(self):
        self.episode = self.reference = None

    def online(self, state, obs):
        if self.view:
            if obs["step"] == 0:
                self.reset()
                self.reference = red_centroid(obs["image"][self.index])
                self.episode = obs.get("episode_id")
            if self.reference is None or self.episode != obs.get("episode_id"):
                raise ValueError("首帧参照策略应从当前回合第 0 步开始推理")
            state = self.reference
        return time_state(state, obs["step"], self.periods) if self.periods else state

    def training(self, state, images, bounds, episodes):
        if self.view:
            refs = np.stack([red_centroid(images[self.index][start]) for start, _ in bounds])
            state = refs[episodes]
        if self.periods:
            steps = np.concatenate([np.arange(end-start) for start, end in bounds])
            state = time_state(state, steps, self.periods)
        return state


def tcp_anchor(state):
    return state[..., 9:12].copy()


def training_targets(data, settings, state, actions):
    features = data.meta.features
    check_tcp_layout(features["observation.state"].get("names"), features["action"].get("names"),
                     data.meta.info.get("robot_type"), settings.alignment)
    if settings.simulation.actual_control != "pd_ee_delta_pose":
        raise ValueError("末端目标训练需要 pd_ee_delta_pose 示范")
    return tcp_targets(state, actions)
