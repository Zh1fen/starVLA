"""仿真策略入口。观测归一化与训练共享，模型按需加载。"""
from pathlib import Path

import numpy as np

from . import maniskill as ms


def normalize(x, spec, inverse=False):
    mean, std = (np.asarray(spec[k], dtype=np.float32) for k in ("mean", "std"))
    return x*std+mean if inverse else (x-mean)/std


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


def controller_for(env, cfg, seed):
    name = cfg["policy"]
    if name == "hold":
        action = ms.action_layout(env, cfg)["neutral"]
        return lambda obs: np.tile(action, (cfg["horizon"], 1))
    if name == "random":
        import gymnasium as gym
        space = gym.spaces.flatten_space(env.single_action_space)
        space.seed(seed)
        return lambda obs: np.stack([space.sample() for _ in range(cfg["horizon"])])
    return ms.factory(name)(env, cfg)


def checkpoint_codec(data, cfg):
    """训练示范和执行器可以使用不同原生动作，两端必须指向同一物理本体。"""
    from omegaconf import OmegaConf
    from .robot.action import ActionCodec, ActionFormat, base_matrix

    fmt = ActionFormat(**data.action)
    if cfg["actual_control"] != fmt.controller:
        raise ValueError(f"当前模型的 {fmt.space} 动作需要 --control {fmt.controller}")
    trained = OmegaConf.to_container(data.simulation, resolve=True)
    for meta in (trained, cfg):
        ms.validate_layout(meta)
        ms.check_guard_version(meta)
    if trained["actual_control"] == cfg["actual_control"]:
        for key in ("action_names", "controller_classes"):
            if key in trained and trained[key] != cfg.get(key):
                raise ValueError(f"同一控制模式的 {key} 与训练时不一致")
    if (trained["robot_type"] != cfg["robot_type"] or trained["state_names"] != cfg["state_names"]
            or list(trained["cameras"].items()) != list(cfg["cameras"].items())
            or trained["control_hz"] != cfg["control_hz"]):
        raise ValueError("模型和运行环境的本体、状态、相机或频率不一致")
    if not np.allclose(base_matrix(trained["robot_spec"]), base_matrix(cfg["robot_spec"]), atol=1e-6, rtol=0):
        raise ValueError("权重与运行环境基座位姿不一致")
    return ActionCodec(cfg["robot_spec"], fmt)


def load_policy(checkpoint, cfg):
    """校验 ACT 权重与仿真配置，返回按单次观测生成动作块的策略。"""
    import torch
    from omegaconf import OmegaConf

    from starVLA.model.framework.VM4A.ACT import ACT

    checkpoint = Path(checkpoint)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    periods, mode, red_view = [], "native", None
    qpos_only = False
    codec = None
    simulation = None
    if "framework" in weights:  # 兼容初版 act.pt
        f, fps, norm = weights["framework"], weights["fps"], None
        weights = weights["model"]
    else:
        root = checkpoint.parent
        if root.name in ("checkpoints", "final_model"):
            root = root.parent
        saved = OmegaConf.load(root/"config.yaml")
        d = saved.datasets.vla_data
        f, fps, norm = saved.framework, d.fps, d.stats
        simulation = d.get("simulation")
        qpos_only = bool(simulation and simulation.get("observation") == "qpos")
        periods = list(d.get("time_periods", []))
        mode = action_representation(d)
        red_view = d.get("initial_red_view")
        if red_view and red_view not in cfg["cameras"]:
            raise ValueError(f"缺少首帧参照相机 {red_view}")
        if "action" in d:
            if mode != "native" or red_view or qpos_only:
                raise ValueError("模型的版本化动作与旧版配置冲突")
            codec = checkpoint_codec(d, cfg)
        elif mode != "native":
            check_tcp_layout(cfg["state_names"], cfg["action_names"], cfg["robot_type"], cfg["alignment"])
            if cfg["actual_control"] != "pd_ee_delta_pose":
                raise ValueError("末端目标权重需要 pd_ee_delta_pose 控制器")
        if cfg["alignment"] != d.alignment:
            raise ValueError(f"请按训练配置指定 --alignment {d.alignment}")
    if (f["chunk_size"], f["image_size"][0], fps) != (cfg["horizon"], cfg["size"], cfg["control_hz"]):
        raise ValueError("权重与任务的动作长度、图像尺寸或控制频率不匹配")
    state_dim = cfg["qdim"] if qpos_only else len(cfg["state_names"])
    expected_dim = (2 if red_view else state_dim) + 2 * len(periods)
    if qpos_only and (mode != "native" or red_view):
        raise ValueError("官方 qpos 数据只支持原生控制动作与关节观测")
    cameras = list(cfg["cameras"].values()) if qpos_only else list(cfg["cameras"])
    action_dim = codec.dim if codec else len(cfg["action_names"])
    if (f["action_dim"] != action_dim or f["state_dim"] != expected_dim
            or len(cameras) != len(f["image_keys"]) or set(cameras) != set(f["image_keys"])
            or (not qpos_only and cameras != list(f["image_keys"]))):
        raise ValueError("权重与当前动作、本体状态或相机顺序不匹配")
    # 新末端目标启用保护。原生指令继承采集约束，兼容没有保护标记的旧权重。
    guard_version = 1 if codec and codec.fmt.space == "eef" else None
    if not codec and simulation:
        runtime = cfg.copy()
        if "ik_guard_version" in simulation:
            guard_version = simulation.ik_guard_version
            runtime.setdefault("ik_guard_version", guard_version)
        ms.check_interface(simulation, runtime)
    order = [cameras.index(key) for key in f["image_keys"]]
    f["pretrained_backbone_weights"] = None
    model = ACT(OmegaConf.create({"framework": f}))
    model.load_state_dict(weights, strict=True)
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    if norm:
        norm = OmegaConf.to_container(norm, resolve=True)

    reference = None

    def predict(obs):
        nonlocal reference
        x = obs["state"][:state_dim] if qpos_only else obs["state"]
        # 在推理开始时固定参考点。异步队列只接收还原后的目标，过期丢帧不会改变原点。
        anchor = x[9:12].copy() if mode == "relative" else None
        if red_view:
            # 预热和每个回合都会从第 0 步开始。保留双相机实时图像，只缓存首帧的二维视觉参照。
            if obs["step"] == 0:
                reference = red_centroid(obs["image"][list(cfg["cameras"]).index(red_view)])
            if reference is None:
                raise ValueError("首帧参照策略应从第 0 步开始推理")
            x = reference
        if periods:
            x = time_state(x, obs["step"], periods)
        if norm:
            x = normalize(x, norm["state"])
        views = [obs["image"][i] for i in order]
        a = model.predict_action(examples=[dict(image=views, state=x)])["normalized_actions"][0]
        if norm:
            a = normalize(a, norm["action"], inverse=True)
        return relative_tcp_chunk(a, anchor, inverse=True) if anchor is not None else a
    if guard_version is not None:
        cfg["ik_guard_version"] = guard_version
    if codec:
        predict.codec = codec
    elif mode != "native":
        predict.to_control = tcp_control
    return predict
