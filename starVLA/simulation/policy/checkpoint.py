"""仿真权重适配。等待动作生效的期间，已解码的目标固定在请求时刻的坐标系。"""
import json
from pathlib import Path

import numpy as np

from ..scheduling import ActionSpec
from ..settings import mark_sources
from ..robot.embodiment import check_guard_version, check_interface, validate_layout
from . import legacy
from .models import check_policy_spec, create_model


def _validation_history(root):
    path = root/"validation.jsonl"
    history = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            step = row["step"]
            if type(step) is not int or step <= 0 or not np.isfinite(row["val_l1"]):
                raise ValueError("验证记录的步数或损失无效")
            if "model" in row and row["model"] != f"best_loss_step_{step}.pt":
                raise ValueError("最优权重与验证步数不符")
            history[step] = row
    return history


def _write_history(root, history):
    # 日志是唯一的发布记录。便捷索引即使中断也可由它重建，筛选器不读可变别名。
    path = root/"validation.jsonl"
    tmp = root/".validation.tmp"
    tmp.write_text("".join(json.dumps(r)+"\n" for r in history.values()))
    tmp.replace(path)
    info = root/"best_loss.json"
    best = min((r for r in history.values() if "model" in r), key=lambda r: r["val_l1"], default=None)
    if best is not None:
        tmp = root/".best_loss.tmp"
        tmp.write_text(json.dumps(best))
        tmp.replace(info)
    elif not history:
        info.unlink(missing_ok=True)


def publish_validation(root, record, weights):
    """先发布按步数命名的权重，再原子提交验证历史。单个训练目录只允许一个写入者。"""
    import torch

    history = _validation_history(root)
    step = record["step"]
    if type(step) is not int or step <= max(history, default=0) or not np.isfinite(record["val_l1"]):
        raise ValueError("验证进度未递增或损失无效，请检查续训进度")
    if all(record["val_l1"] < row["val_l1"] for row in history.values()):
        path = root/f"best_loss_step_{step}.pt"
        tmp = path.with_suffix(".tmp")
        try:
            torch.save(weights, tmp)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        record = dict(record, model=path.name)
    history[step] = record
    _write_history(root, history)


def recover_validation(root, completed):
    """恢复到最后完整训练断点，丢弃之后的验证记录，保留未引用的权重文件。"""
    history = {n: row for n, row in _validation_history(root).items() if n <= completed}
    _write_history(root, history)


def checkpoint_candidates(root):
    """同一步优先完整断点。旧版可变 best_loss.pt 无法核对步数，只允许显式加载。"""
    history = _validation_history(root)
    candidates = {}
    for marker in (root/"checkpoints").glob("steps_*_state/complete.json"):
        row = json.loads(marker.read_text())
        step = row["step"]
        path = marker.parent.parent/f"steps_{step}_pytorch_model.pt"
        if (type(step) is not int or step < 1 or marker.parent.name != f"steps_{step}_state"
                or row.get("model") != path.name or not path.is_file()):
            raise ValueError(f"断点目录、发布记录与权重不一致 {marker}")
        candidates[step] = path
    best = min((r for r in history.values() if "model" in r), key=lambda r: r["val_l1"], default=None)
    if best is not None and best["step"] not in candidates:
        path = root/best["model"]
        if not path.is_file():
            raise FileNotFoundError(f"缺少已发布的最优权重 {path}")
        candidates[best["step"]] = path
    if not candidates:
        raise FileNotFoundError(f"未找到可核对步数的权重 {root}，旧版 best_loss.pt 请使用 --checkpoint")
    return {step: row["val_l1"] for step, row in history.items()}, candidates


def normalize(x, spec, inverse=False):
    mean, std = (np.asarray(spec[k], dtype=np.float32) for k in ("mean", "std"))
    return x*std+mean if inverse else (x-mean)/std


def checkpoint_codec(data, cfg):
    """训练示范和执行器可以使用不同原生动作，两端必须指向同一物理本体。"""
    from omegaconf import OmegaConf
    from ..robot.action import ActionCodec, ActionFormat, base_matrix

    fmt = ActionFormat(**data.action)
    if cfg["actual_control"] != fmt.controller:
        raise ValueError(f"当前模型的 {fmt.space} 动作需要 --control {fmt.controller}")
    trained = OmegaConf.to_container(data.simulation, resolve=True)
    for meta in (trained, cfg):
        validate_layout(meta)
        check_guard_version(meta)
    if trained["actual_control"] == cfg["actual_control"]:
        for key in ("action_names", "controller_classes"):
            if key in trained and trained[key] != cfg.get(key):
                raise ValueError(f"同一控制模式的 {key} 与训练时不一致")
    if (trained["robot_type"] != cfg["robot_type"] or trained["state_names"] != cfg["state_names"]
            or list(trained["cameras"].items()) != list(cfg["cameras"].items())):
        raise ValueError("模型和运行环境的本体、状态或相机不一致")
    if not np.allclose(base_matrix(trained["robot_spec"]), base_matrix(cfg["robot_spec"]), atol=1e-6, rtol=0):
        raise ValueError("权重与运行环境基座位姿不一致")
    return ActionCodec(cfg["robot_spec"], fmt)


def load_policy(checkpoint, cfg):
    """仅加载随 StarVLA 训练配置保存的模型，不从张量维度猜测机器人或控制方式。"""
    import torch
    from omegaconf import OmegaConf

    checkpoint = Path(checkpoint)
    root = checkpoint.parent
    if root.name in ("checkpoints", "final_model"):
        root = root.parent
    if not (root / "config.yaml").is_file():
        raise ValueError("模型权重缺少 config.yaml，无法确定动作语义，请用当前示范重新训练")
    saved = OmegaConf.load(root / "config.yaml")
    d = saved.datasets.vla_data
    if not d.get("simulation") or not d.simulation.get("actual_control"):
        raise ValueError("权重缺少仿真控制器元数据，无法确定动作语义，请重新训练")
    f, fps, norm = saved.framework, d.fps, d.stats
    simulation = d.simulation
    qpos_only = simulation.get("observation") == "qpos"
    mode = legacy.action_representation(d)
    features = legacy.ObservationFeatures(d, cfg["cameras"])
    if features.view and (not features.periods or mode == "native"):
        raise ValueError("首帧红色参照需要时间编码和旧版末端目标")
    codec = None
    if "action" in d:
        if mode != "native" or features.view or qpos_only or d.get("anchor_noise_mm"):
            raise ValueError("模型的版本化动作与旧版配置冲突")
        codec = checkpoint_codec(d, cfg)
    elif mode != "native":
        legacy.check_tcp_layout(cfg["state_names"], cfg["action_names"], cfg["robot_type"], cfg["alignment"])
        if cfg["actual_control"] != "pd_ee_delta_pose":
            raise ValueError("末端目标权重需要 pd_ee_delta_pose 控制器")
    if cfg["alignment"] != d.alignment:
        raise ValueError(f"请按训练配置指定 --alignment {d.alignment}")
    if tuple(f["image_size"]) != (cfg["size"],)*2:
        raise ValueError("权重与任务的图像尺寸不匹配")
    if fps != simulation.get("control_hz"):
        raise ValueError("训练数据帧率与采集时的控制频率不符")
    if not codec and fps != cfg["control_hz"]:
        raise ValueError("原生动作与旧版混合动作要求训练和执行的控制频率一致")
    # 版本化标签先按训练帧率解码为目标，再由执行时的控制器逐步跟踪。
    spec = ActionSpec(f["chunk_size"], fps, f["action_dim"])
    spec.check(cfg, codec.dim if codec else len(cfg["action_names"]))
    state_dim = cfg["qdim"] if qpos_only else len(cfg["state_names"])
    expected_dim = (2 if features.view else state_dim) + 2 * len(features.periods)
    if qpos_only and (mode != "native" or features.view):
        raise ValueError("官方 qpos 数据只支持原生控制动作与关节观测")
    cameras = list(cfg["cameras"].values()) if qpos_only else list(cfg["cameras"])
    action_dim = codec.dim if codec else len(cfg["action_names"])
    if (f["action_dim"] != action_dim or f["state_dim"] != expected_dim
            or len(cameras) != len(f["image_keys"]) or set(cameras) != set(f["image_keys"])
            or (not qpos_only and cameras != list(f["image_keys"]))):
        raise ValueError("权重与当前动作、本体状态或相机顺序不匹配")
    # 新末端目标启用保护。原生指令继承采集约束，兼容没有保护标记的旧权重。
    guard_version = 1 if codec and codec.fmt.space == "eef" else None
    if not codec:
        runtime = cfg.copy()
        if "ik_guard_version" in simulation:
            guard_version = simulation.ik_guard_version
            runtime.setdefault("ik_guard_version", guard_version)
        check_interface(simulation, runtime)
    order = [cameras.index(key) for key in f["image_keys"]]
    check_policy_spec(f, d)
    if f.name == "ACT":
        f.pretrained_backbone_weights = None
    else:
        f.pretrained_backbone = False

    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "framework" in weights:
        raise ValueError("不再支持无独立动作说明的初版 act.pt，请重新训练")
    model = create_model(OmegaConf.create({"framework": f}))
    model.load_state_dict(weights, strict=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    sampling = {}
    if f.name == "DiffusionPolicy":
        # 独立生成器只交给 DDPM。预热后的回合重置与上个回合的请求次数无关。
        sampling["generator"] = torch.Generator(device=device).manual_seed(cfg.get("seed", 0))
        cfg["sampling_seed"] = "episode"
        mark_sources(cfg, "policy", "sampling_seed")
    if norm:
        norm = OmegaConf.to_container(norm, resolve=True)

    def predict(obs):
        state = obs["state"][:state_dim] if qpos_only else obs["state"]
        anchor = legacy.tcp_anchor(state) if mode == "relative" else None
        x = features.online(state, obs)
        if norm:
            x = normalize(x, norm["state"])
        views = [obs["image"][i] for i in order]
        a = model.predict_action(examples=[dict(image=views, state=x)], **sampling)["normalized_actions"][0]
        if norm:
            a = normalize(a, norm["action"], inverse=True)
        return legacy.relative_tcp_chunk(a, anchor, inverse=True) if anchor is not None else a
    if guard_version is not None:
        cfg["ik_guard_version"] = guard_version
    if codec:
        predict.codec = codec
    elif mode != "native":
        predict.to_control = legacy.tcp_control
    cfg["model_name"] = f.name
    cfg["policy"] = "act_checkpoint" if f.name == "ACT" else "diffusion_checkpoint"
    predict.action_spec = spec
    spec.bind(cfg, "checkpoint")
    mark_sources(cfg, "checkpoint", "model_name", "policy", "ik_guard_version")
    predict.supports_warmup = True
    predict.reset = features.reset
    if sampling:
        predict.set_episode_seed = sampling["generator"].manual_seed
    return predict
