"""仿真策略的输入输出约定，两种配方都复用 StarVLA 已注册的模型。"""
import numpy as np


def configure_framework(f):
    """单次观测，返回从该观测起算的整个动作块。禁止用重复帧冒充观测历史。"""
    name = f.get("name", "ACT")
    if name not in ("ACT", "DiffusionPolicy"):
        raise ValueError(f"{name} 尚未声明仿真输入及动作解码方式")
    module = "starVLA.model.framework.VM4A."+name
    if f.get("module", module) != module or f.get("n_obs_steps", 1) != 1:
        raise ValueError("仿真策略需要匹配的 StarVLA 模块和单步观测")
    f.name, f.module, f.n_obs_steps = name, module, 1
    h = f.chunk_size
    if type(h) is not int or h < 1:
        raise ValueError("模型 chunk_size 必须是正整数")
    if name == "DiffusionPolicy":
        if any(f.get(k, h) != h for k in ("n_action_steps", "horizon")):
            raise ValueError("DiffusionPolicy 的输出和扩散长度必须与 chunk_size 一致")
        dims = f.get("down_dims", (256, 512, 1024))
        if len(dims) < 2 or h % (2**(len(dims)-1)):
            raise ValueError("扩散长度必须能整除各级下采样倍率")
        if not f.get("obs_as_global_cond", True):
            raise ValueError("单步示范要求 obs_as_global_cond=true")
        steps = f.get("num_train_timesteps", 100)
        infer = f.get("num_inference_steps")
        if type(steps) is not int or steps < 1 or (infer is not None and (
                type(infer) is not int or not 0 < infer <= steps)):
            raise ValueError("扩散推理次数应在 1 和训练时间步数之间")
        f.horizon = f.n_action_steps = h
    return name


def create_model(cfg):
    from starVLA.model.framework.base_framework import build_framework
    configure_framework(cfg.framework)
    return build_framework(cfg)


def policy_spec(f, d):
    """保存模型真正消费的字段。任务指令只用于数据溯源，未作为这两个模型的输入。"""
    name = configure_framework(f)
    meta = d.simulation
    action = d.get("action")
    return dict(version=1, model=name, views=list(f.image_keys), image_size=list(f.image_size),
                state="qpos" if meta.get("observation") == "qpos" else d.alignment,
                state_dim=f.state_dim, instruction=meta.get("instruction"), uses_language=False,
                state_normalization="mean_std", action_normalization=(
                    "midpoint_half_range" if name == "DiffusionPolicy" else "mean_std"),
                action_space=action.space if action else meta.actual_control,
                representation=action.get("representation", "relative") if action else d.get("action_representation", "native"),
                action_dim=f.action_dim, horizon=f.chunk_size, action_hz=d.fps)


def check_policy_spec(f, d):
    expected = policy_spec(f, d)
    if d.get("policy_spec") is None:
        if expected["model"] != "ACT":
            raise ValueError("缺少策略输入输出说明 policy_spec")
        return  # Phase 3 及以前的 ACT 仍由调用方核验本体、视角和控制器。
    if d.policy_spec != expected:
        raise ValueError("模型声明与训练数据的视角、状态、归一化或动作时序不符")
    for key in ("action", "state"):
        mean, std = (np.asarray(d.stats[key][k], dtype=float) for k in ("mean", "std"))
        if (mean.shape != (expected[key+"_dim"],) or std.shape != mean.shape or (std <= 0).any()
                or not np.isfinite(mean).all() or not np.isfinite(std).all()):
            raise ValueError(f"{key} 归一化参数与模型不匹配")


def restore_progress(model, consumed_batches):
    # 仓库 DP 在每次训练前向更新一次 EMA。权重已随模型保存，计数从同一数据游标恢复。
    if consumed_batches and hasattr(model, "_ema"):
        model._ema.optimization_step = consumed_batches
