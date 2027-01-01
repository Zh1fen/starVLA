"""从 StarVLA 根目录运行 python -m examples.simBenchmarks.ManiSkill.run。"""
import argparse
from pathlib import Path

from starVLA.simulation import maniskill as ms
from starVLA.simulation.maniskill.trajectory import Trajectories
from starVLA.simulation.scheduling import validate_rates, validate_strategy
from starVLA.simulation.settings import mark_sources

from . import DEFAULT_CONFIG, config_path, resolve_config

EXEC_OPTIONS = ("latency_ms", "jitter_ms", "cadence", "strategy", "blend_steps")
EXPERT_OPTIONS = ("per_cell", "attempts", "teleop_port", "teleop_input")


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""在仓库根目录用同一入口运行，输出目录必须是新路径。
  --inspect --config examples/simBenchmarks/ManiSkill/configs/piper_x.yaml
  --mode step --record --no-video --output raw
  --replay raw --episodes 1 --collect data --output replay
  --mode step --checkpoint MODEL --seed 6200 --episodes 10""")
    group = parser.add_argument_group("通用任务与输出")
    group.add_argument("--config", type=config_path, default=DEFAULT_CONFIG)
    group.add_argument("--env-id")
    group.add_argument("--robot", help="多机器人用逗号分隔，顺序与任务一致")
    group.add_argument("--control")
    group.add_argument("--module", action="append", dest="modules")
    group.add_argument("--size", type=int, help="相机方形图像边长")
    group.add_argument("--instruction", help="采集指令，未指定时从任务配置读取")
    group.add_argument("--output", type=Path)
    group.add_argument("--seed", type=int)
    group.add_argument("--episodes", type=int)
    group.add_argument("--steps", type=int)
    group.add_argument("--video", action=argparse.BooleanOptionalAction)
    group = parser.add_argument_group("注册表与环境检查")
    group.add_argument("--list", action="store_true", help="列出当前注册表，不创建物理场景")
    group.add_argument("--inspect", action="store_true", help="创建环境并检查观测与动作格式")
    group.add_argument("--asset-root", type=Path, help="为注册表索引 visual、collision 文件夹下的同名 GLB")
    group.add_argument("--export-gallery", action="store_true", help="从当前注册表刷新展厅索引")
    group = parser.add_argument_group("录制与采集")
    group.add_argument("--record", action="store_true", help="只录原生轨迹。--collect 已包含录制")
    group.add_argument("--collect", type=Path, help="导出新的 LeRobot v3 目录。在线采集同时保存原生轨迹")
    group.add_argument("--parallel", type=int, help="步进脚本 --record 的进程数，默认每回合重建场景")
    group.add_argument("--attempts", type=int, help="整回合专家最多尝试的种子数")
    group.add_argument("--per-cell", type=int, help="feedback 专家每个区域成功条数")
    group = parser.add_argument_group("合并、回放与转换")
    group.add_argument("--merge", type=Path, nargs="+", help="按给定顺序合并同一配置的原生轨迹到 --output")
    group.add_argument("--replay", type=Path, help="原生 .h5 + .json、采集目录或历史 .npz")
    group.add_argument("--episode-index", type=int, default=0, help="从清单中第几条开始回放，从 0 计")
    group.add_argument("--replay-engine", choices=["starvla", "maniskill"], default="starvla")
    group.add_argument("--target-control", help="调用官方 CPU 回放工具转换控制模式")
    group.add_argument("--dataset-format", choices=["starvla", "maniskill"], default="starvla",
                        help="LeRobot v3 扩展字段或官方 RGB + qpos 配方")
    group = parser.add_argument_group("模型评测与选择")
    group.add_argument("--checkpoint", type=Path)
    group.add_argument("--benchmark", type=Path, help="按版本化 YAML 在相同种子下对比执行策略")
    group.add_argument("--selection-dir", type=Path, help="绑定 --select-from 的输出目录，检查权重与种子隔离")
    group.add_argument("--audit", type=Path, help="仅用原始日志独立重算一次评测或整组对照")
    group.add_argument("--select-from", type=Path, help="只在验证场景上选择闭环成功率最高的检查点")
    group.add_argument("--policy", help="逐步策略或整回合专家，--list 列出注册项")
    group.add_argument("--scheduler", help="显式指定调度器类，格式为 package.module:ClassName")
    group = parser.add_argument_group("执行时钟与相机")
    group.add_argument("--mode", choices=["step", "realtime_sync", "realtime_async"])
    group.add_argument("--control-hz", type=int, help="控制指令下发频率，物理频率必须为其整数倍")
    group.add_argument("--camera-hz", type=int)
    group.add_argument("--action-hz", type=int, help="策略输出的动作采样频率，加载模型时与训练帧率核对")
    group.add_argument("--horizon", type=int, help="每个动作块的样本数，加载模型时与权重核对")
    group.add_argument("--refresh", type=int, help="每隔若干控制步刷新一次，与 --inference-hz 互斥")
    group.add_argument("--inference-hz", type=float, help="按仿真时间请求推理，不能与 refresh 共用")
    group.add_argument("--delay-ms", type=int, help="真实模型计算前额外等待的毫秒数")
    group.add_argument("--latency-ms", type=float, help="用虚拟时钟指定总延迟，0 表示当步可用")
    group.add_argument("--jitter-ms", type=float, help="围绕额外或总延迟独立均匀采样的半宽")
    group.add_argument("--cadence", choices=["fixed", "adaptive"], help="固定时刻或到期后空闲即提交")
    group.add_argument("--strategy", choices=["latest", "fifo", "blend", "ensemble"])
    group.add_argument("--blend-steps", type=int, help="分配给新旧轨迹过渡的控制步数，默认 4")
    group.add_argument("--clock-wait", choices=["sleep", "yield", "hybrid"],
                        help="实时等待方式，hybrid 在控制周期后半段让出时间片，yield 会额外占用 CPU")
    group.add_argument("--rgb-readback", choices=["auto", "native", "host"],
                        help="RGB 读回方式，auto 对支持的单环境用 Vulkan 主机读回")
    group.add_argument("--alignment", choices=["latest", "aligned"])
    group = parser.add_argument_group("遥操作")
    teleop = group.add_mutually_exclusive_group()
    teleop.add_argument("--teleop-port", type=int, help="无头网页遥操作，仅监听 127.0.0.1，0 为自动选择")
    teleop.add_argument("--teleop-input", help="遥操作 JSON 动作流文件，- 表示标准输入")
    return parser


def _overrides(args, parser, raw):
    if not isinstance(raw, dict):
        parser.error("任务 YAML 顶层必须是键值表")
    protected = {"timing_sources", "config_sources", "config_overrides", "runtime_versions", "operation",
                 "checkpoint", "select_from", "replay", "collect", "merge", "record", "native_rates", "parallel", "benchmark", "selection_dir", "audit"}
    if args.checkpoint or args.select_from:
        protected.difference_update({"checkpoint", "select_from"})
    if protected & raw.keys():
        parser.error(f"任务 YAML 不接受运行时字段或操作参数 {sorted(protected & raw.keys())}")
    option_names = (*EXEC_OPTIONS, "env_id", "robot", "policy", "control", "mode", "alignment", "episodes", "seed", "scheduler",
                    "steps", "delay_ms", "refresh", "inference_hz", "action_hz", "control_hz", "horizon",
                    "video", "modules", "rgb_readback", "clock_wait",
                    "instruction", "per_cell", "attempts", "teleop_input", "teleop_port", "size", "camera_hz")
    overrides = {k: vars(args)[k] for k in option_names if vars(args)[k] is not None}
    if args.selection_dir and not (args.benchmark and args.checkpoint):
        parser.error("--selection-dir 与 --benchmark 和 --checkpoint 一起使用")
    if args.benchmark:
        if (args.inspect or args.replay or args.collect or args.select_from or args.parallel or args.record
                or args.target_control or args.replay_engine != "starvla" or args.scheduler or raw.get("scheduler")):
            parser.error("--benchmark 仅用于内置调度器的独立评测")
        if (any(k in overrides for k in (*EXEC_OPTIONS, "delay_ms", "mode", "inference_hz", "refresh"))
                or any(k in raw for k in EXEC_OPTIONS) or raw.get("delay_ms")):
            parser.error("对照组的延迟、执行方式和时钟请在 --benchmark 文件中定义")
    if any(k in overrides or k in raw for k in EXEC_OPTIONS) and (
            args.replay or args.parallel or args.select_from or args.target_control or args.dataset_format == "maniskill"):
        parser.error("执行策略和延迟参数不能用于轨迹回放、并行录制、转换或权重筛选")
    if args.robot and "," in args.robot:
        overrides["robot"] = args.robot.split(",")
    if args.output and (args.output.exists() or args.output.is_symlink()):
        raise FileExistsError(args.output)
    if args.collect is not None and (args.collect.exists() or args.collect.is_symlink()):
        raise FileExistsError(args.collect)
    if args.output and args.collect and args.output.resolve().is_relative_to(args.collect.resolve()):
        parser.error("运行目录不能放在待创建的数据集目录内")
    if sum(map(bool, (args.replay, args.checkpoint, args.select_from, args.inspect))) > 1:
        parser.error("回放、模型评测、筛选和检查请分开执行")
    if (args.record or args.collect) and (args.select_from or args.inspect):
        parser.error("采集与权重筛选或环境检查不能同时执行")
    if (args.checkpoint or args.select_from) and any(k in overrides for k in ("policy", *EXPERT_OPTIONS)):
        parser.error("权重评测或筛选不能同时指定 --policy 或专家专用参数")
    if args.inspect and (args.output or args.target_control or args.replay_engine != "starvla"):
        parser.error("--inspect 只显示环境配置，不能同时指定输出目录或转换")
    if args.replay and args.record:
        parser.error("回放会自动保存必要的派生轨迹，无需 --record")
    if args.episode_index < 0 or (args.attempts is not None and args.attempts < 1):
        parser.error("起始回合下标不能为负，最大尝试次数必须为正")
    if args.episode_index and not args.replay:
        parser.error("--episode-index 需要 --replay")
    if args.dataset_format == "maniskill" and not args.collect:
        parser.error("官方格式转换需要 --collect 目录")
    return overrides


def _scene(args, parser, raw, overrides):
    source = None
    if args.replay:
        if any(k in overrides or k in raw for k in ("inference_hz", "action_hz", "scheduler")) or (
                args.horizon is not None or args.control_hz is not None):
            parser.error("原始轨迹按实际控制步回放，不能覆盖调度器、动作块或控制与推理频率")
        if any(v is not None for v in (args.seed, args.steps, args.policy, args.control, args.refresh,
                                       args.delay_ms, args.teleop_input, args.teleop_port,
                                       args.per_cell, args.attempts)):
            parser.error("回放的种子、步数、原控制器和动作由源文件决定。转换控制器使用 --target-control")
        if args.mode not in (None, "step"):
            parser.error("轨迹回放使用 step 模式")
        source = Trajectories(args.replay, args.episode_index, args.episodes)
        if not source.native and (args.target_control or args.replay_engine == "maniskill"
                                  or args.dataset_format == "maniskill"):
            parser.error("官方回放和转换需要原生 HDF5，NPZ 请使用默认回放")
        base = source.settings()
        for key in ("env_id", "robot", "control", "physics_hz", "control_hz"):
            value = overrides.get(key, raw.get(key))
            if value is not None and base.get(key) is not None and value != base[key]:
                parser.error(f"回放参数 {key} 与原始轨迹冲突")
        visual = {"size", "modules", "cameras", "instruction", "alignment", "render_device",
                  "rgb_readback", "camera_hz", "video"} & raw.keys()
        base.update({k: raw[k] for k in visual})
        overrides.pop("episodes", None)
        cfg = resolve_config(base, overrides, replay_yaml=visual)
        for key in raw.keys()-visual:
            if key not in cfg or raw[key] != cfg[key]:
                cfg["config_overrides"][key] = dict(value=raw[key], source="yaml")
        cfg["replay"] = str(source.path)
        mark_sources(cfg, "cli", "replay")
        if args.episodes is not None:
            mark_sources(cfg, "cli", "episodes")
    else:
        try:
            cfg = resolve_config(raw, overrides)
        except ValueError as exc:
            parser.error(str(exc))
        cfg["fixed_steps"] = args.steps is not None or cfg["timing_sources"]["steps"] == "duration"
    return cfg, source


def _bind_policy(args, parser, cfg, source, raw, overrides):
    from ..experts.official import needs_planner

    ms.load_registry(cfg.get("modules", ()))
    if args.checkpoint or args.select_from:
        # 权重评测不使用 YAML 中的脚本专家，候选权重由筛选器逐个记录。
        cfg["config_overrides"]["policy"] = dict(value=cfg["policy"], source=cfg["config_sources"]["policy"])
        # 模型类型由 load_policy 核对权重目录中的 config.yaml 后绑定。
        cfg.update(policy="checkpoint")
        for key in ("checkpoint", "select_from", *EXPERT_OPTIONS):
            if key in cfg:
                cfg["config_overrides"][key] = dict(value=cfg.pop(key), source=cfg["config_sources"][key])
        if args.checkpoint:
            cfg["checkpoint"] = str(args.checkpoint)
        else:
            cfg["select_from"] = str(args.select_from)
        mark_sources(cfg, "cli", "checkpoint", "select_from")
        mark_sources(cfg, "checkpoint", "policy")
        solver = None
    else:
        solver = ms.solver(cfg["policy"])
    if solver and not (args.record or args.collect or args.inspect):
        parser.error("整回合示范需要 --record 或 --collect")
    if (args.target_control or args.replay_engine == "maniskill") and not (source or solver):
        parser.error("官方重放与控制器转换需要原生 HDF5 或整回合专家")
    if cfg.get("per_cell") is not None and (args.episodes is not None or cfg["policy"] != "feedback"
                                             or type(cfg["per_cell"]) is not int or cfg["per_cell"] < 1):
        parser.error("--per-cell 只用于 feedback，不能与 --episodes 同时指定")
    port = cfg.get("teleop_port")
    if port is not None and (type(port) is not int or not 0 <= port <= 65535 or cfg.get("teleop_input")):
        parser.error("遥操作端口或输入方式无效")
    if (port is not None or cfg.get("teleop_input")) and cfg["policy"] != "teleop":
        parser.error("遥操作参数需要 --policy teleop")
    if cfg.get("attempts") is not None and (type(cfg["attempts"]) is not int or cfg["attempts"] < 1):
        parser.error("--attempts 必须为正整数")
    if cfg.get("attempts") is not None and not solver:
        parser.error("--attempts 只用于整回合专家")
    if solver:
        if any(k in cfg for k in (*EXEC_OPTIONS, "inference_hz", "action_hz", "scheduler")) or any(
                k in overrides or k in raw for k in ("horizon", "refresh")):
            parser.error("整回合专家自行推进环境，不使用模型时序参数")
        if (overrides.get("mode", raw.get("mode", "step")) != "step"
                or type(cfg["delay_ms"]) is not int or cfg["delay_ms"] != 0):
            parser.error("整回合专家直接推进环境，请使用 step 模式且不注入延迟")
        cfg.update(mode="step", refresh=1, delay_ms=0)
        cfg["timing_sources"]["refresh"] = "solver"
        mark_sources(cfg, "solver", "mode", "delay_ms")
        if needs_planner(cfg):
            if args.control is None and "control" not in raw:
                cfg["control"] = "pd_joint_pos"
                mark_sources(cfg, "solver", "control")
            if cfg["policy"] == "teleop":
                cfg.setdefault("env_kwargs", {}).setdefault("viewer_camera_configs", {"shader_pack": "minimal"})
    return solver


def _validate_clock(args, parser, cfg):
    if type(cfg.get("seed")) is not int or not 0 <= cfg["seed"] <= 2**32-1:
        parser.error("种子必须是非负的 32 位整数")
    if cfg["mode"] not in {"step", "realtime_sync", "realtime_async"}:
        parser.error("未知执行模式")
    try:
        validate_strategy(cfg)
    except ValueError as exc:
        parser.error(str(exc))
    scripted = cfg["policy"] in ("random", "hold", "pick", "push", "table")
    if not cfg.get("native_rates"):
        try:
            # 只有逐步脚本默认与控制同频。模型和插件的实际采样率可能要等加载后才能确定。
            known = scripted or "action_hz" in cfg
            validate_rates(cfg, check_window=known and not args.inspect)
        except ValueError as exc:
            parser.error(str(exc))
    if any(type(cfg[k]) is not int or cfg[k] <= 0 for k in ("episodes", "steps", "size")) or (
            type(cfg["delay_ms"]) is not int or cfg["delay_ms"] < 0):
        parser.error("分辨率、步数、回合数或延迟无效")
    count = cfg["per_cell"]*16 if cfg.get("per_cell") else cfg["episodes"]
    if ms.solver(cfg["policy"]):
        if cfg.get("attempts", count) < count:
            parser.error("尝试次数必须覆盖请求的轨迹数")
        count = cfg.get("attempts", max(20, 10*count))
    if cfg["seed"] + count > 2**32 and not args.replay:
        parser.error("种子范围超出 32 位整数")
    if scripted and cfg.get("action_hz", cfg["control_hz"]) != cfg["control_hz"]:
        parser.error("内置逐步脚本按控制周期生成动作，不能重解释 action_hz")
    if args.dataset_format == "maniskill" and (cfg["alignment"] != "latest" or args.camera_hz):
        parser.error("官方格式每个控制步一帧，只支持 latest。独立拍摄时钟请选择 StarVLA 格式")


def _operation(args, parser, cfg, source):
    if (args.collect or args.record) and cfg["policy"] in ("hold", "random"):
        parser.error("预览策略不能采集示范，请指定专家")
    if args.collect and not cfg.get("instruction"):
        parser.error("采集需要在 YAML 设置 instruction 或指定 --instruction")
    options = cfg.get("reset_options", {})
    if not isinstance(options, dict) or type(options.get("reconfigure", False)) is not bool:
        parser.error("reset_options 必须是映射，reconfigure 必须是布尔值")
    if (args.benchmark or args.select_from) and options.get("reconfigure") is False:
        parser.error("同种子筛选要求逐回合重建场景，不能关闭 reconfigure")
    if (args.benchmark or args.select_from or args.checkpoint) and "reconfigure" not in options:
        if "reset_options" in cfg:
            cfg["config_overrides"]["reset_options"] = dict(value=options, source="yaml")
        cfg["reset_options"] = dict(options, reconfigure=True)
        mark_sources(cfg, "evaluation", "reset_options")
    if args.parallel is not None:
        if (not args.record or args.collect or args.inspect or args.replay or args.checkpoint or args.select_from
                or cfg["mode"] != "step" or cfg["policy"] not in ("table", "pick", "push")
                or cfg.get("scheduler") or cfg["delay_ms"] or not 1 <= args.parallel <= cfg["episodes"]):
            parser.error("--parallel 只支持 step 模式的 pick、push 或 table 脚本 --record，"
                         "不能注入延迟或指定调度器，数量需在 1 到回合数之间")
        cfg["parallel"] = args.parallel
        mark_sources(cfg, "cli", "parallel")
        # 原生物理场景可能保留接触求解历史，进程分区会改变前一个回合。
        # 显式 --parallel 1 是相同重置条件下的单进程对照。
        if "reconfigure" not in options:
            cfg["reset_options"] = dict(options, reconfigure=True)
            mark_sources(cfg, "partition", "reset_options")
    cfg["operation"] = ("inspect" if args.inspect else "select" if args.select_from else
                        "convert" if args.target_control or args.dataset_format == "maniskill" else
                        "replay" if source else "collect" if args.collect else "record" if args.record else "evaluate")
    cfg["config_file"] = str(args.config)
    if args.collect:
        cfg["dataset"] = str(args.collect)
    mark_sources(cfg, "cli", "operation", "dataset")
    mark_sources(cfg, "default" if args.config == DEFAULT_CONFIG else "cli", "config_file")


def prepare(args, parser, raw):
    """在创建输出目录之前，核对运行方式、任务、策略和时钟。"""
    from ..tasks import TASK

    overrides = _overrides(args, parser, raw)
    cfg, source = _scene(args, parser, raw, overrides)
    solver = _bind_policy(args, parser, cfg, source, raw, overrides)
    _validate_clock(args, parser, cfg)
    if not cfg.get("instruction") and cfg["env_id"] == ms.PICK:
        cfg["instruction"] = TASK
    if not cfg.get("instruction") and cfg["policy"] == "push":
        cfg["instruction"] = "Push the cube into the target circle."
    _operation(args, parser, cfg, source)
    return cfg, source, solver
