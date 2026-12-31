"""从 StarVLA 根目录运行 python -m examples.simBenchmarks.ManiSkill.run。"""
import argparse
import importlib
import json
from pathlib import Path
from time import strftime
from uuid import uuid4

import yaml

from starVLA.simulation import maniskill as ms
from starVLA.simulation.settings import mark_sources, runtime_versions
from starVLA.simulation.maniskill.collection import convert_official, record_solutions, run_series, select_checkpoint
from starVLA.simulation.evaluator import run_episode  # noqa: F401
from starVLA.simulation.maniskill import controller_for  # noqa: F401
from starVLA.simulation.policy import load_policy  # noqa: F401
from starVLA.simulation.maniskill.trajectory import Trajectories, merge_native, replay_official

from starVLA.simulation.scheduling import Scheduler, validate_rates

from .configs import DEFAULT_CONFIG, config_path, resolve_config


def scan_assets(root):
    """索引有独立碰撞文件的模型，不读取模型本身，不猜测物理参数。"""
    if root is None:
        return []
    if not root.is_dir():
        raise NotADirectoryError(root)
    files = []
    for visual in sorted(root.rglob("*.glb")):
        if visual.parent.name != "visual":
            continue
        parent = visual.parent.parent
        collision = parent/"collision"/visual.name
        if collision.is_file():
            files.append(dict(root=str(parent), visual="visual/"+visual.name, collision="collision/"+visual.name))
    return files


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
    group.add_argument("--parallel", type=int, help="步进脚本 --record 的独立录制进程数量")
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
    group.add_argument("--delay-ms", type=int)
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


def prepare(args, parser, raw):
    """校验运行方式并确定任务、动作和时钟。回放只允许覆盖输出及渲染相关参数。"""
    from .experts.official import needs_planner
    from .tasks import TASK

    if not isinstance(raw, dict):
        parser.error("任务 YAML 顶层必须是键值表")
    protected = {"timing_sources", "config_sources", "config_overrides", "runtime_versions", "operation",
                 "checkpoint", "select_from", "replay", "collect", "merge", "record", "native_rates", "parallel"}
    if args.checkpoint or args.select_from:
        protected.difference_update({"checkpoint", "select_from"})
    if protected & raw.keys():
        parser.error(f"任务 YAML 不接受运行时字段或操作参数 {sorted(protected & raw.keys())}")
    option_names = ("env_id", "robot", "policy", "control", "mode", "alignment", "episodes", "seed", "scheduler",
                    "steps", "delay_ms", "refresh", "inference_hz", "action_hz", "control_hz", "horizon",
                    "video", "modules", "rgb_readback", "clock_wait",
                    "instruction", "per_cell", "attempts", "teleop_input", "teleop_port", "size", "camera_hz")
    overrides = {k: vars(args)[k] for k in option_names if vars(args)[k] is not None}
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
    expert_options = ("per_cell", "attempts", "teleop_port", "teleop_input")
    if (args.checkpoint or args.select_from) and any(k in overrides for k in ("policy", *expert_options)):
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
    ms.load_registry(cfg.get("modules", ()))
    if args.checkpoint or args.select_from:
        # 权重评测不使用 YAML 中的脚本专家，候选权重由筛选器逐个记录。
        cfg["config_overrides"]["policy"] = dict(value=cfg["policy"], source=cfg["config_sources"]["policy"])
        cfg.update(policy="act_checkpoint")
        for key in ("checkpoint", "select_from", *expert_options):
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
                                             or cfg["per_cell"] < 1):
        parser.error("--per-cell 只用于 feedback，不能与 --episodes 同时指定")
    port = cfg.get("teleop_port")
    if port is not None and (not 0 <= port <= 65535 or cfg.get("teleop_input")):
        parser.error("遥操作端口或输入方式无效")
    if (port is not None or cfg.get("teleop_input")) and cfg["policy"] != "teleop":
        parser.error("遥操作参数需要 --policy teleop")
    if cfg.get("attempts") is not None and not solver:
        parser.error("--attempts 只用于整回合专家")
    if solver:
        if any(k in cfg for k in ("inference_hz", "action_hz", "scheduler")) or any(
                k in overrides for k in ("horizon", "refresh")):
            parser.error("整回合专家自行推进环境，不使用模型时序参数")
        if args.mode not in (None, "step") or args.delay_ms:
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
    if cfg["mode"] not in {"step", "realtime_sync", "realtime_async"}:
        parser.error("未知执行模式")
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
    if scripted and cfg.get("action_hz", cfg["control_hz"]) != cfg["control_hz"]:
        parser.error("内置逐步脚本按控制周期生成动作，不能重解释 action_hz")
    if args.dataset_format == "maniskill" and (cfg["alignment"] != "latest" or args.camera_hz):
        parser.error("官方格式每个控制步一帧，只支持 latest。独立拍摄时钟请选择 StarVLA 格式")
    if not cfg.get("instruction") and cfg["env_id"] == ms.PICK:
        cfg["instruction"] = TASK
    if not cfg.get("instruction") and cfg["policy"] == "push":
        cfg["instruction"] = "Push the cube into the target circle."
    if (args.collect or args.record) and cfg["policy"] in ("hold", "random"):
        parser.error("预览策略不能采集示范，请指定专家")
    if args.collect and not cfg.get("instruction"):
        parser.error("采集需要在 YAML 设置 instruction 或指定 --instruction")
    if args.parallel is not None:
        if (not args.record or args.collect or args.inspect or args.replay or args.checkpoint or args.select_from
                or cfg["mode"] != "step" or cfg["policy"] not in ("table", "pick", "push")
                or cfg.get("scheduler") or cfg["delay_ms"] or not 1 <= args.parallel <= cfg["episodes"]):
            parser.error("--parallel 只支持 step 模式的 pick、push 或 table 脚本 --record，"
                         "不能注入延迟或指定调度器，数量需在 1 到回合数之间")
        cfg["parallel"] = args.parallel
        mark_sources(cfg, "cli", "parallel")
    cfg["operation"] = ("inspect" if args.inspect else "select" if args.select_from else
                        "convert" if args.target_control or args.dataset_format == "maniskill" else
                        "replay" if source else "collect" if args.collect else "record" if args.record else "evaluate")
    cfg["config_file"] = str(args.config)
    if args.collect:
        cfg["dataset"] = str(args.collect)
    mark_sources(cfg, "cli", "operation", "dataset")
    mark_sources(cfg, "default" if args.config == DEFAULT_CONFIG else "cli", "config_file")
    return cfg, source, solver


def load_scheduler(path):
    """仅解析用户指定的本地扩展。回放不载入归档中的代码路径。"""
    if path is None:
        return Scheduler
    module, sep, name = path.partition(":")
    if not sep or not name.isidentifier() or not all(x.isidentifier() for x in module.split(".")):
        raise ValueError("调度器使用 package.module:ClassName")
    cls = getattr(importlib.import_module(module), name, None)
    if not isinstance(cls, type) or not issubclass(cls, Scheduler):
        raise ValueError(f"{path} 需要继承 Scheduler")
    return cls


def main(argv=None):
    from .experts.official import needs_planner, run_planner
    from .tasks import make

    parser = build_parser()
    args = parser.parse_args(argv)
    if args.merge:
        if not args.output or len(args.merge) < 2 or any(
                value != parser.get_default(key) for key, value in vars(args).items() if key not in {"merge", "output"}):
            parser.error("合并请单独使用 --merge 目录1 目录2 ... --output 新目录")
        count = merge_native(args.merge, args.output)
        print(f"已合并 {count} 条原生示范到 {args.output}")
        return
    raw = {} if args.config.resolve() == DEFAULT_CONFIG.resolve() else yaml.safe_load(args.config.read_text())
    if not isinstance(raw, dict):
        parser.error("任务 YAML 顶层必须是键值表")
    if args.list or args.export_gallery:
        only = {"config", "list", "export_gallery", "modules", "asset_root"}
        if args.list and args.policy == "motionplanning":
            only = {"list", "policy"}
        if (args.list and args.export_gallery) or any(
                value != parser.get_default(k) for k, value in vars(args).items() if k not in only):
            parser.error("注册表、规划目录与展厅导出请单独执行，不能混用评测或采集参数")
    elif args.asset_root is not None:
        parser.error("--asset-root 只用于 --list 或 --export-gallery")
    if args.list and args.policy == "motionplanning":
        return run_planner()
    if args.list or args.export_gallery:
        modules = args.modules or raw.get("modules", [])
        index = dict(ms.catalog(modules), modules=modules, meshes=scan_assets(args.asset_root))
        if args.export_gallery:
            path = Path(__file__).with_name("gallery")/"registry.js"
            path.write_text("const registry = "+json.dumps(index, indent=2)+";\n")
            print(path)
        else:
            print(json.dumps(index, indent=2))
        return
    cfg, source, solver = prepare(args, parser, raw)
    cfg["runtime_versions"] = dict(main=runtime_versions())
    scheduler = load_scheduler(cfg.get("scheduler"))
    if args.inspect:
        env = make(cfg)
        try:
            ms.configure(env, cfg)
            ms.action_layout(env, cfg)
            print(json.dumps(cfg, indent=2, ensure_ascii=False))
        finally:
            env.close()
        return
    if args.checkpoint and not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if args.select_from and not (args.select_from/"validation.jsonl").is_file():
        raise FileNotFoundError(args.select_from/"validation.jsonl")
    run_id = strftime("maniskill_%Y%m%d_%H%M%S_") + uuid4().hex[:6]
    out = args.output or Path("playground/Checkpoints/experiments") / run_id
    out.mkdir(parents=True, exist_ok=False)
    print("输出", out, flush=True)
    (out/"config.json").write_text(json.dumps(cfg, indent=2))
    if cfg.get("parallel", 1) > 1:
        from starVLA.simulation.maniskill.parallel import parallel_record
        return parallel_record(cfg, make, out)
    if args.select_from:
        return select_checkpoint(args.select_from, out, cfg, make, scheduler_factory=scheduler)
    convert = args.dataset_format == "maniskill"
    if solver:
        if needs_planner(cfg):
            saved = run_planner(out)
        else:
            saved = record_solutions(cfg, make, out)
        if not saved:
            print("未提交成功示范，未创建数据集")
            return
    elif not source and convert:
        run_series(cfg, make, out, record=True, checkpoint=args.checkpoint, scheduler_factory=scheduler)
    if not source and (solver or convert):
        if not args.collect and not args.target_control and args.replay_engine == "starvla":
            return
        source = Trajectories(out)
        previous = cfg
        cfg = resolve_config(source.settings(), dict(modules=previous.get("modules", []),
                                                     render_device=previous["render_device"], video=previous["video"]))
        cfg.update(runtime_versions=source.recorded.get("runtime_versions", previous["runtime_versions"]),
                   operation=previous["operation"], config_file=previous["config_file"], replay=str(source.path))
        if args.collect:
            cfg["dataset"] = str(args.collect)
        for field in ("modules", "render_device", "video", "operation", "config_file", "dataset"):
            if field in cfg:
                cfg["config_sources"][field] = previous["config_sources"].get(field, "default")
        mark_sources(cfg, "trajectory", "replay")
    if args.replay_engine == "maniskill" or args.target_control or convert:
        source, cfg = replay_official(source, cfg, make, out / "replayed",
                                      target_control=args.target_control, rgb=convert)
        (out/"config.json").write_text(json.dumps(cfg, indent=2))
        if convert:
            convert_official(args.collect, cfg, source)
            print("已导出官方格式", args.collect, flush=True)
            return
        if not args.collect and not cfg["video"]:
            print("已通过官方回放", source.path, flush=True)
            return
    return run_series(cfg, make, out, source=source, dataset=args.collect, scheduler_factory=scheduler,
                      record=args.record, checkpoint=args.checkpoint)


if __name__ == "__main__":
    main()
