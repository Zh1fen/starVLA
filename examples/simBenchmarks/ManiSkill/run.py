"""从 StarVLA 根目录运行 python -m examples.simBenchmarks.ManiSkill.run。"""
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

from starVLA.simulation.scheduling import Scheduler

from .configs import DEFAULT_CONFIG, config_path, resolve_config  # noqa: F401
from .configs.cli import build_parser, prepare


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
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.audit:
        from starVLA.simulation.evaluation.benchmark import audit
        if any(v != parser.get_default(k) for k, v in vars(args).items() if k != "audit"):
            parser.error("--audit 只读取已有目录，不能添加运行参数")
        print(json.dumps(audit(args.audit), indent=2, ensure_ascii=False))
        return

    from .experts.official import needs_planner, run_planner
    from .tasks import make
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
    if args.benchmark:
        from starVLA.simulation.evaluation.benchmark import prepare_plan, run_plan
        plan = prepare_plan(args.benchmark, cfg, args.checkpoint, args.selection_dir)
    run_id = strftime("maniskill_%Y%m%d_%H%M%S_") + uuid4().hex[:6]
    out = args.output or Path("playground/Checkpoints/experiments") / run_id
    out.mkdir(parents=True, exist_ok=False)
    print("输出", out, flush=True)
    (out/"config.json").write_text(json.dumps(cfg, indent=2))
    if args.benchmark:
        from starVLA.simulation.maniskill.collection import evaluation_session
        return run_plan(plan, cfg, out, evaluation_session, make, args.checkpoint)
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
