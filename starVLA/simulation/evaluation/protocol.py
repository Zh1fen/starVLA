"""固定评测输入与先验分组。协议中只保存 JSON 数据，不从归档载入插件。"""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess

import yaml

from ..execution.latency import clock_kind

VERSION = 1


def digest(data):
    return sha256(json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    result = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def save(path, data):
    """运行目录由入口独占，进度文件必须整体替换。"""
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _command(args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL, timeout=8).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def workload():
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    args = ["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.used,memory.total,utilization.gpu",
            "--format=csv,nounits"]
    if visible:
        args.extend(["-i", visible])
    return dict(time=datetime.now(timezone.utc).isoformat(), host=platform.node(), platform=platform.platform(),
                cpus=os.cpu_count(), load=os.getloadavg() if hasattr(os, "getloadavg") else None,
                cuda_visible=visible, gpu=_command(args) if visible != "" else None)


def checkpoint_identity(checkpoint, selection=None):
    if not checkpoint:
        if selection:
            raise ValueError("selection_dir 需要 --checkpoint")
        return None
    path = Path(checkpoint)
    root = path.parent.parent if path.parent.name in ("checkpoints", "final_model") else path.parent
    config = root/"config.yaml"
    doc = yaml.safe_load(config.read_text())
    data = doc["datasets"]["vla_data"]
    validation = data.get("split", {}).get("validation_seeds", [])
    meta = Path(data["root"])/"meta"/"replay.jsonl" if data.get("root") else None
    training = None
    if meta and meta.is_file():
        with meta.open() as stream:
            seeds = {json.loads(line).get("seed") for line in stream if line.strip()}
        if seeds and all(type(s) is int for s in seeds):
            training = sorted(seeds-set(validation))
    result = dict(path=str(path), sha256=file_hash(path), config_sha256=file_hash(config),
                  model=doc["framework"]["name"], data=data.get("root"), action=data.get("action"),
                  training_seeds=training, validation_seeds=validation, selection_seeds=None)
    if selection:
        chosen = read(selection/"best_success.json")
        settings = read(selection/"config.json")
        candidate = Path(chosen["checkpoint"])
        if candidate.resolve() != path.resolve() and (not candidate.is_file() or file_hash(candidate) != result["sha256"]):
            raise ValueError("所选权重与 --checkpoint 不一致")
        result.update(selection=str(selection), selection_step=chosen["step"],
                      selection_sha256=digest([chosen, settings]),
                      selection_seeds=list(range(settings["seed"], settings["seed"]+settings["episodes"])))
    result["unknown_seed_groups"] = [key for key in ("training_seeds", "validation_seeds", "selection_seeds")
                                     if result[key] is None]
    return result


def _meshes(cfg):
    """桌面自定义网格按实际文件记录，内置几何参数由任务配置固化。"""
    kwargs = cfg.get("env_kwargs", {})
    files = {}
    for item in (kwargs.get("item"), *kwargs.get("props", ())):
        if not isinstance(item, dict) or item.get("shape") != "mesh":
            continue
        root = Path(item.get("root", ".")).expanduser()
        collision = item.get("collision") or []
        for part in (item["visual"], *([collision] if isinstance(collision, str) else collision)):
            path = (root/part).resolve(strict=True)
            if str(path) not in files:
                files[str(path)] = file_hash(path)
    return files


def run_identity(cfg, checkpoint=None, selection=None):
    model = checkpoint_identity(checkpoint, selection)
    seeds = list(range(cfg["seed"], cfg["seed"]+cfg["episodes"]))
    if model and cfg.get("benchmark"):
        groups = [set(model[k] or ()) for k in ("training_seeds", "validation_seeds", "selection_seeds")]
        groups.append(set(seeds))
        if any(a & b for i, a in enumerate(groups) for b in groups[i+1:]):
            raise ValueError("训练、留出、选权重和评测种子必须互斥")
    task = Path(cfg["config_file"]) if cfg.get("config_file") else None
    return dict(version=VERSION, revision=_command(["git", "rev-parse", "HEAD"]),
                task_yaml=file_hash(task) if task and task.is_file() else None,
                meshes=_meshes(cfg), model=model, seeds=seeds, retries=0)


def bind(out, cfg, identity, controller, env):
    """在实际机器人、控制器、动作窗口与相机已解析后固化协议。"""
    clock = clock_kind(cfg)
    record = dict(identity, config_sha256=digest(cfg), env_id=cfg["env_id"], robot=cfg["robot_type"],
                  clock=clock, mode=cfg["mode"], strategy=cfg.get("strategy", "latest"),
                  cadence=cfg.get("cadence", "fixed"), alignment=cfg["alignment"], views=list(cfg["cameras"]),
                  action_spec=cfg["action_spec"], warmup=bool(cfg.get("checkpoint") and
                                                       getattr(controller, "supports_warmup", False)),
                  deadline_s=cfg["steps"]/cfg["control_hz"],
                  budget_rule="extend_plan" if hasattr(controller, "plan") and not cfg.get("fixed_steps") else "fixed",
                  task_limit=getattr(env, "_starvla_max_episode_steps", None),
                  success_rule="terminal_or_budget" if cfg.get("stop_on_done", True) else "final_at_budget",
                  delay=dict(kind="total" if clock == "virtual" else "extra",
                             mean_ms=cfg.get("latency_ms", cfg.get("delay_ms", 0)),
                             jitter_ms=cfg.get("jitter_ms", 0), distribution="uniform" if cfg.get("jitter_ms") else "fixed",
                             generator="episode_seed/request_index", quantization="ceil" if clock == "virtual" else None),
                  hardware=workload())
    save(out/"protocol.json", record)
    return digest(record)
