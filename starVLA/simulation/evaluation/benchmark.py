"""同一任务、同一权重和同一批初态的成对对照。禁止从评测归档动态导入代码。"""
from copy import deepcopy
import re

import numpy as np
import yaml

from ..scheduling import validate_rates
from ..settings import mark_sources
from .audit import audit_series, require
from .protocol import VERSION, digest, read, run_identity, save

FIELDS = {"mode", "strategy", "cadence", "blend_steps", "delay_ms", "latency_ms", "jitter_ms",
          "inference_hz", "refresh"}


def _settings(cfg, spec):
    current = deepcopy(cfg)
    if "refresh" in spec or "inference_hz" in spec:
        for key in ("refresh", "inference_hz"):
            current.pop(key, None)
            current["timing_sources"].pop(key, None)
    current.update(spec, benchmark=True, fixed_steps=True)
    for key in spec.keys() & {"inference_hz", "refresh"}:
        current["timing_sources"][key] = "benchmark"
    mark_sources(current, "benchmark", *spec, "benchmark", "fixed_steps")
    validate_rates(current, check_window=current.get("policy") != "checkpoint")
    return current


def prepare_plan(path, cfg, checkpoint=None, selection=None):
    doc = yaml.safe_load(path.read_text())
    require(isinstance(doc, dict) and set(doc) == {"version", "cases"} and doc["version"] == VERSION,
            "评测 YAML 需要 version: 1 和 cases")
    require(isinstance(doc["cases"], list) and doc["cases"], "缺少评测条件")
    cases = {}
    for row in doc["cases"]:
        require(isinstance(row, dict) and not row.keys()-FIELDS-{"name"}, "未知评测字段")
        name = row.get("name")
        require(isinstance(name, str) and re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", name) and name not in cases,
                f"条件名称无效或重复 {name}")
        require(row.get("mode") in ("step", "realtime_sync", "realtime_async"), "评测条件必须指定 mode")
        spec = {k: v for k, v in row.items() if k != "name"}
        spec.setdefault("delay_ms", 0)
        current = _settings(cfg, spec)
        require(current["mode"] != "step" or current["delay_ms"] == 0, "步进对照不应注入额外延迟")
        cases[name] = spec
    identity = run_identity(dict(cfg, benchmark=True), checkpoint, selection)
    identity.update(cases_sha256=digest(cases), base_sha256=digest(cfg))
    return dict(version=VERSION, identity=identity, cases=cases)


def _aggregate(rows, seeds):
    count = len(seeds)
    outcomes = [r["success"] for r in rows]
    ok = sum(v is True for v in outcomes)
    result = dict(requested=count, completed=len(rows), successes=ok,
                  success_rate=None if None in outcomes else ok/count,
                  failed=sum(v is False for v in outcomes), unknown=sum(v is None for v in outcomes),
                  unsuccessful_seeds=[s for s, v in zip(seeds, outcomes, strict=True) if v is not True])
    for key in ("steps", "physics_steps", "requests", "completed_requests", "completed_unused", "inflight_at_end",
                "accepted", "dispatched_chunks", "applied_chunks", "unused_chunks",
                "missed_requests", "deferred_requests", "expired", "holds", "initial_holds", "later_holds",
                "switches", "blended_steps", "dropped", "arm_rejections"):
        result[key] = sum(r.get(key, 0) for r in rows)
    result["hold_fraction"] = result["holds"]/result["steps"]
    result["rtf"] = sum(r["sim_seconds"] for r in rows)/sum(r["wall_seconds"] for r in rows)
    if rows[0]["clock"] == "wall":
        for kind, denom in (("physics", "physics_steps"), ("control", "steps")):
            key = kind+"_overruns"
            result[key] = sum(r[key] for r in rows)
            result[kind+"_overrun_fraction"] = result[key]/result[denom]

    def median(values):
        finite = [x for x in values if x is not None]
        return float(np.median(finite)) if finite else None
    result["completion_median_s"] = median(r["completion_s"] for r in rows)
    for key in ("policy_ms", "queue_ms", "ready_to_apply_ms", "submit_to_apply_ms", "image_age_ms",
                "first_action_image_age_ms", "action_image_age_ms", "oldest_action_image_age_ms"):
        result[key+"_median_of_p50"] = median(r.get(key, {}).get("p50") for r in rows)
    if rows[0]["clock"] == "wall":
        for key in ("physics_late_ms", "control_late_ms", "action_late_ms"):
            result[key+"_median_of_p99"] = median(r[key]["p99"] for r in rows)
    for key in ("switch_command_change_rad", "switch_position_change_rad", "switch_velocity_change_rad_s",
                "switch_acceleration_change_rad_s2", "jerk_rad_s3"):
        result[key+"_median_of_p95"] = median((r["motion"].get(key) or {}).get("p95") for r in rows)
    return result


def _review_case(root, plan, name, baseline):
    path = root/name
    current = read(path/"config.json")
    spec = plan["cases"][name]
    require(all(current.get(k) == v for k, v in spec.items()), f"{name} 的参数与计划不符")
    initial, rows = audit_series(path, plan["identity"])
    # 排除每组显式可变的调度参数和它们的来源，要求已解析的资源、控制器和观测完全相同。
    common = digest({k: v for k, v in current.items() if k not in FIELDS | {"timing_sources", "config_sources"}})
    if baseline is not None:
        require(common == baseline[0], f"{name} 与首组的有效配置不一致")
        require(initial == baseline[1], f"{name} 与首组的场景初态不一致")
    return (common, initial), _aggregate(rows, plan["identity"]["seeds"])


def _empty(plan):
    size = len(plan["identity"]["seeds"])
    return dict(version=VERSION, requested=len(plan["cases"])*size, completed=0, retries=0, cases={})


def audit(root):
    """纯离线重算。拒绝残缺评测、种子缺失及不同的初态。"""
    if not (root/"plan.json").is_file():
        _, rows = audit_series(root)
        return _aggregate(rows, [r["seed"] for r in rows])
    plan = read(root/"plan.json")
    require(plan["version"] == VERSION and plan["identity"]["base_sha256"] == digest(read(root/"config.json"))
            and plan["identity"]["cases_sha256"] == digest(plan["cases"]), "计划版本、条件或基础配置不符")
    report = _empty(plan)
    initial = None
    for name in plan["cases"]:
        require(re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", name), "非法条件名")
        initial, summary = _review_case(root, plan, name, initial)
        report["cases"][name] = summary
        report["completed"] += summary["completed"]
    return report


def run_plan(plan, cfg, out, session, make, checkpoint):
    save(out/"plan.json", plan)
    report = _empty(plan)
    save(out/"report.json", report)
    base = deepcopy(cfg)
    try:
        with session(base, make, checkpoint) as evaluate:
            return _run_cases(plan, base, out, report, evaluate)
    except Exception as exc:
        if "error" not in report:
            report["error"] = dict(case=None, message=str(exc), recorded=report["completed"])
            save(out/"report.json", report)
        raise


def _run_cases(plan, cfg, out, report, evaluate):
    initial = None
    for name, spec in plan["cases"].items():
        path = out/name
        path.mkdir()
        print("评测组", name, spec, flush=True)
        try:
            evaluate(_settings(cfg, spec), path, plan["identity"])
            initial, summary = _review_case(out, plan, name, initial)
        except Exception as exc:
            report["error"] = dict(case=name, message=str(exc), recorded=len(list(path.glob("episode_*.json"))))
            save(out/"report.json", report)
            raise
        report["completed"] += summary["completed"]
        report["cases"][name] = summary
        save(out/"report.json", report)
        print(f'{name} {summary["successes"]}/{summary["requested"]}，保持 {summary["holds"]}/{summary["steps"]}',
              flush=True)
    return report
