"""逐步事件的纯函数汇总。无需模型、GPU、场景或在线结果。"""
from collections import Counter

import numpy as np

from ..timing import arm_applied, inference_stats, percentiles_ms, realtime_stats, request_stats


def _summary(samples):
    if not len(samples):
        return None
    return dict(zip(("p50", "p95", "p99", "max"), np.percentile(samples, [50, 95, 99, 100]).tolist()))


def _motion(trace, switches):
    """以物理时间计算实测关节的二范数；差分值归到当前命令执行后的状态。"""
    episode = trace["episode"]
    n = episode.get("arm_dof")
    if not n:
        return {}
    hz = episode["control_hz"]
    controls = trace["control"]
    state = np.asarray([r["state"] for r in controls]+[trace["final_state"]], dtype=np.float64)
    delta = np.diff(state[:, :n], axis=0)
    velocity = delta*hz
    change = np.diff(velocity, axis=0)
    acceleration = change*hz
    accel_change = np.diff(acceleration, axis=0)
    jerk = accel_change*hz
    values = {}
    for name, data, offset in (("position_change_rad", delta, 0), ("velocity_change_rad_s", change, 1),
                               ("acceleration_change_rad_s2", accel_change, 2), ("jerk_rad_s3", jerk, 2)):
        norm = np.linalg.norm(data, axis=1)
        values[name] = _summary(norm)
        values["switch_"+name] = _summary([norm[k-offset] for k in switches if k >= offset])
    if episode.get("joint_commands"):
        commands = np.array([r["command"][:n] for r in controls], dtype=np.float64)
        jump = np.linalg.norm(np.diff(commands, axis=0), axis=1)
        values["switch_command_change_rad"] = _summary([jump[k-1] for k in switches])
    return values


def _ages(trace):
    """观测年龄取本步可见帧，动作年龄回溯实际贡献块的请求帧。"""
    rows = trace["control"]
    episode = trace["episode"]
    wall = episode["clock"] == "wall"
    control, hz = episode["control_hz"], episode["physics_hz"]
    frames = {f["frame_id"]: f for f in trace["camera"]}
    images = [frames[r["frame_id"]] for r in rows]
    exposed = [f["captured"] if wall else f["tick"]/hz for f in images]
    age = [(r["observed"] if wall else k/control) - exposed[k] for k, r in enumerate(rows)]
    out = dict(image_age_ms=percentiles_ms(age))
    first, effective, oldest, wait = {}, [], [], []
    for k, row in enumerate(rows):
        if not arm_applied(row):
            continue
        now = row["applied"] if wall else k/control
        src = row["source"]
        parts = row.get("mix") or [(src, row["action_index"], 1.)]
        effective.append(sum((now-exposed[j])*w for j, _, w in parts))
        oldest.append(max(now-exposed[j] for j, _, _ in parts))
        first.setdefault(src, (now, now-exposed[src]))
    if first:
        out["action_image_age_ms"] = percentiles_ms(effective)
        out["oldest_action_image_age_ms"] = percentiles_ms(oldest)
        out["first_action_image_age_ms"] = percentiles_ms([age for _, age in first.values()])
        submits = {q["step"]: q["submitted"] for q in trace["requests"]}
        for src, (now, _) in first.items():
            wait.append(now-(submits[src] if wall else src/control))
        out["submit_to_apply_ms"] = percentiles_ms(wait)
    return out


def summarize(trace):
    """不读取 stats 或 results.json。成功口径与实际终止规则绑定，失败照样统计用时。"""
    ep, rows, frames = trace["episode"], trace["control"], trace["camera"]
    requests, missed = trace["requests"], trace["missed"]
    events = [q for q in requests if "accepted" in q]
    end = rows[-1]["end"]
    elapsed = end - trace["start"]
    seconds = ep["ticks"]/ep["physics_hz"]
    success = rows[-1]["success"]
    onset = next((r["step"] for r in rows if arm_applied(r)), len(rows))
    switches = []
    last = None
    for row in rows:
        if arm_applied(row):
            if last is not None and last != row["source"]:
                switches.append(row["step"])
            last = row["source"]
    holds = sum(r["source"] < 0 for r in rows)
    initial = sum(r["source"] < 0 for r in rows[:onset])
    stats = dict(seed=ep["seed"], success=success, terminated=rows[-1]["terminated"],
                 truncated=rows[-1]["truncated"], step_budget=ep["step_budget"], steps=len(rows),
                 physics_steps=ep["ticks"], sim_seconds=seconds, wall_seconds=elapsed, rtf=seconds/elapsed,
                 completion_s=seconds if success else None,
                 control_overruns=None, physics_overruns=0, frames=len(frames),
                 dropped=len(trace["skipped_frames"]), clock=ep["clock"],
                 holds=holds, hold_fraction=holds/len(rows), initial_holds=initial, later_holds=holds-initial,
                 switches=len(switches), blended_steps=sum(bool(r.get("mix")) for r in rows),
                 unaccepted=len(requests)-len(events), warmup=ep["warmup"],
                 action_spec=ep["action_spec"], scheduler=ep["scheduler"],
                 cpu_control_s=ep["cpu_control_s"], cpu_process_s=ep["cpu_process_s"],
                 missed_reasons=dict(Counter(q["reason"] for q in missed)),
                 deferred_requests=sum(q.get("deferred_steps", 0)>0 for q in requests))
    stats.update(inference_stats(events, rows))
    stats.update(request_stats(requests, missed, rows, seconds, end))
    stats.update(_ages(trace))
    if ep["clock"] == "wall":
        stats.update(realtime_stats(trace))
    else:
        # 离线跑得比真实时间快或慢时，不能把主机时间差当作策略在仿真里的延迟。
        for name in ("ready_to_apply_ms", "infer_to_apply_ms", "request_interval_ms"):
            stats.pop(name, None)
        if len(requests) > 1:
            stats["request_interval_ms"] = percentiles_ms(np.diff([q["step"] for q in requests])/ep["control_hz"])
        first = {}
        for r in rows:
            if arm_applied(r):
                first.setdefault(r["source"], r["step"])
        if first:
            stats["ready_to_apply_ms"] = percentiles_ms([
                (first[q["step"]]-q.get("ready_step", q["step"]))/ep["control_hz"]
                for q in events if q["step"] in first])
    if requests:
        stats["delay_sample_ms"] = _summary([q["delay_sample_ms"] for q in requests])
    if "guard" in rows[0]:
        stats.update(action_guard=ep["guard_counts"], arm_rejections=sum(r["arm_rejected"] for r in rows),
                     accepted_arm_targets=sum(arm_applied(r) for r in rows),
                     gripper_only_steps=sum(r["source"] >= 0 and r["arm_rejected"] for r in rows))
    stats["motion"] = _motion(trace, switches)
    if frames:
        stats.update(rgb_readback=frames[0].get("readback", "native"),
                     camera_requests=len(frames)+len(trace["skipped_frames"]))
    if len(frames) > 1:
        stats["render_ms"] = percentiles_ms([f["rendered"]-f["captured"] for f in frames[1:]])
        stats["camera_ms"] = percentiles_ms([f["available"]-f["captured"] for f in frames[1:]])
    return stats
