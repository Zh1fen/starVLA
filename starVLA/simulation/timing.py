"""从回合原始时间戳计算统计量。所有时刻共用主进程单调时钟，秒为单位。"""
import numpy as np


def percentiles_ms(seconds):
    return dict(zip(("p50", "p95", "p99", "max"),
                    np.percentile(np.asarray(seconds)*1000, [50, 95, 99, 100]).tolist()))


def arm_applied(row):
    """旧日志没有拒绝标记，沿用原有的来源判定。"""
    return row["source"] >= 0 and not row.get("arm_rejected", False)


def inference_stats(events, controls):
    """分别统计从队列下发和手臂接受。延迟以每个块首次被手臂接受为准。"""
    dispatched = [row for row in controls if row["source"] >= 0]
    first = {}
    for row in dispatched:
        if arm_applied(row):
            first.setdefault(row["source"], row)
    applied = [(event, first[event["step"]]["applied"]) for event in events if event["step"] in first]
    stats = dict(accepted=len(events), expired=sum(e["expired"] for e in events),
                 dispatched_steps=len(dispatched), dispatched_chunks=len({r["source"] for r in dispatched}),
                 applied_chunks=len(applied), unused_chunks=len(events)-len(applied))
    if events:
        stats["inference_ms"] = percentiles_ms([e["end"]-e["start"] for e in events])
        if all("policy_start" in e and "policy_end" in e for e in events):
            stats["delay_elapsed_ms"] = percentiles_ms([e["policy_start"]-e["start"] for e in events])
            stats["policy_ms"] = percentiles_ms([e["policy_end"]-e["policy_start"] for e in events])
    if applied:
        stats["ready_to_apply_ms"] = percentiles_ms([t-e["end"] for e, t in applied])
        stats["infer_to_apply_ms"] = percentiles_ms([t-e["start"] for e, t in applied])
    return stats


def request_status(q, steps, end):
    if "accepted" in q:
        return "accepted"
    if "ready_step" in q:
        return "late" if q["ready_step"] > steps else "unused"
    if "end" not in q:
        return "cancelled"
    return "late" if q["end"] > end else "unused"


def request_stats(requests, missed, controls, seconds, end):
    """结束边界上刚完成、尚未被控制环取走的结果单列。"""
    completed = [q for q in requests if request_status(q, len(controls), end) in ("accepted", "unused")]
    applied = {r["source"] for r in controls if arm_applied(r)}
    stats = dict(request_slots=len(requests)+len(missed), requests=len(requests), missed_requests=len(missed),
                 completed_requests=len(completed), inflight_at_end=len(requests)-len(completed),
                 completed_unused=len(completed)-sum("accepted" in r for r in requests),
                 requested_hz=len(requests)/seconds, completed_hz=len(completed)/seconds,
                 applied_hz=len(applied)/seconds)
    if completed:
        stats["queue_ms"] = percentiles_ms([q["start"]-q["submitted"] for q in completed])
    if len(requests) > 1:
        stats["request_interval_ms"] = percentiles_ms(np.diff([q["submitted"] for q in requests]))
    return stats


def realtime_stats(trace):
    episode, controls, events = trace["episode"], trace["control"], trace["camera"]
    hz, physics = episode["control_hz"], episode["physics_hz"]
    start = trace["start"]
    starts, ends = trace["physics"]["started"], trace["physics"]["ended"]
    physical = np.array(ends)-(start+np.arange(1, len(ends)+1)/physics)
    due = start+np.arange(len(controls))/hz
    applied = np.array([r["applied"] for r in controls])
    deadline = start+np.arange(1, len(controls)+1)/hz
    late = np.array([r["end"] for r in controls])-deadline
    stats = dict(clock_wait=episode["clock_wait"], physics_overruns=int(np.count_nonzero(physical > 0)),
                 physics_overrun_fraction=float(np.mean(physical > 0)),
                 control_overrun_fraction=float(np.mean(late > 0)),
                 control_overruns=int(np.count_nonzero(late > 0)),
                 control_late_ms=percentiles_ms(late.clip(0.)),
                 action_late_ms=percentiles_ms((applied-due).clip(0.)),
                 physics_late_ms=percentiles_ms(physical.clip(0.)))
    if len(starts) > 1:
        stats["physics_interval_ms"] = percentiles_ms(np.diff(starts))
        stats["physics_compute_ms"] = percentiles_ms(np.subtract(ends, starts))
    if len(applied) > 1:
        stats["control_interval_ms"] = percentiles_ms(np.diff(applied))
    if len(events) > 1:
        stats["camera_interval_ms"] = percentiles_ms(np.diff([r["captured"] for r in events]))
    return stats
