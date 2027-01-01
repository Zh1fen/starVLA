"""离线复算。只信协议、任务原始判定量和有因果顺序的逐步事件。"""
from math import isfinite
import re

import numpy as np

from .metrics import summarize
from .protocol import VERSION, digest, read
from ..execution.latency import Latency, clock_kind
from ..scheduling import ActionSpec, Scheduler
from ..timing import request_status


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _ordered(values):
    return all(isfinite(x) for x in values) and all(a <= b for a, b in zip(values, values[1:]))


def _success(out):
    """桌面和托盘读取任务末帧的物体位置、抓持及静止标记，重算空间条件。"""
    p, g = (np.asarray(out[k], dtype=np.float32) for k in ("position", "goal"))
    require(p.shape == g.shape == (3,) and np.isfinite([p, g]).all(), "末帧位置无效")
    d = abs(p-g)
    if out["rule"] == "tray":
        inside = (d[:2] < .047).all() and d[2] < .006
    else:
        require(out["rule"] == "tabletop" and out["objective"] in ("push", "place", "lift"), "任务判定方式未知")
        if out["objective"] == "lift":
            return bool(out["grasped"] and p[2] >= g[2])
        inside = np.linalg.norm(d[:2]) <= np.float32(out["tolerance"]) and d[2] < .012
        if out["objective"] == "push" and out["lifted"]:
            return False
    return bool(inside and out["still"] and not out["grasped"])


def _task(trace, cfg):
    out = trace.get("outcome")
    if cfg["env_id"] == "StarVLA-Tabletop-v1":
        task = cfg.get("env_kwargs", {})
        require(out and out["rule"] == "tabletop" and out["objective"] == task.get("objective", "place")
                and out["tolerance"] == task.get("tolerance", .055), "桌面任务缺少末帧证据或判定设置有误")
        if "goal" in task:
            require(np.array_equal(np.float32(task["goal"]), np.float32(out["goal"])), "桌面目标与配置不符")
    elif cfg["env_id"] == "StarVLA-PickPlace-v1":
        require(out and out["rule"] == "tray" and np.array_equal(np.float32(out["goal"]),
                                                                 np.float32([0., .145, .025])), "托盘目标不符")
    if out is not None:
        require(type(out["grasped"]) is bool and type(out["still"]) is bool, "任务判定量无效")
        require(_success(out) is trace["control"][-1]["success"], "任务末帧判定不符")


def _requests(trace, cfg):
    rows, requests = trace["control"], trace["requests"]
    latency = Latency(cfg, trace["episode"]["seed"])
    accepted, sent = {}, {}
    for q in requests:
        k = q["step"]
        require(0 <= k < len(rows) and k not in sent, "请求步重复或越界")
        require(rows[k]["observed"] <= q["submitted"] <= rows[k]["issued"], "提交时刻超出控制步")
        require(q["status"] == request_status(q, len(rows), rows[-1]["end"]), "请求结束状态不符")
        sample = latency.sample(k)
        require(all(q.get(key)==sample.get(key) for key in ("ready_step", "delay_sample_ms")), "延迟样本不符")
        if "end" in q:
            require(_ordered([q[key] for key in ("submitted", "start", "policy_start", "policy_end", "end")]),
                    "推理时间戳错序")
        if latency.virtual:
            expected = q["ready_step"] if q["ready_step"] < len(rows) else None
            require(q.get("accepted") == expected, "虚拟时钟提前或延后交付")
        if cfg["mode"] == "step":
            require(q.get("accepted") == k, "步进模式应当步交付")
        if "accepted" in q:
            a = q["accepted"]
            require("end" in q and k <= a < len(rows) and q["end"] <= rows[a]["issued"], "接收步无效")
            if clock_kind(cfg) == "wall":
                require(a > k, "墙钟推理不能在发起步交付")
            if "anchor_tick" in q:
                require(q["anchor_tick"] == rows[k]["state_tick"], "请求锚点不一致")
            accepted[k] = q
        sent[k] = q
    require([*sent] == sorted(sent), "请求时间错序")
    require([r["step"] for r in trace["inference"]] == [*accepted], "接收日志缺失或多余")
    for event in trace["inference"]:
        require(all(accepted[event["step"]][k] == v for k, v in event.items()), "推理与接收日志不一致")
    return sent, accepted


def _replay(trace, cfg, sent):
    """复走内置队列。成组评测另用已解码动作块核对实际融合目标和无动作时的保持。"""
    ep = trace["episode"]
    spec = ActionSpec(cfg["horizon"], cfg["action_hz"], cfg["action_spec"]["dim"])
    scheduler = Scheduler(dict(cfg, target_space=ep.get("target_space")), spec)
    chunks = trace.get("decoded_chunks")
    if cfg.get("benchmark"):
        require(chunks is not None and set(chunks) == {str(s) for s, q in sent.items() if "accepted" in q},
                "已接收动作块缺失或多余")
        keep = np.array(ep["hold_keep"], bool)
        held = np.array(ep["neutral"], np.float32)
        require(held.shape == keep.shape == (len(cfg["action_names"]),) and np.isfinite(held).all(), "保持布局不符")
    dummy = np.zeros((spec.horizon, spec.dim), np.float32)
    pending = None

    def accept(req, k):
        chunk = dummy if chunks is None else np.asarray(chunks[str(req["step"])])
        require(chunk.ndim == 2 and chunk.shape[0] == spec.horizon and np.isfinite(chunk).all(), "动作块无效")
        event = scheduler.accept(req["step"], chunk, k)
        require(all(req[key] == value for key, value in event.items()), f"第 {k} 步动作时间原点或过期数不符")

    for k, row in enumerate(trace["control"]):
        if pending is not None and pending.get("accepted") == k:
            accept(pending, k)
            pending = None
        require(scheduler.request(k, pending is not None) == (k in sent), f"第 {k} 步请求时刻不符")
        if k in sent:
            pending = sent[k]
            require(pending.get("deferred_steps") == scheduler.deferred, "自适应推迟步数不符")
            if pending.get("accepted") == k:
                accept(pending, k)
                pending = None
        taken = scheduler.take(k)
        expected = taken[1:] if taken else (-1, None)
        require((row["source"], row["action_index"]) == expected, f"第 {k} 步动作索引不符")
        require(row.get("mix", []) == scheduler.parts, f"第 {k} 步融合来源不符")
        if cfg.get("benchmark"):
            if taken is None:
                require(np.array_equal(held, row["command"]), f"第 {k} 步保持值不符")
            else:
                require(np.shape(row["target"]) == taken[0].shape and
                        np.allclose(row["target"], taken[0], rtol=1e-6, atol=1e-7), f"第 {k} 步动作目标不符")
                held[keep] = np.asarray(row["command"])[keep]
    require(trace["missed"] == scheduler.missed, "漏过的请求记录不符")


def audit_episode(trace, cfg, seed):
    """不读取在线 stats。外部调度器只核对因果顺序，不执行归档中声明的第三方代码。"""
    rows, ep = trace["control"], trace["episode"]
    hz, control = cfg["physics_hz"], cfg["control_hz"]
    period = hz//control
    require(ep["version"] == VERSION and ep["seed"] == seed, "协议版本或回合种子不符")
    require(ep["clock"] == clock_kind(cfg) and ep["physics_hz"] == hz and ep["control_hz"] == control
            and ep["ticks"] == len(rows)*period and ep["action_spec"] == cfg["action_spec"], "动作或控制时钟不符")
    budget = cfg["steps"]
    if "plan_steps" in ep:
        require(not cfg.get("fixed_steps"), "固定步数不能按脚本扩展")
        budget = max(budget, ep["plan_steps"]+10)
    require(0 < len(rows) <= budget == ep["step_budget"], "回合长度不符")
    done = [r["terminated"] or r["truncated"] for r in rows]
    if cfg.get("stop_on_done", True):
        require(not any(done[:-1]) and (done[-1] or len(rows) == budget), "提前终止条件不符")
    else:
        require(len(rows) == budget, "固定预算未完成")
    _task(trace, cfg)
    require(np.shape(trace["final_state"]) == (len(cfg["state_names"]),) and
            np.isfinite(trace["final_state"]).all(), "末帧实测状态无效")
    require(rows[-1]["success"] is None or type(rows[-1]["success"]) is bool, "成功字段类型无效")
    starts, ends = (trace["physics"][k] for k in ("started", "ended"))
    steps = ep["ticks"] if ep["clock"] == "wall" else 0
    require(len(starts) == len(ends) == steps and _ordered([v for p in zip(starts, ends) for v in p]),
            "物理步时间戳缺失或错序")
    frames = {f["frame_id"]: f for f in trace["camera"]}
    captures = sorted([*frames.values(), *trace["skipped_frames"]], key=lambda f: f["frame_id"])
    require(len(frames) == len(trace["camera"]) and len(captures) == ep["ticks"]*cfg["camera_hz"]//hz+1,
            "相机请求数量不符")
    for i, f in enumerate(captures):
        require(f["episode_id"] == rows[0]["episode_id"] and f["frame_id"] == captures[0]["frame_id"]+i
                and f["tick"] == (i*hz+cfg["camera_hz"]-1)//cfg["camera_hz"], "曝光时刻、回合或帧号不符")
        if "captured" in f:
            require(_ordered([f["captured"], f["rendered"], f["available"]]), "图像时间戳错序")
    sent, accepted = _requests(trace, cfg)
    prev = trace["start"]
    for k, r in enumerate(rows):
        require(k == r["step"] and _ordered([prev, r["observed"], r["issued"], r["applied"], r["end"]]),
                "控制步时间戳无效")
        prev = r["end"]
        if steps:
            require(r["applied"] == starts[k*period] and ends[(k+1)*period-1] <= prev, "物理与控制时间戳不一致")
        frame = frames[r["frame_id"]]
        require(frame["episode_id"] == r["episode_id"] and frame["tick"] == r["frame_tick"] <= k*period
                and frame["available"] <= r["observed"], "读到未来或其他回合的图像")
        anchor = frame["tick"] if cfg["alignment"] == "aligned" else k*period
        require(r["state_tick"] == anchor, "观测对齐不符")
        require(r["source"] == -1 or (r["source"] in accepted and accepted[r["source"]]["accepted"] <= k),
                "使用未接收动作")
        require(np.shape(r["command"]) == (len(cfg["action_names"]),)
                and np.shape(r["state"]) == (len(cfg["state_names"]),)
                and np.isfinite(r["command"]).all() and np.isfinite(r["state"]).all(), "指令或实测状态无效")
        require(("target" in r) == (r["source"] >= 0), "动作目标缺失或多余")
        if "target" in r:
            require(np.ndim(r["target"]) == 1 and len(r["target"]) and np.isfinite(r["target"]).all(),
                    "动作目标无效")
    if not cfg.get("scheduler"):
        _replay(trace, cfg, sent)
    return summarize(trace)


def audit_series(root, protocol=None):
    cfg = read(root/"config.json")
    p = read(root/"protocol.json")
    require(p["version"] == VERSION and digest(cfg) == p["config_sha256"], "评测配置与协议不符")
    if protocol:
        require(all(protocol[key] == p[key] for key in protocol), "评测组身份不一致")
    require(p["seeds"] == list(range(cfg["seed"], cfg["seed"]+cfg["episodes"])), "测试种子不符")
    expected = {f"episode_{i:04d}.json" for i in range(cfg["episodes"])}
    require({path.name for path in root.glob("episode_*.json")} == expected, "回合文件缺失或多余")
    trials, initial = [], []
    for i, seed in enumerate(p["seeds"]):
        trace = read(root/f"episode_{i:04d}.json")
        require(trace["protocol_id"] == digest(p), "逐步日志与协议不符")
        require(re.fullmatch("[a-f0-9]{64}", trace["initial_state_sha256"]), "场景初态摘要缺失")
        require(trace["episode"]["warmup"] == p["warmup"]
                and ("plan_steps" in trace["episode"]) == (p["budget_rule"] == "extend_plan"), "预热或步数规则不符")
        initial.append(trace["initial_state_sha256"])
        trials.append(audit_episode(trace, cfg, seed))
    return initial, trials
