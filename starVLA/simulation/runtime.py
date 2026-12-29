"""仿真时钟与按控制步编号的动作队列，无仿真器依赖。"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
from time import perf_counter, sleep
import numpy as np


class Clock:
    """物理步使用绝对期限。控制准备可利用上一步结束后的余量，物理不会提前。"""

    def __init__(self, cfg, capture, poll=None):
        self.hz = cfg["physics_hz"]
        self.camera = cfg["camera_hz"]
        self.control_period = self.hz // cfg["control_hz"]
        self.realtime = cfg["mode"] != "step"
        self.wait_mode = cfg.get("clock_wait", "sleep")
        if self.wait_mode not in ("sleep", "yield"):
            raise ValueError("clock_wait 仅支持 sleep 或 yield")
        if self.realtime and self.wait_mode == "yield" and not hasattr(os, "sched_yield"):
            raise ValueError("当前系统不支持 sched_yield，请用 clock_wait: sleep")
        self.capture = capture
        self.poll = poll
        self.ticks = 0
        self.overruns = 0
        self.lateness_ms = []
        self.applied = None
        self.start = perf_counter()

    def wait(self):
        # 仅从 _before_simulation_step 调用，在控制目标计算完之后等待。
        if self.realtime:
            due = self.start + self.ticks / self.hz
            gap = due - perf_counter()
            # 在物理步的空余时间收取已完成的双视角，避免等到下一个控制周期。
            if self.poll is not None and gap > .0004:
                self.poll()
                gap = due - perf_counter()
            if gap > 0:
                if self.wait_mode == "sleep":
                    sleep(gap)
                else:
                    # 高频实时实验可显式选择让出时间片并复查时钟。低频时只对最后 2 ms 轮询。
                    if gap > .002:
                        sleep(gap - .002)
                    while perf_counter() < due:
                        os.sched_yield()
        if self.ticks % self.control_period == 0:
            self.applied = perf_counter()

    def finish(self):
        self.ticks += 1
        if self.realtime:
            late = perf_counter() - (self.start + self.ticks / self.hz)
            self.overruns += late > 0
            self.lateness_ms.append(max(0., late * 1000))
        if self.ticks * self.camera // self.hz != (self.ticks-1) * self.camera // self.hz:
            self.capture(self.ticks)


class ObservationHistory:
    """只缓存实际拍摄时刻的本体状态。慢相机最多占用一个在途位置。"""

    def __init__(self, camera, read_state, initial, alignment):
        if alignment not in ("latest", "aligned"):
            raise ValueError(alignment)
        self.camera = camera
        self.read_state = read_state
        self.alignment = alignment
        self.samples = deque([(0, initial)], maxlen=32)

    def capture(self, tick):
        dropped = self.camera.dropped
        self.camera.capture(tick)
        if self.camera.dropped == dropped:
            # 此时 PhysX 尚未开始下一步，图像与状态对应同一物理时刻。
            self.samples.append((tick, self.read_state()))

    def observe(self, step, tick):
        frame = self.camera.receive()
        current = self.read_state()
        matched = next(state for t, state in reversed(self.samples) if t == frame["tick"])
        aligned = self.alignment == "aligned"
        return dict(frame, step=step, state=matched if aligned else current,
                    state_tick=frame["tick"] if aligned else tick, current_state=current,
                    camera_state=matched)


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


def _legacy_layout(cfg):
    """兼容早期仅传控制模式的 Panda 调用。仿真入口总是传入实际控制器布局。"""
    joint = cfg["control"] == "pd_joint_pos"
    neutral = np.zeros(8 if joint else 7, dtype=np.float32)
    neutral[-1] = 1.
    keep = np.full(len(neutral), joint, dtype=bool)
    keep[-1] = True
    limit = np.inf if joint else 1.
    return dict(neutral=neutral, keep=keep, low=-limit, high=limit,
                initial_qpos=len(neutral)-1 if joint else 0)


class Actions:
    def __init__(self, policy, cfg, layout=None):
        self.policy = policy
        self.to_control = getattr(policy, "to_control", None)
        self.codec = getattr(policy, "codec", None)
        self.guard = None
        if self.codec is not None:
            from .robot.action import CommandGuard
            self.guard = CommandGuard(self.codec)
        self.mode = cfg["mode"]
        self.delay = cfg["delay_ms"] / 1000
        self.refresh = cfg["refresh"]
        self.horizon = cfg["horizon"]
        self.queue = {}
        self.pending = None
        self.next_request = 0
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.events = []
        self.requests = 0
        self.layout = layout if layout is not None else _legacy_layout(cfg)
        self.hold = np.asarray(self.layout["neutral"], dtype=np.float32).copy()
        self.dim = len(self.hold)
        self.keep = np.asarray(self.layout["keep"], dtype=bool)
        if self.hold.shape != (self.dim,) or not self.dim or self.keep.shape != self.hold.shape:
            raise ValueError("动作保持掩码与初始动作必须是同长度的非空向量")

    def infer(self, obs):
        start = perf_counter()
        if self.delay:
            sleep(self.delay)
        policy_start = perf_counter() if self.delay else start
        chunk = np.asarray(self.policy(obs), dtype=np.float32)
        policy_end = perf_counter()
        dim = self.codec.dim if self.codec else self.dim
        if chunk.shape != (self.horizon, dim) or not np.isfinite(chunk).all():
            raise ValueError(f"动作必须为有限的 [{self.horizon}, {dim}] 数组，收到 {chunk.shape}")
        if self.codec:
            # 在线程内一次性解码。过期、接收、跨块替换均不重设锚点。
            chunk = self.codec.decode(chunk, obs["state"])
            return obs["step"], chunk, start, perf_counter(), policy_start, policy_end, int(obs["state_tick"])
        if self.to_control is None:
            chunk = np.clip(chunk, self.layout["low"], self.layout["high"])
        return obs["step"], chunk, start, perf_counter(), policy_start, policy_end

    def accept(self, result, k):
        source, chunk, start, end, *timing = result
        # 同步执行收到结果后从第一个动作开始。异步执行按观测时刻丢弃过期动作。
        first = source if self.mode == "realtime_async" else k
        self.queue = {first+i: (a, source) for i, a in enumerate(chunk) if first+i >= k}
        event = dict(step=source, accepted=k, start=start, end=end, expired=min(len(chunk), k-first))
        if timing:
            event["policy_start"], event["policy_end"] = timing[:2]
            if len(timing) > 2:
                event["anchor_tick"] = timing[2]
        self.events.append(event)
        self.next_request = (source if self.mode == "realtime_async" else k) + self.refresh

    def get(self, obs):
        k = obs["step"]
        n = self.layout.get("initial_qpos", 0)
        if k == 0 and n:
            self.hold[:n] = obs["state"][:n]
        if self.pending is not None and self.pending.done():
            self.accept(self.pending.result(), k)
            self.pending = None
        if self.pending is None and k >= self.next_request:
            self.requests += 1
            if self.mode == "step":
                self.accept(self.infer(obs), k)
            else:
                if self.mode == "realtime_sync":
                    self.queue.clear()
                self.pending = self.executor.submit(self.infer, obs)
        action, source = self.queue.pop(k, (self.hold.copy(), -1))
        if source >= 0 and (self.guard or self.to_control is not None):
            if self.guard:
                command = self.guard.command(action, obs["current_state"])
                if command is None:
                    # 关节目标越界时，只保持上次手臂驱动目标。解码后的夹爪命令仍来自当前块。
                    command = self.hold.copy()
                    command[-1] = action[-1]
                action = command
            else:
                action = np.asarray(self.to_control(action, obs), dtype=np.float32)
            if action.shape != (self.dim,) or not np.isfinite(action).all():
                raise ValueError("换算后的动作维度错误或含非有限值")
            action = np.clip(action, self.layout["low"], self.layout["high"])
        self.hold[self.keep] = action[self.keep]
        return action, source

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
        if self.pending and not self.pending.cancelled():
            self.pending.result()
