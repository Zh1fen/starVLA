"""仿真时钟与按控制步编号的动作队列，无仿真器依赖。"""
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

    def finish(self, *, defer_boundary=False):
        """立即计物理步耗时。若任务还要更新场景，返回本次应在控制步末曝光的时刻。"""
        self.ticks += 1
        if self.realtime:
            late = perf_counter() - (self.start + self.ticks / self.hz)
            self.overruns += late > 0
            self.lateness_ms.append(max(0., late * 1000))
        if self.ticks * self.camera // self.hz != (self.ticks-1) * self.camera // self.hz:
            if defer_boundary and self.ticks % self.control_period == 0:
                return self.ticks
            self.capture(self.ticks)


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


class Actions:
    def __init__(self, policy, cfg, layout):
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
        self.events = []
        self.requests = 0
        self.layout = layout
        self.hold = np.asarray(self.layout["neutral"], dtype=np.float32).copy()
        self.dim = len(self.hold)
        self.keep = np.asarray(self.layout["keep"], dtype=bool)
        if self.hold.shape != (self.dim,) or not self.dim or self.keep.shape != self.hold.shape:
            raise ValueError("动作保持掩码与初始动作必须是同长度的非空向量")

        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="simulation-policy")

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
                action = self.guard.command(action, obs["current_state"], hold=self.hold)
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
