"""仿真时钟与按控制步编号的动作队列，无仿真器依赖。"""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter, sleep
import numpy as np


class Clock:
    def __init__(self, cfg, capture):
        self.hz = cfg["physics_hz"]
        self.camera = cfg["camera_hz"]
        self.realtime = cfg["mode"] != "step"
        self.capture = capture
        self.ticks = 0
        self.overruns = 0
        self.start = perf_counter()

    def wait(self):
        if self.realtime:
            gap = self.start + self.ticks / self.hz - perf_counter()
            if gap > 0:
                sleep(gap)

    def finish(self):
        self.ticks += 1
        if self.realtime:
            self.overruns += perf_counter() > self.start + self.ticks / self.hz
        if self.ticks * self.camera // self.hz != (self.ticks-1) * self.camera // self.hz:
            self.capture(self.ticks)


class Actions:
    def __init__(self, policy, cfg):
        self.policy = policy
        self.mode = cfg["mode"]
        self.delay = cfg["delay_ms"] / 1000
        self.refresh = cfg["refresh"]
        self.horizon = cfg["horizon"]
        self.queue = {}
        self.pending = None
        self.next_request = 0
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.events = []
        self.joint = cfg["control"] == "pd_joint_pos"
        self.dim = 8 if self.joint else 7
        self.hold = np.zeros(self.dim, dtype=np.float32)
        self.hold[-1] = 1.

    def infer(self, obs):
        start = perf_counter()
        if self.delay:
            sleep(self.delay)
        chunk = np.asarray(self.policy(obs), dtype=np.float32)
        if chunk.shape != (self.horizon, self.dim) or not np.isfinite(chunk).all():
            raise ValueError(f"动作必须为有限的 [{self.horizon}, {self.dim}] 数组，收到 {chunk.shape}")
        if not self.joint:
            chunk = np.clip(chunk, -1, 1)
        return obs["step"], chunk, start, perf_counter()

    def accept(self, result, k):
        source, chunk, start, end = result
        # 同步执行收到结果后从第一个动作开始。异步执行按观测时刻丢弃过期动作。
        first = source if self.mode == "realtime_async" else k
        self.queue = {first+i: (a, source) for i, a in enumerate(chunk) if first+i >= k}
        self.events.append(dict(step=source, accepted=k, start=start, end=end,
                                expired=min(len(chunk), k-first)))
        self.next_request = (source if self.mode == "realtime_async" else k) + self.refresh

    def get(self, obs):
        k = obs["step"]
        if self.joint and k == 0:
            self.hold[:7] = obs["state"][:7]
        if self.pending is not None and self.pending.done():
            self.accept(self.pending.result(), k)
            self.pending = None
        if self.pending is None and k >= self.next_request:
            if self.mode == "step":
                self.accept(self.infer(obs), k)
            else:
                if self.mode == "realtime_sync":
                    self.queue.clear()
                self.pending = self.executor.submit(self.infer, obs)
        action, source = self.queue.pop(k, (self.hold.copy(), -1))
        if self.joint:
            self.hold[:] = action
        else:
            self.hold[-1] = action[-1]
        return action, source

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
        if self.pending and not self.pending.cancelled():
            self.pending.result()
