"""仿真时钟与按控制步编号的动作队列，无仿真器依赖。"""
from concurrent.futures import ThreadPoolExecutor
import os
from threading import Event
from time import perf_counter, sleep
import numpy as np

from .scheduling import ActionSpec, Hold, Scheduler
from .timing import arm_applied, inference_stats, percentiles_ms  # noqa: F401 旧统计入口


class Clock:
    """物理步使用绝对期限。控制准备可利用上一步结束后的余量，物理不会提前。"""

    def __init__(self, cfg, capture, poll=None):
        self.hz = cfg["physics_hz"]
        self.camera = cfg["camera_hz"]
        self.control_period = self.hz // cfg["control_hz"]
        self.realtime = cfg["mode"] != "step"
        self.wait_mode = cfg.get("clock_wait", "sleep")
        if self.wait_mode not in ("sleep", "yield", "hybrid"):
            raise ValueError("clock_wait 仅支持 sleep、yield 或 hybrid")
        if self.realtime and self.wait_mode != "sleep" and not hasattr(os, "sched_yield"):
            raise ValueError("当前系统不支持 sched_yield，请用 clock_wait: sleep")
        self.capture = capture
        self.poll = poll
        self.ticks = 0
        self.overruns = 0
        self.lateness_ms = []
        self.started, self.ended = [], []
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
                    # hybrid 只在最后 0.25 ms 让出时间片，减少持续轮询的 CPU 开销。
                    margin = .002 if self.wait_mode == "yield" else .00025
                    if gap > margin:
                        sleep(gap - margin)
                    while perf_counter() < due:
                        os.sched_yield()
            self.started.append(perf_counter())
        if self.ticks % self.control_period == 0:
            self.applied = self.started[-1] if self.realtime else perf_counter()

    def finish(self, *, defer_boundary=False):
        """立即计物理步耗时。若任务还要更新场景，返回本次应在控制步末曝光的时刻。"""
        self.ticks += 1
        if self.realtime:
            self.ended.append(perf_counter())
            late = self.ended[-1] - (self.start + self.ticks / self.hz)
            self.overruns += late > 0
            self.lateness_ms.append(max(0., late * 1000))
        if self.ticks * self.camera // self.hz != (self.ticks-1) * self.camera // self.hz:
            if defer_boundary and self.ticks % self.control_period == 0:
                return self.ticks
            self.capture(self.ticks)


class InferenceWorker:
    """一个请求对应一次计算。只在回合所属线程交付结果，退出时不再接收。"""

    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="simulation-policy")
        self.pending = None
        self.stop = Event()

    def begin(self, fn, obs):
        if self.pending is not None:
            raise RuntimeError("推理请求已在执行中")
        self.pending = self.pool.submit(fn, obs)

    def poll(self):
        if self.pending is None or not self.pending.done():
            return None
        future, self.pending = self.pending, None
        return future.result()

    def close(self):
        self.stop.set()
        self.pool.shutdown(wait=True, cancel_futures=True)
        if self.pending is not None and not self.pending.cancelled():
            return self.poll()  # 传播尾部推理异常，禁止把尾部结果交给调度器。
        self.pending = None


class Actions:
    """把策略和执行器接到同一时序接口。调度器只读已经解码的目标。"""

    def __init__(self, policy, cfg, layout, *, scheduler_factory=Scheduler):
        self.policy = policy
        self.to_control = getattr(policy, "to_control", None)
        self.codec = getattr(policy, "codec", None)
        self.guard = None
        if self.codec is not None:
            from .robot.action import CommandGuard
            self.guard = CommandGuard(self.codec)
        self.mode = cfg["mode"]
        self.delay = cfg["delay_ms"]/1000
        self.layout = layout
        self.hold = Hold(layout)
        self.dim = len(self.hold.value)
        output_dim = self.codec.dim if self.codec else self.dim
        # 老的单元调用只给出控制步数，此时一个动作就是一步。
        control = cfg.get("control_hz", 1)
        self.spec = getattr(policy, "action_spec", None)
        if self.spec is None:
            self.spec = ActionSpec(cfg["horizon"], cfg.get("action_hz", control), output_dim)
        if not isinstance(self.spec, ActionSpec):
            raise ValueError("策略 action_spec 必须为 ActionSpec")
        self.spec.check(dict(cfg, control_hz=control), output_dim)
        if self.spec.action_hz != control and not self.codec and (
                self.to_control is not None or not self.hold.keep.all()):
            raise ValueError("增量或混合指令不能跨频率重复下发，请先解码为绝对目标")
        self.scheduler = scheduler_factory(dict(cfg, control_hz=control), self.spec)
        self.events = []
        self.submissions = []
        self.action_index = None
        self.worker = InferenceWorker()
        self.closed = False

    @property
    def requests(self):
        return len(self.submissions)

    @property
    def missed(self):
        return self.scheduler.missed

    @property
    def pending(self):
        return self.worker.pending

    @property
    def queue(self):
        return self.scheduler.buffer.slots

    @property
    def next_request(self):
        return self.scheduler.next_request

    @next_request.setter
    def next_request(self, value):
        self.scheduler.next_request = value

    def warmup(self, obs=None):
        if self.mode == "step":
            if obs is not None:
                self.policy(obs)
        elif obs is not None:
            self.worker.pool.submit(self.policy, obs).result()
        else:
            self.worker.pool.submit(perf_counter).result()

    def infer(self, obs):
        start = perf_counter()
        if self.delay:
            if self.mode == "step":
                sleep(self.delay)
            elif self.worker.stop.wait(self.delay):
                return None
        policy_start = perf_counter() if self.delay else start
        chunk = np.asarray(self.policy(obs), dtype=np.float32)
        policy_end = perf_counter()
        shape = (self.spec.horizon, self.spec.dim)
        if chunk.shape != shape or not np.isfinite(chunk).all():
            raise ValueError(f"动作必须为有限的 {shape} 数组，收到 {chunk.shape}")
        if self.codec:
            # 只在请求状态上解码一次。增量控制由实际下发时的实测状态重新求出。
            chunk = self.codec.decode(chunk, obs["state"])
            return obs["step"], chunk, start, perf_counter(), policy_start, policy_end, int(obs["state_tick"])
        if self.to_control is None:
            chunk = np.clip(chunk, self.layout["low"], self.layout["high"])
        else:
            chunk = chunk.copy()
        return obs["step"], chunk, start, perf_counter(), policy_start, policy_end

    @staticmethod
    def _event(result):
        source, _, start, end, *timing = result
        event = dict(step=source, start=start, end=end)
        if timing:
            event.update(policy_start=timing[0], policy_end=timing[1])
            if len(timing) > 2:
                event["anchor_tick"] = timing[2]
        return event

    def accept(self, result, k):
        event = self._event(result)
        event.update(accepted=k, **self.scheduler.accept(event["step"], result[1], k))
        if self.submissions and self.submissions[-1]["step"] == event["step"]:
            request = self.submissions[-1]
            request.update(event)
            event["submitted"] = request["submitted"]
        self.events.append(event)

    def get(self, obs):
        if self.closed:
            raise RuntimeError("当前回合的执行器已经关闭")
        k = obs["step"]
        result = self.worker.poll()
        if result is not None:
            self.accept(result, k)
        if self.scheduler.request(k, self.pending is not None):
            self.submissions.append(dict(step=k, submitted=perf_counter()))
            if self.mode == "step":
                self.accept(self.infer(obs), k)
            else:
                self.worker.begin(self.infer, obs)
        item = self.scheduler.take(k)
        if item is None:
            self.action_index = None
            return self.hold.value.copy(), -1
        action, source, self.action_index = item
        if self.guard or self.to_control is not None:
            if self.guard:
                action = self.guard.command(action, obs["current_state"], hold=self.hold.value)
            else:
                action = np.asarray(self.to_control(action, obs), dtype=np.float32)
            if action.shape != (self.dim,) or not np.isfinite(action).all():
                raise ValueError(f"换算后的动作维度错误或含非有限值 {action.shape}")
            action = np.clip(action, self.layout["low"], self.layout["high"])
        self.hold.remember(action)
        return action, source

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.queue.clear()
        tail = self.worker.close()
        if tail is not None:
            self.submissions[-1].update(self._event(tail))
