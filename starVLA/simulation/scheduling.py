"""以整数控制步表示仿真时间。请求调度与动作采样各有独立的时间原点。"""
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite

import numpy as np

from .settings import mark_sources


def positive_int(name, value):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} 必须是正整数")
    return value


def validate_rates(cfg, *, check_window=True):
    """尚未取得策略布局时只校验时钟。外接调度器自行校验执行窗口。"""
    control = positive_int("control_hz", cfg["control_hz"])
    physics = positive_int("physics_hz", cfg["physics_hz"])
    camera = positive_int("camera_hz", cfg["camera_hz"])
    if physics % control or camera > control:
        raise ValueError("physics_hz 必须是 control_hz 的整数倍，camera_hz 不能超过 control_hz")
    if "action_hz" in cfg and positive_int("action_hz", cfg["action_hz"]) > control:
        raise ValueError("action_hz 高于 control_hz 会丢失动作，请调整控制频率")
    if "horizon" in cfg:
        positive_int("horizon", cfg["horizon"])
    request_rate(cfg, control)
    if check_window and "horizon" in cfg and not cfg.get("scheduler"):
        Scheduler.validate_window(cfg, cfg["horizon"], cfg.get("action_hz", control))


def request_rate(cfg, control):
    """None 表示旧式按 refresh 步相对刷新。显式 Hz 模式使用有理数时间表。"""
    if "inference_hz" not in cfg:
        positive_int("refresh", cfg.get("refresh"))
        return None
    if "refresh" in cfg:
        raise ValueError("不能同时指定 refresh 和 inference_hz")
    rate = cfg["inference_hz"]
    if type(rate) not in (int, float) or not isfinite(rate) or not 0 < rate <= control:
        raise ValueError("inference_hz 必须为正数且不超过 control_hz")
    return Fraction(str(rate)) / control


@dataclass(frozen=True)
class ActionSpec:
    """策略输出为 [horizon, dim]。action_hz 来自训练示范，dim 是解码前的列数。"""

    horizon: int
    action_hz: int
    dim: int

    def __post_init__(self):
        for key in ("horizon", "action_hz", "dim"):
            positive_int(key, getattr(self, key))

    @classmethod
    def resolve(cls, policy, cfg, command_dim):
        codec = getattr(policy, "codec", None)
        dim = codec.dim if codec is not None else command_dim
        spec = getattr(policy, "action_spec", None)
        if spec is None:
            spec = cls(cfg["horizon"], cfg.get("action_hz", cfg["control_hz"]), dim)
        if not isinstance(spec, cls):
            raise ValueError("策略 action_spec 必须为 ActionSpec")
        spec.check(cfg, dim)
        return spec

    def bind(self, cfg, source):
        """在打开数据集前写入有效布局。实际采集行频率始终为控制频率。"""
        cfg.update(horizon=self.horizon, action_hz=self.action_hz, action_spec=self.metadata(cfg["control_hz"]))
        sources = dict(cfg.get("timing_sources", {}))
        if source:
            sources.update(horizon=source, action_hz=source)
        else:
            sources.setdefault("action_hz", "control_hz")
        cfg["timing_sources"] = sources
        mark_sources(cfg, source or "policy", "action_spec")

    def check(self, cfg, dim):
        if self.dim != dim:
            raise ValueError("策略输出维度与动作解码器或原生布局不匹配")
        if self.action_hz > cfg["control_hz"]:
            raise ValueError("action_hz 高于 control_hz，不能无损下发全部动作")
        for key in ("action_hz", "horizon"):
            origin = cfg.get("timing_sources", {}).get(key)
            if (key == "action_hz" or origin in ("yaml", "cli", "checkpoint", "policy")) and key in cfg:
                if positive_int(key, cfg[key]) != getattr(self, key):
                    raise ValueError(f"{key} 与策略声明冲突")

    def metadata(self, control):
        return dict(horizon=self.horizon, action_hz=self.action_hz, dim=self.dim,
                    interval_s=1/self.action_hz, duration_s=self.horizon/self.action_hz,
                    resampling="identity" if self.action_hz == control else "hold_target")


class ActionBuffer:
    """只保留当前块。按样本起效的第一个控制步建索引，空间上限为 H。"""

    def __init__(self, spec, control_hz):
        self.spec = spec
        self.control = control_hz
        self.slots = {}
        self.origin = 0

    def index(self, k):
        # 用绝对步差计算，部分过期的一个采样周期仍可使用。
        return (k-self.origin)*self.spec.action_hz // self.control

    def tick(self, i):
        return self.origin + (i*self.control + self.spec.action_hz-1)//self.spec.action_hz

    def replace(self, chunk, source, origin, k):
        if not 0 <= source <= origin <= k or len(chunk) != self.spec.horizon:
            raise ValueError("动作块长度或起始步无效")
        self.origin = origin
        expired = min(self.index(k), len(chunk))
        self.slots.clear()
        for i in range(expired, len(chunk)):
            self.slots[self.tick(i)] = chunk[i], source
        return expired

    def take(self, k):
        i = self.index(k)
        tick = self.tick(i)
        # 外接执行器可能跳过若干步。键按起效顺序插入，当前仍有效的目标要保留。
        while self.slots:
            first = next(iter(self.slots))
            if first >= tick:
                break
            del self.slots[first]
        item = self.slots.get(tick)
        if item is None:
            return None
        if self.tick(i+1) <= k+1:
            del self.slots[tick]
        # 同一绝对目标可能使用多次，防止自定义下发转换原地改写缓冲。
        target, source = item
        return target.copy(), source, i


class Scheduler:
    """默认单请求调度器。子类可重写发起、接收与取样规则，不接触渲染或模型线程。"""

    @staticmethod
    def validate_window(cfg, horizon, action_hz):
        """默认异步从请求步计时，结果最早下一控制步可见。"""
        if cfg.get("mode") == "realtime_async" and horizon == 1 and action_hz == cfg["control_hz"]:
            raise ValueError(
                f"realtime_async 下 horizon=1 且 action_hz=control_hz={action_hz}，"
                "下一控制步收到结果时唯一动作已过期。请使用 --mode realtime_sync 或 --mode step，"
                "或选择能预测多步的策略。调整推理频率无法延长动作有效期。"
            )

    def __init__(self, cfg, spec):
        self.mode = cfg["mode"]
        self.control = positive_int("control_hz", cfg["control_hz"])
        self.validate_window(cfg, spec.horizon, spec.action_hz)
        self.buffer = ActionBuffer(spec, self.control)
        self.rate = request_rate(cfg, self.control)
        self.refresh = cfg.get("refresh")
        self.next_request = 0
        self.missed = []
        self._slot = 0
        self._accepted = None

    def request(self, k, busy):
        if k < self.next_request:
            return False
        if self.rate is not None:
            # 第 n 个请求在 ceil(n * control_hz / inference_hz) 发出。
            p, q = self.rate.numerator, self.rate.denominator
            slot = k*p//q
            # 不能补发过去的请求。区别恰好到期与上一次期限已过的情况。
            due = (slot*q+p-1)//p == k
            for skipped in range(self._slot, slot if due else slot+1):
                self.missed.append(dict(step=(skipped*q+p-1)//p, slot=skipped, reason="skipped_control"))
            self._slot = slot+1
            self.next_request = (self._slot*q+p-1)//p
            if not due:
                return False
            # 同步模式收到新块的当步必须先执行 A0，不能再次清空它。
            conflict = self.mode == "realtime_sync" and self._accepted == k
            if busy or conflict:
                self.missed.append(dict(step=k, slot=slot, reason="busy" if busy else "first_action"))
                return False
        if busy:
            return False
        if self.mode == "realtime_sync":
            self.buffer.slots.clear()
        return True

    def accept(self, source, chunk, k):
        origin = source if self.mode == "realtime_async" else k
        expired = self.buffer.replace(chunk, source, origin, k)
        self._accepted = k
        if self.rate is None:
            self.next_request = origin+self.refresh
        return dict(origin=origin, expired=expired)

    def take(self, k):
        return self.buffer.take(k)


class Hold:
    """无动作时只维持布局明确指定的绝对量，其余通道使用初始中性值。"""

    def __init__(self, layout):
        self.value = np.array(layout["neutral"], dtype=np.float32, copy=True)
        self.keep = np.asarray(layout["keep"], dtype=bool)
        if self.value.ndim != 1 or not self.value.size or self.keep.shape != self.value.shape:
            raise ValueError("动作保持掩码与初始动作必须是同长度的非空向量")
        if not np.isfinite(self.value).all():
            raise ValueError("初始动作必须有限")

    def remember(self, action):
        self.value[self.keep] = action[self.keep]
