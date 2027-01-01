"""推理时序。虚拟时钟只决定何时交付结果，策略仍在当次请求的观测上计算。"""
from math import ceil, isfinite
from random import Random


def clock_kind(cfg):
    if cfg["mode"] == "step":
        return "step"
    return "virtual" if "latency_ms" in cfg else "wall"


def check_latency(cfg):
    for key in ("delay_ms", "latency_ms", "jitter_ms"):
        value = cfg.get(key, 0)
        if type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise ValueError(f"{key} 必须为非负有限数")
    if "latency_ms" in cfg and (cfg.get("delay_ms") or cfg["mode"] == "step"):
        raise ValueError("latency_ms 仅供同步或异步虚拟时钟使用，不能叠加 delay_ms")
    if cfg.get("jitter_ms", 0) > cfg.get("latency_ms", cfg.get("delay_ms", 0)):
        raise ValueError("jitter_ms 不能大于延迟中心值")
    if cfg["mode"] == "step" and cfg.get("jitter_ms"):
        raise ValueError("step 不支持抖动，请选择同步或异步模式")


class Latency:
    """每回合独立随机流。相同种子和分布的第 i 次请求取得相同的延迟样本。"""

    def __init__(self, cfg, seed):
        check_latency(cfg)
        self.virtual = clock_kind(cfg) == "virtual"
        self.ms = cfg.get("latency_ms", cfg.get("delay_ms", 0))
        self.jitter = cfg.get("jitter_ms", 0)
        self.hz = cfg.get("control_hz", 1)
        self.random = Random(int(seed))

    def sample(self, step):
        ms = self.ms + self.random.uniform(-self.jitter, self.jitter) if self.jitter else self.ms
        record = dict(delay_sample_ms=ms)
        if self.virtual:
            # 提交所在步也可以交付 0 ms 结果。正数向上取整，永不提前使用。
            record["ready_step"] = step + ceil(ms * self.hz / 1000)
        return record
