"""绝对时间下的动作采样与融合。所有目标均已用各自的请求锚点解码。"""
import numpy as np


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


class Overlap:
    """仅保留仍覆盖当前时间的旧块。末列夹爪始终沿用最新决策。"""

    def __init__(self, strategy, steps, eef):
        self.strategy = strategy
        self.steps = steps
        self.eef = eef
        self.history = []

    def remember(self, buffer, k):
        end = buffer.tick(buffer.spec.horizon)
        if buffer.slots and end > k:
            self.history.append((buffer, k, min(self.steps, end-k)))

    def combine(self, k, item):
        new, source, index = item
        weights = []
        targets = []
        used = []
        keep = []
        remaining = 1.
        # 依次给较新的块分配权重，允许刷新间隔短于过渡窗口。
        for buffer, start, length in reversed(self.history):
            old = buffer.take(k)
            if old is None:
                break  # 所有块长度相同，较老的也已过期
            if self.strategy == "blend":
                alpha = (k-start+1)/(length+1)
                if alpha >= 1:
                    break
                weights.append(remaining * alpha)
                remaining *= 1-alpha
            keep.append((buffer, start, length))
            targets.append(old[0])
            used.append(old[1:])
        self.history = keep[::-1]
        if not targets:
            return item, []
        if self.strategy == "ensemble":
            weights = [1./(len(targets)+1)]*(len(targets)+1)
        else:
            weights.append(remaining)
        values = np.stack([new, *targets]).astype(np.float64)
        if self.eef:
            # 将等价的 q 和 -q 放到同一半球，再做归一化线性插值。
            quat = values[:, 3:7]
            quat[quat @ quat[0] < 0] *= -1.
        out = np.asarray(weights) @ values
        if self.eef:
            norm = np.linalg.norm(out[3:7])
            out[3:7] = out[3:7]/norm if norm > 1e-10 else new[3:7]
        out[-1] = new[-1]
        parts = [[s, i, w] for (s, i), w in zip([(source, index), *used], weights, strict=True)]
        return (out.astype(new.dtype), source, index), parts
