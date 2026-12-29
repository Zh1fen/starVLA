"""闭环只访问这些能力。场景、控制器、录制器和回放由后端持有。"""
from dataclasses import dataclass
from typing import ContextManager, Protocol

import numpy as np


@dataclass(frozen=True)
class StepResult:
    """success 是当前任务判定。终止和截断分别由任务和环境报告。"""
    success: bool | None = None
    terminated: bool = False
    truncated: bool = False

    @property
    def done(self):
        return self.terminated or self.truncated


class SimulationEnv(Protocol):
    """一个控制步内，后端对每个物理子步调用一次 clock.wait 和 clock.finish。"""

    def reset(self, seed: int, options: dict | None = None) -> None: ...
    def observe(self) -> np.ndarray: ...
    def action_layout(self) -> dict: ...
    def bind(self, clock, guard) -> ContextManager: ...
    def step(self, action: np.ndarray) -> StepResult: ...
    def success(self) -> bool | None: ...
    def capture_render_state(self, tick: int) -> object: ...
    def close(self) -> None: ...


class RenderReplica(Protocol):
    """只读副本。reset 携带本次重置参数，其余帧传 None，不推进物理。"""

    def render(self, snapshot, reset: dict | None, views: np.ndarray) -> str: ...
    def close(self) -> None: ...
