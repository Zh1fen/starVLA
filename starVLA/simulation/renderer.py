"""一个在途请求、一块共享 RGB 缓冲。曝光状态保留在主进程，按回合和帧编号匹配。"""
import multiprocessing as mp
import traceback
from concurrent.futures import ThreadPoolExecutor, wait as wait_for
from contextlib import closing, suppress
from multiprocessing.reduction import ForkingPickler
from time import perf_counter

import numpy as np

from .environment import RenderReplica, SimulationEnv


def _views(buffer, size):
    return np.frombuffer(buffer, dtype=np.uint8).reshape(-1, size, size, 3)


def _render(pipe, factory, cfg, buffer):
    try:
        views = _views(buffer, cfg["size"])
        replica: RenderReplica = factory(cfg)
        with closing(replica):
            pipe.send(None)  # 初始化完成，允许发送第一帧大快照。
            while (packet := pipe.recv()) is not None:
                token, snapshot, reset = packet
                readback = replica.render(snapshot, reset, views)
                pipe.send((token, perf_counter(), readback))
    except (EOFError, BrokenPipeError, ConnectionResetError):
        return
    except Exception:
        with suppress(OSError):
            pipe.send(traceback.format_exc())
    finally:
        pipe.close()


def _exchange(pipe, payload, first):
    """唯一的管道读写线程。阻塞的初始化、发送和回包共用一次请求的期限。"""
    if first:
        error = pipe.recv()
        if error is not None:
            return error, perf_counter()
    pipe.send_bytes(payload)
    return pipe.recv(), perf_counter()


class Camera:
    def __init__(self, factory, cfg):
        if cfg.get("rgb_readback", "auto") not in ("auto", "native", "host"):
            raise ValueError("rgb_readback 仅支持 auto、native 或 host")
        size = cfg["size"]
        if not cfg.get("cameras") or size < 1:
            raise ValueError("需提供相机布局和正的图像尺寸")
        from .execution.latency import clock_kind
        self.blocking = clock_kind(cfg) != "wall"
        self.timeout = float(cfg.get("render_timeout_s", 120))
        if not np.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("render_timeout_s 必须是正数")
        self.episode = -1
        self.pending = self.latest = None
        ctx = mp.get_context("spawn")
        self.buffer = ctx.RawArray("B", 3 * len(cfg["cameras"]) * size * size)
        self.views = _views(self.buffer, size)
        self.pipe, child = ctx.Pipe()
        self.worker = ctx.Process(target=_render, args=(child, factory, cfg, self.buffer), daemon=True)
        try:
            self.worker.start()
        except BaseException:
            self.pipe.close()
            raise
        finally:
            child.close()
        self._io = ThreadPoolExecutor(max_workers=1, thread_name_prefix="simulation-render")
        self._reply = None

    @property
    def dropped(self):
        return len(self.skipped)

    def _failed(self):
        return RuntimeError(f"渲染进程意外退出，退出码 {self.worker.exitcode}")

    def receive(self, wait=False):
        if self.pending is None:
            if not self.worker.is_alive():
                raise self._failed()
            return self.latest
        expected, captured, state = self.pending
        remaining = self.timeout - (perf_counter() - captured)
        if wait and not self._reply.done():
            wait_for([self._reply], timeout=max(0., remaining))
        if not self._reply.done():
            if not self.worker.is_alive():
                raise self._failed()
            if wait or remaining <= 0:
                raise TimeoutError(f"渲染进程超时，等待 {expected}")
            return self.latest
        try:
            packet, arrived = self._reply.result()
        except (EOFError, OSError) as exc:
            raise self._failed() from exc
        if isinstance(packet, str):
            raise RuntimeError(packet)
        if arrived - captured > self.timeout:
            raise TimeoutError(f"渲染进程超时，回包迟到 {expected}")
        token, rendered, readback = packet
        if token != expected or token[0] != self.episode:
            self.pending = None
            raise RuntimeError(f"渲染帧错序，收到 {token}，期望 {expected}")
        episode, frame_id, tick = token
        images = list(self.views.copy())
        timing = dict(episode_id=episode, frame_id=frame_id, tick=tick, captured=captured,
                      rendered=rendered, available=perf_counter(), readback=readback)
        self.latest = dict(**timing, image=images, camera_state=state)
        self.events.append(timing)
        self.pending = None
        return self.latest

    def reset(self, env: SimulationEnv, reset):
        self.receive(True)
        self.episode += 1
        self.env = env
        self.frame_id = 0
        self.latest = None
        self.events, self.skipped = [], []
        self.capture(0, reset)
        self.receive(True)
        if not self.blocking:
            # 图形管线初始化不计入首帧年龄。主场景保持静止，副本无需再次重建。
            self.refresh_initial()
        return self.latest

    def refresh_initial(self):
        self.events.clear()
        self.capture(0)
        self.receive(True)

    def capture(self, tick, reset=None):
        self.receive()
        token = self.episode, self.frame_id, tick
        self.frame_id += 1
        captured = perf_counter()
        if self.pending is not None:
            self.skipped.append(dict(episode_id=self.episode, frame_id=token[1], tick=tick,
                                     requested=captured, reason="busy"))
            return
        state = self.env.observe().copy()
        snapshot = self.env.capture_render_state(tick)
        # 物理线程先固定快照内容，防止后台序列化时场景已推进。只提交一个在途请求。
        payload = ForkingPickler.dumps((token, snapshot, reset))
        self.pending = token, captured, state
        self._reply = self._io.submit(_exchange, self.pipe, payload, self._reply is None)
        if self.blocking:
            self.receive(True)

    def observe(self, step, tick, alignment):
        frame = self.receive()
        if frame is None or frame["episode_id"] != self.episode or frame["tick"] > tick:
            raise RuntimeError("缺少当前回合图像或试图读取未来帧")
        # 后端可复用观测缓冲区。异步策略和历史记录需要稳定的采样值。
        current = self.env.observe().copy()
        aligned = alignment == "aligned"
        return dict(frame, step=step, state=frame["camera_state"] if aligned else current,
                    state_tick=frame["tick"] if aligned else tick, current_state=current)

    def close(self):
        if self.pipe.closed:
            return
        # 不能在这里再次向已满的管道发送停止消息。先让对端退出以释放阻塞中的收发。
        if self._reply is None or self._reply.done():
            self.pipe.close()
            self.worker.join(timeout=min(5., self.timeout))
        if self.worker.is_alive():
            self.worker.terminate()
            self.worker.join(timeout=2)
        if self.worker.is_alive():
            self.worker.kill()
            self.worker.join()
        self.pipe.close()
        self._io.shutdown(wait=True, cancel_futures=True)
