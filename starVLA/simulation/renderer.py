"""隔离渲染上下文。实时模式只允许一个在途快照，渲染慢时跳帧。"""
import multiprocessing as mp
from time import perf_counter
import traceback


def _render(pipe, factory, cfg):
    import torch
    env = None
    try:
        env = factory(cfg, camera=True)
        env.reset(seed=cfg["seed"])
        while True:
            packet = pipe.recv()
            if packet is None:
                break
            tick, captured, snapshot = packet
            env.set_state(torch.from_numpy(snapshot))
            views = env.get_obs()["sensor_data"]
            images = [views[key]["rgb"][0].cpu().numpy() for key in ("base_camera", "hand_camera")]
            pipe.send((tick, captured, images))
    except Exception:
        pipe.send(traceback.format_exc())
    finally:
        if env is not None:
            env.close()
        pipe.close()


class Camera:
    def __init__(self, factory, cfg):
        ctx = mp.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self.worker = ctx.Process(target=_render, args=(child, factory, cfg), daemon=True)
        self.worker.start()
        child.close()
        self.blocking = cfg["mode"] == "step"
        self.pending = False
        self.latest = None

    def receive(self, wait=False):
        if self.pending and (wait or self.pipe.poll()):
            if not self.pipe.poll(120):
                raise TimeoutError("渲染进程超时")
            packet = self.pipe.recv()
            self.pending = False
            if isinstance(packet, str):
                raise RuntimeError(packet)
            tick, captured, images = packet
            ready = perf_counter()
            self.latest = dict(tick=tick, captured=captured, available=ready, image=images)
            self.events.append(dict(tick=tick, captured=captured, available=ready))
        return self.latest

    def reset(self, env):
        self.receive(True)
        self.events = []
        self.dropped = 0
        self.env = env
        self.capture(0)
        return self.receive(True)

    def capture(self, tick):
        self.receive()
        if self.pending:
            self.dropped += 1
            return
        self.pipe.send((tick, perf_counter(), self.env.get_state().cpu().numpy()))
        self.pending = True
        if self.blocking:
            self.receive(True)

    def close(self):
        try:
            self.receive(True)
            if self.worker.is_alive():
                self.pipe.send(None)
        finally:
            self.pipe.close()
            self.worker.join(timeout=10)
            if self.worker.is_alive():
                self.worker.terminate()
                self.worker.join()
