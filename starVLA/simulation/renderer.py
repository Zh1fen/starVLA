"""多相机共用一块帧缓冲，管道只传小型状态与完成通知。"""
import multiprocessing as mp
import traceback
from time import perf_counter

import numpy as np


def _views(buffer, size):
    return np.frombuffer(buffer, dtype=np.uint8).reshape(-1, size, size, 3)


def _host_cameras(env, keys):
    """单场景标准 RGB 使用 Vulkan 主机读回，避免 CUDA 互操作和额外同步。"""
    if getattr(env, "obs_mode", None) != "rgb" or getattr(env, "num_envs", 0) != 1:
        return None
    from mani_skill.envs.sapien_env import BaseEnv
    from mani_skill.render.shaders import PREBUILT_SHADER_CONFIGS
    from mani_skill.sensors.camera import Camera as SensorCamera

    if (env.gpu_sim_enabled or env.backend.render_backend != "sapien_cuda"
            or type(env)._get_obs_sensor_data is not BaseEnv._get_obs_sensor_data):
        return None
    cameras = []
    for key in keys:
        sensor = env.scene.sensors[key]
        if type(sensor) is not SensorCamera:
            return None
        shader = sensor.config.shader_config
        raw = getattr(sensor.camera, "_render_cameras", ())
        if (shader.shader_pack != "minimal" or len(raw) != 1
                or not callable(getattr(raw[0], "get_picture", None))
                or shader.texture_transforms.get("Color") is not
                PREBUILT_SHADER_CONFIGS["minimal"].texture_transforms["Color"]):
            return None
        cameras.append(raw[0])
    return cameras


def _host_rgb(env, cameras, views):
    # 与 BaseEnv 相同的可见性和拍摄时刻。minimal 的 Color 是 RGBA8，原生变换只取前三通道。
    for obj in env._hidden_objects:
        obj.hide_visual()
    env.scene.update_render(update_sensors=True, update_human_render_cameras=False)
    env.capture_sensor_data()
    for target, camera in zip(views, cameras, strict=True):
        rgba = camera.get_picture("Color")
        np.copyto(target, rgba[..., :3], casting="no")


def _render(pipe, factory, cfg, buffer):
    import torch
    env = None
    try:
        views = _views(buffer, cfg["size"])
        env = factory(cfg, camera=True)
        keys = list(cfg.get("cameras", {"front":"base_camera", "wrist":"hand_camera"}).values())
        readback = cfg.get("rgb_readback", "auto")
        cameras = None
        while True:
            packet = pipe.recv()
            if packet is None:
                break
            tick, captured, snapshot, seed = packet
            if seed is not None:
                reset = seed if isinstance(seed, dict) else {"seed": seed}
                env.reset(**reset)
                # 重置可能重建相机，不能跨场景使用旧句柄。
                cameras = None if readback == "native" else _host_cameras(env, keys)
                if readback == "host" and not cameras:
                    raise ValueError("此环境不支持 host 读回，请选 auto 或 native")
            env.set_state(torch.from_numpy(snapshot))
            if cameras:
                _host_rgb(env, cameras, views)
            else:
                sensors = env._get_obs_sensor_data()
                for target, key in zip(views, keys, strict=True):
                    np.copyto(target, sensors[key]["rgb"][0].cpu().numpy(), casting="no")
            pipe.send((tick, captured, perf_counter(), "host" if cameras else "native"))
    except (EOFError, BrokenPipeError, ConnectionResetError):
        return
    except Exception:
        pipe.send(traceback.format_exc())
    finally:
        if env is not None:
            env.close()
        pipe.close()


class Camera:
    def __init__(self, factory, cfg):
        if cfg.get("rgb_readback", "auto") not in ("auto", "native", "host"):
            raise ValueError("rgb_readback 仅支持 auto、native 或 host")
        ctx = mp.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        size = cfg["size"]
        self.seed = cfg["seed"]
        self.buffer = ctx.RawArray("B", 3 * len(cfg.get("cameras", ("front", "wrist"))) * size * size)
        self.views = _views(self.buffer, size)
        self.worker = ctx.Process(target=_render, args=(child, factory, cfg, self.buffer), daemon=True)
        self.worker.start()
        child.close()
        self.blocking = cfg["mode"] == "step"
        self.pending = False
        self.latest = None

    def receive(self, wait=False):
        if self.pending and self.pipe.poll(120 if wait else 0):
            self.pending = False
            try:
                packet = self.pipe.recv()
            except EOFError as exc:
                raise RuntimeError(f"渲染进程意外退出，退出码 {self.worker.exitcode}") from exc
            if isinstance(packet, str):
                raise RuntimeError(packet)
            tick, captured, rendered, readback = packet
            # 下一条请求才会触发覆写。只在新帧到达时复制，避免历史观测随缓冲区变化。
            images = list(self.views.copy())
            timing = dict(tick=tick, captured=captured, rendered=rendered, available=perf_counter(),
                          readback=readback)
            self.latest = dict(**timing, image=images)
            self.events.append(timing)
        elif wait and self.pending:
            raise TimeoutError("渲染进程超时")
        return self.latest

    def reset(self, env, seed=None):
        self.receive(True)
        self.events = []
        self.dropped = 0
        self.env = env
        self.capture(0, self.seed if seed is None else seed)
        self.receive(True)
        if not self.blocking:
            # 子进程创建、场景重置和图形管线预热不属于首帧的采集年龄。
            # 从原地静止的相同场景重新取样，保留真实渲染耗时。
            self.events.clear()
            self.capture(0)
        return self.receive(True)

    def capture(self, tick, seed=None):
        self.receive()
        if self.pending:
            self.dropped += 1
            return
        self.pipe.send((tick, perf_counter(), self.env.get_state().cpu().numpy(), seed))
        self.pending = True
        if self.blocking:
            self.receive(True)

    def close(self):
        try:
            if self.worker.is_alive():
                self.pipe.send(None)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            self.pipe.close()
            self.worker.join(timeout=10)
            if self.worker.is_alive():
                self.worker.terminate()
                self.worker.join()
