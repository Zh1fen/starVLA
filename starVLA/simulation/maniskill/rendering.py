"""ManiSkill 仅传送有名字的刚体和关节状态。外观变化由任务显式导出和恢复。"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RenderSnapshot:
    tick: int
    scene_version: int
    physics: dict
    camera_poses: dict
    visuals: object


def snapshot(env, tick, keys):
    # 物理状态按名称匹配。扁平向量在场景重建后可能按旧的对象顺序解释。
    state = env.scene.get_sim_state()
    physics = {kind: {name: v.detach().cpu().numpy() for name, v in group.items()}
               for kind, group in state.items()}
    export = getattr(env, "starvla_visual_state", None)
    version = getattr(env, "starvla_scene_version", 0)
    if type(version) is not int or version < 0:
        raise ValueError("starvla_scene_version 必须是非负整数")
    # 相机安装位姿独立于关节状态。腕部相机随连杆移动，只需同步相对于连杆的外参。
    poses = {}
    for key in keys:
        camera = getattr(env.scene.sensors[key], "camera", None)
        if hasattr(camera, "get_local_pose"):
            poses[key] = camera.get_local_pose().raw_pose[0].detach().cpu().numpy().copy()
    return RenderSnapshot(tick, version, physics, poses, export(tick) if export else None)


def _layout(physics):
    return {(kind, name): tuple(v.shape) for kind, group in physics.items() for name, v in group.items()}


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


class Replica:
    """独立场景不执行 step。重建后必须重新查找传感器和校验对象名称。"""

    def __init__(self, make, cfg):
        self.keys = tuple(cfg["cameras"].values())
        self.readback = cfg.get("rgb_readback", "auto")
        self.env = make(cfg, camera=True)
        self.version = None

    def _reset(self, packet, reset):
        if reset is not None:
            self.env.reset(**reset)
        if getattr(self.env, "starvla_scene_version", 0) != packet.scene_version:
            rebuild = getattr(self.env, "starvla_rebuild_scene", None)
            if rebuild is None:
                raise ValueError("场景版本变化，任务需要实现 starvla_rebuild_scene")
            rebuild(packet.scene_version, packet.visuals)
            if getattr(self.env, "starvla_scene_version", 0) != packet.scene_version:
                raise ValueError("任务重建后场景版本仍不一致")
        self.version = packet.scene_version
        self.poses = {}
        self.layout = _layout(self.env.scene.get_sim_state())
        self.cameras = None if self.readback == "native" else _host_cameras(self.env, self.keys)
        if self.readback == "host" and not self.cameras:
            raise ValueError("此环境不支持 host 读回，请选 auto 或 native")

    def render(self, packet, reset, views):
        import torch
        if reset is not None or self.version != packet.scene_version:
            self._reset(packet, reset)
        if _layout(packet.physics) != self.layout:
            raise ValueError("主环境与渲染副本的物体、关节或状态维度不一致")
        state = {kind: {name: torch.from_numpy(v) for name, v in group.items()}
                 for kind, group in packet.physics.items()}
        self.env.set_state_dict(state)
        for key, pose in packet.camera_poses.items():
            if key not in self.poses or not np.array_equal(pose, self.poses[key]):
                import sapien
                self.env.scene.sensors[key].camera.set_local_pose(sapien.Pose(pose[:3], pose[3:]))
                self.poses[key] = pose
        if packet.visuals is not None:
            restore = getattr(self.env, "starvla_apply_visual_state", None)
            if restore is None:
                raise ValueError("任务导出了视觉状态，但缺少 starvla_apply_visual_state")
            restore(packet.visuals, packet.tick)
        if self.cameras:
            _host_rgb(self.env, self.cameras, views)
            return "host"
        sensors = self.env._get_obs_sensor_data()
        for target, key in zip(views, self.keys, strict=True):
            np.copyto(target, sensors[key]["rgb"][0].cpu().numpy(), casting="no")
        return "native"

    def close(self):
        self.env.close()
