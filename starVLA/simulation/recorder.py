"""直接写 LeRobot v3。每行对应一次实际控制，复用最近已经可用的图像。"""
import numpy as np


def create_dataset(path, cfg):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    image = dict(dtype="video", shape=(cfg["size"], cfg["size"], 3),
                 names=["height", "width", "channels"])
    names = (["dx", "dy", "dz", "drx", "dry", "drz"] if cfg["control"] == "pd_ee_delta_pose"
             else [f"joint_{i}" for i in range(1, 8)]) + ["gripper"]
    features = {
        "observation.state": dict(dtype="float32", shape=(16,), names=[
            *(f"joint_{i}" for i in range(1, 8)), "finger_l", "finger_r",
            "tcp_x", "tcp_y", "tcp_z", "qw", "qx", "qy", "qz"]),
        "action": dict(dtype="float32", shape=(len(names),), names=names),
        "observation.images.front": image.copy(),
        "observation.images.wrist": image.copy(),
        "observation.camera_tick": dict(dtype="int64", shape=(1,), names=["physics_tick"]),
        "timing": dict(dtype="float32", shape=(4,),
                       names=["captured_s", "available_s", "observed_s", "applied_s"]),
    }
    return LeRobotDataset.create(repo_id=f"local/{path.name}", root=path, robot_type="panda_wristcam",
                                 fps=cfg["control_hz"], features=features, vcodec="h264",
                                 video_backend="pyav")


def save_episode(dataset, frames, task, trace):
    for (obs, action), step in zip(frames, trace["control"], strict=True):
        wall = [obs["captured"], obs["available"], step["observed"], step["applied"]]
        dataset.add_frame({
            "observation.state": obs["state"], "action": action, "task": task,
            "observation.images.front": obs["image"][0],
            "observation.images.wrist": obs["image"][1],
            "observation.camera_tick": np.array([obs["tick"]], dtype=np.int64),
            "timing": (np.asarray(wall) - trace["start"]).astype(np.float32),
        })
    dataset.save_episode(parallel_encoding=False)
