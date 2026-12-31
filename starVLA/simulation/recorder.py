"""直接写 LeRobot v3。每行对应一次实际控制，复用最近已经可用的图像。"""
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def create_dataset(path, cfg):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    image = dict(dtype="video", shape=(cfg["size"], cfg["size"], 3),
                 names=["height", "width", "channels"])
    names = cfg["action_names"]
    shape = (len(cfg["state_names"]),)
    features = {
        **{"observation."+k: dict(dtype="float32", shape=shape, names=list(cfg["state_names"]))
           for k in ("state", "camera_state", "current_state")},
        "observation.state_tick": dict(dtype="int64", shape=(1,), names=["physics_tick"]),
        "action": dict(dtype="float32", shape=(len(names),), names=names),
        **{"observation.images."+name: image.copy() for name in cfg["cameras"]},
        "observation.camera_tick": dict(dtype="int64", shape=(1,), names=["physics_tick"]),
        "observation.frame_id": dict(dtype="int64", shape=(1,), names=["camera_frame"]),
        "control_tick": dict(dtype="int64", shape=(1,), names=["physics_tick"]),
        "timing": dict(dtype="float32", shape=(4,),
                       names=["captured_s", "available_s", "observed_s", "applied_s"]),
    }
    if "robot_spec" in cfg:
        from .robot.action import target_names
        fields = target_names(cfg["robot_spec"])
        features["controller.target"] = dict(dtype="float32", shape=(len(fields),), names=fields)
        features["observation.gripper_width"] = dict(dtype="float32", shape=(1,), names=["width_m"])
    return LeRobotDataset.create(repo_id=f"local/{path.name}", root=path, robot_type=cfg["robot_type"],
                                 fps=cfg["control_hz"], features=features, vcodec="h264",
                                 video_backend="pyav", image_writer_threads=4)


def check_trace(frames, trace, cfg):
    """逐控制步检查在线观测身份、因果顺序与状态对齐，回放仅核对本次重渲染。"""
    from .data.provenance import check_camera_states

    stride, remainder = divmod(cfg["physics_hz"], cfg["control_hz"])
    if remainder or not stride or not frames or len(frames) != len(trace["control"]):
        raise ValueError("控制步与仿真时钟或动作长度不一致")
    views = {(f["episode_id"], f["frame_id"]): f for f in trace["camera"]}
    if len(views) != len(trace["camera"]):
        raise ValueError("重复的相机回执")
    aligned = cfg["alignment"] == "aligned"
    previous = -1
    for i, ((obs, _), step) in enumerate(zip(frames, trace["control"], strict=True)):
        key = (step["episode_id"], step["frame_id"])
        frame = views.get(key)
        if (frame is None or key != (obs["episode_id"], obs["frame_id"]) or i != step["step"]
                or not previous <= obs["tick"] <= i*stride or obs["tick"] != step["frame_tick"]
                or any(obs[k] != frame[k] for k in ("tick", "captured", "available"))):
            raise ValueError(f"第 {i} 步图像与相机日志不符")
        previous = obs["tick"]
        if (step["state_tick"] != obs["state_tick"] or obs["state_tick"] != (previous if aligned else i*stride)
                or not np.array_equal(obs["state"], obs["camera_state" if aligned else "current_state"])):
            raise ValueError(f"第 {i} 步本体状态与对齐配置不符")
        if i:
            last = frames[i-1][0]
            same = last["frame_id"] == obs["frame_id"]
            if (obs["frame_id"] < last["frame_id"] or same != (obs["tick"] == last["tick"])
                    or obs["captured"] < last["captured"] or obs["available"] < last["available"]
                    or step["observed"] < trace["control"][i-1]["end"]):
                raise ValueError(f"第 {i} 步相机回退或控制时序重叠")
        times = [obs["captured"], obs["available"], step["observed"], step["issued"], step["applied"], step["end"]]
        if not np.isfinite(times).all() or np.any(np.diff(times) < 0):
            raise ValueError(f"第 {i} 步相机、观测或执行时序不合法")
    check_camera_states(np.asarray([x["tick"] for x, _ in frames]),
                        np.stack([x["current_state"] for x, _ in frames]),
                        np.stack([x["camera_state"] for x, _ in frames]), stride)
    return stride


def save_episode(dataset, frames, task, trace, cfg):
    stride = check_trace(frames, trace, cfg)
    spec = cfg.get("robot_spec")
    views = [k for k in dataset.meta.features if k.startswith("observation.images.")]
    if spec is not None:
        from .robot.action import native_targets
        from .robot.embodiment import embodiment
        states = np.stack([x["current_state"] for x, _ in frames])
        raw = np.stack([u for _, u in frames])
        targets = native_targets(spec, states, raw).astype(np.float32)
        robot = embodiment(spec["robot"]["uid"])
        widths = robot.opening(states[:, robot.dof:robot.qdim]).astype(np.float32)
    for i, ((obs, action), step) in enumerate(zip(frames, trace["control"], strict=True)):
        wall = [obs["captured"], obs["available"], step["observed"], step["applied"]]
        dataset.add_frame({
            **({"controller.target": targets[i], "observation.gripper_width": widths[i:i+1]}
               if spec is not None else {}),
            "observation.frame_id": np.array([obs["frame_id"]], dtype=np.int64),
            "control_tick": np.array([i*stride], dtype=np.int64),
            "observation.state": obs["state"],
            "observation.current_state": obs["current_state"],
            "observation.camera_state": obs["camera_state"],
            "observation.state_tick": np.array([obs["state_tick"]], dtype=np.int64), "action": action, "task": task,
            **dict(zip(views, obs["image"], strict=True)),
            "observation.camera_tick": np.array([obs["tick"]], dtype=np.int64),
            "timing": (np.asarray(wall) - trace["start"]).astype(np.float32),
        })
    dataset.save_episode(parallel_encoding=False)


@contextmanager
def output_directory(path, *, allow_empty=False):
    """同一文件系统内原子发布。仅官方回放兼容调用方预建的空目录。"""
    def check_destination():
        if path.is_symlink() or (path.exists() and not (
                allow_empty and path.is_dir() and not any(path.iterdir()))):
            raise FileExistsError(path)

    check_destination()
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".maniskill-", dir=path.parent) as temp:
        work = Path(temp) / path.name
        yield work
        check_destination()
        work.rename(path)


@contextmanager
def output_dataset(path):
    with output_directory(path) as work:
        yield work
        info = json.loads((work / "meta/info.json").read_text())
        if not info["total_episodes"] or not info["total_frames"]:
            raise ValueError("没有成功且通过回放的示范")


@contextmanager
def dataset_writer(path, cfg):
    if path is None:
        yield None
        return
    with output_dataset(path) as work:
        ds = create_dataset(work, cfg)
        try:
            (work / "meta/starvla.json").write_text(json.dumps(cfg, indent=2))
            with (work / "meta/replay.jsonl").open("x") as log:
                def add(frames, trace, stats):
                    index = ds.num_episodes
                    save_episode(ds, frames, cfg["instruction"], trace, cfg)
                    from .data.provenance import action_id, origin_digest
                    row = dict(episode=index, verified=True, **stats)
                    if "data_version" in cfg:
                        row["export_uid"] = action_id(cfg["env_id"], stats["seed"], cfg["actual_control"],
                                                      np.stack([u for _, u in frames]))
                        row["origin_digest"] = origin_digest(row)
                    print(json.dumps(row), file=log, flush=True)
                    return index

                yield add
        finally:
            ds.stop_image_writer()
            ds.finalize()
