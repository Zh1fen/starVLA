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
        "observation.state": dict(dtype="float32", shape=shape, names=cfg["state_names"]),
        "observation.camera_state": dict(dtype="float32", shape=shape, names=None),
        "observation.current_state": dict(dtype="float32", shape=shape, names=None),
        "observation.state_tick": dict(dtype="int64", shape=(1,), names=["physics_tick"]),
        "action": dict(dtype="float32", shape=(len(names),), names=names),
        **{"observation.images."+name: image.copy() for name in cfg["cameras"]},
        "observation.camera_tick": dict(dtype="int64", shape=(1,), names=["physics_tick"]),
        "timing": dict(dtype="float32", shape=(4,),
                       names=["captured_s", "available_s", "observed_s", "applied_s"]),
    }
    if "robot_spec" in cfg:
        spec = cfg["robot_spec"]
        fields = spec["robot"]["arm"] if spec["space"] == "joint" else [
            "base_x", "base_y", "base_z", "qw", "qx", "qy", "qz"]
        features["controller.target"] = dict(dtype="float32", shape=(len(fields)+1,), names=fields+["gripper"])
        features["observation.gripper_width"] = dict(dtype="float32", shape=(1,), names=["width_m"])
    return LeRobotDataset.create(repo_id=f"local/{path.name}", root=path, robot_type=cfg["robot_type"],
                                 fps=cfg["control_hz"], features=features, vcodec="h264",
                                 video_backend="pyav", image_writer_threads=4)


def save_episode(dataset, frames, task, trace, spec=None):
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
            "observation.state": obs["state"],
            "observation.current_state": obs["current_state"],
            "observation.camera_state": obs["camera_state"],
            "observation.state_tick": np.array([obs["state_tick"]], dtype=np.int64), "action": action, "task": task,
            **dict(zip(views, obs["image"], strict=True)),
            "observation.camera_tick": np.array([obs["tick"]], dtype=np.int64),
            "timing": (np.asarray(wall) - trace["start"]).astype(np.float32),
        })
    dataset.save_episode(parallel_encoding=False)


def native_recorder(env, path, kind="scripted", description="StarVLA"):
    """单环境录制器。仅在确认成功后显式 flush，关闭时不补写未完成的轨迹。"""
    import gymnasium as gym
    from mani_skill.utils.wrappers.record import RecordEpisode

    if any((path / ("trajectory" + suffix)).exists() for suffix in (".h5", ".json")):
        raise FileExistsError(path)
    wrapper = RecordEpisode
    if isinstance(env.single_action_space, gym.spaces.Dict):
        # ManiSkill 3.0.1 的 RecordEpisode.reset 对占位动作调用 numpy.repeat。
        # 上游 FlattenActionSpaceWrapper 让录制器看到 Box，物理层仍收到按本体分组的动作。
        from mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper

        class MultiArmRecorder(RecordEpisode):
            def step(self, action):
                if isinstance(action, dict):
                    action = gym.spaces.flatten(self.unwrapped.single_action_space, action)
                return super().step(action)

        env = FlattenActionSpaceWrapper(env)
        wrapper = MultiArmRecorder
    return wrapper(env, output_dir=path, trajectory_name="trajectory", save_video=False,
                   save_on_reset=False, record_reward=False, source_type=kind, source_desc=description)


@contextmanager
def output_directory(path):
    """临时目录与最终目录位于同一文件系统，校验通过后才对外发布。"""
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".maniskill-", dir=path.parent) as temp:
        work = Path(temp) / path.name
        yield work
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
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
                    save_episode(ds, frames, cfg["instruction"], trace, cfg.get("robot_spec"))
                    row = dict(episode=index, verified=True, **stats)
                    print(json.dumps(row), file=log, flush=True)
                    return index

                yield add
        finally:
            ds.stop_image_writer()
            ds.finalize()


def convert_official(path, cfg, source):
    """官方转换器提取原生 RGB 和 qpos，保留原始传感器命名和存储顺序。"""
    import pyarrow.parquet as pq
    from mani_skill.trajectory import convert_to_lerobot as converter

    # 官方脚本按 HDF5 键顺序遍历，traj_10 排在 traj_2 前。记录显式映射，避免错配种子。
    with output_dataset(path) as work, source.open() as h5:
        episodes = {row["episode_id"]: row for row in source.rows}
        order = [int(s[5:]) for s in h5 if s.startswith("traj_")]
        if not order or sorted(order) != list(range(len(episodes))):
            raise ValueError("原生回放没有完整的连续回合")
        sample = h5["traj_0"]
        cameras = converter.detect_rgb_cameras(sample["obs"])
        if not cameras or "obs/agent/qpos" not in sample or "actions" not in sample:
            raise ValueError("官方格式需要单臂 RGB、qpos 和连续动作，请选 StarVLA 格式")
        if set(cameras) != set(cfg["cameras"].values()):
            raise ValueError("官方格式保留所有原始相机，不支持仅导出部分视角")
        converter.main(converter.Args(traj_path=str(source.path), output_dir=str(work),
                                       task_name=cfg["instruction"], fps=cfg["control_hz"],
                                       image_size=str(cfg["size"]), robot_type=cfg["robot_type"]))
        info = json.loads((work / "meta/info.json").read_text())
        if info["total_episodes"] != len(order):
            raise ValueError("导出回合数不一致")
        # 训练仍记录完整环境接口，策略输入只取关节，别名按真实传感器名映射。
        spec = dict(cfg, observation="qpos", camera_hz=cfg["control_hz"], alignment="latest",
                    dataset_format="maniskill", native_cameras=cameras)
        (work / "meta/starvla.json").write_text(json.dumps(spec, indent=2))
        rows = []
        for file in sorted((work / "data").rglob("*.parquet")):
            table = pq.read_table(file, columns=["episode_index", "action", "observation.state"])
            for group in np.split(np.arange(len(table)), np.flatnonzero(np.diff(table["episode_index"])) + 1):
                i = int(table["episode_index"][int(group[0])].as_py())
                j = order[i]
                g = h5[f"traj_{j}"]
                record = table.slice(int(group[0]), len(group))
                np.testing.assert_array_equal(np.array(record["action"].to_pylist(), np.float32), g["actions"][:])
                np.testing.assert_array_equal(np.array(record["observation.state"].to_pylist(), np.float32),
                                              g["obs/agent/qpos"][:-1])
                rows.append(dict(episode=i, replay_episode=j, source_episode=source.source_ids[j],
                                 seed=episodes[j]["episode_seed"], steps=len(group), verified=True))
        if len(rows) != len(order) or info["total_frames"] != sum(row["steps"] for row in rows):
            raise ValueError("导出的数据行与实际回放不符")
        (work / "meta/replay.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
