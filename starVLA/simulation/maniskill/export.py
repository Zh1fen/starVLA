"""ManiSkill 的 RGB + qpos 配方。沿用官方回合表、视频格式与元数据，分批处理像素。"""
import json

import numpy as np

from ..data.provenance import dataset_meta, lineage, origin_digest
from ..recorder import output_dataset


def _pixel_stats(histogram, frames):
    # 对全部像素做精确统计，无需缓存图片或随机抽样。
    n = histogram.sum(axis=1)
    levels = np.arange(256)/255.
    mean = histogram @ levels / n
    variance = histogram @ levels**2 / n - mean**2
    stats = dict(min=histogram.astype(bool).argmax(1)/255.,
                 max=1-histogram[:, ::-1].astype(bool).argmax(1)/255.,
                 mean=mean, std=np.sqrt(np.maximum(0, variance)), count=np.full(3, frames))
    return {k: v[:, None, None].tolist() for k, v in stats.items()}


def _video(rgb, path, count, fps, size, resize):
    import av
    import cv2

    if (rgb.ndim != 4 or rgb.shape[-1] != 3 or len(rgb) != count+1 or rgb.dtype != np.uint8
            or size % 2):
        raise ValueError("官方视频需要 T+1 帧 uint8 RGB 和偶数分辨率")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size, size))
    if not writer.isOpened():
        raise RuntimeError(f"视频写入失败 {path}")
    hist = np.zeros((3, 256), dtype=np.int64)
    try:
        # 末帧是最后一次动作执行后的观测，不给它虚构下一步动作。
        for first in range(0, count, 16):
            block = rgb[first:min(first+16, count)]
            for channel in range(3):
                hist[channel] += np.bincount(block[..., channel].ravel(), minlength=256)
            for frame in block:
                image = resize(frame, (size, size))
                writer.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    with av.open(str(path)) as mux:
        v = mux.streams.video[0]
        if (v.frames, v.width, v.height, v.average_rate) != (count, size, size, fps):
            raise ValueError(f"视频写入后帧数、尺寸或频率不符 {path}")
    return hist


def convert_official(path, cfg, source):
    """以 HDF5 的键顺序生成数据。显式记录 traj_10 排在 traj_2 前的回合映射。"""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from mani_skill.trajectory import convert_to_lerobot as converter

    fps, size, task = cfg["control_hz"], cfg["size"], cfg["instruction"]
    chunk_size = converter.DEFAULT_CHUNKS_SIZE
    with output_dataset(path) as work, source.open() as h5:
        episodes = {row["episode_id"]: row for row in source.rows}
        order = [int(s[5:]) for s in h5 if s.startswith("traj_") and int(s[5:]) in episodes]
        if not order or set(order) != set(episodes):
            raise ValueError("官方回放缺少所选回合")
        sample = h5[f"traj_{order[0]}"]
        cameras = converter.detect_rgb_cameras(sample["obs"])
        if (not cameras or "obs/agent/qpos" not in sample or "actions" not in sample
                or set(cameras) != set(cfg["cameras"].values())):
            raise ValueError("官方格式需要单臂 RGB、qpos、连续动作和全部原始视角")
        converter.create_directory_structure(work, cameras, len(order), chunk_size)
        schema = pa.schema([("action", pa.list_(pa.float32())), ("observation.state", pa.list_(pa.float32())),
                            ("timestamp", pa.float32()), ("frame_index", pa.int64()), ("episode_index", pa.int64()),
                            ("index", pa.int64()), ("task_index", pa.int64()), ("task", pa.string())])
        tables, lengths, origins, view_stats = [], [], [], []
        totals = {cam: np.zeros((3, 256), dtype=np.int64) for cam in cameras}
        cursor = 0
        for i, j in enumerate(order):
            group, row = h5[f"traj_{j}"], episodes[j]
            raw, state = group["actions"][:], group["obs/agent/qpos"][:]
            n = len(raw)
            if (not n or row["elapsed_steps"] != n or row.get("success") is not True
                    or ("success" in group and not group["success"][-1])
                    or state.shape != (n+1, cfg["qdim"]) or raw.shape != (n, len(cfg["action_names"]))
                    or not np.isfinite(state).all()):
                raise ValueError(f"原始轨迹 {j} 的状态、动作长度或结果不合法")
            origin = lineage(source, row, raw)
            origins.append(dict(episode=i, replay_episode=j, verified=True, export_uid=origin["action_uid"], **{
                k: origin[k] for k in ("steps", "seed", "source_episode", "source_uid", "source_type",
                                       "source_path", "action_uid")}))
            origins[-1]["origin_digest"] = origin_digest(origins[-1])
            table = converter.process_episode(dict(actions=raw, robot_state=state[:-1]), i, True, fps,
                                              task_name=task)
            table["index"] = range(cursor, cursor+n)
            cursor += n
            tables.append(table)
            lengths.append(n)
            part = f"chunk-{i//chunk_size:03d}"
            per_view = {}
            for cam in cameras:
                dest = work/"videos"/f"observation.images.{cam}"/part/f"file-{i:03d}.mp4"
                hist = _video(group[f"obs/sensor_data/{cam}/rgb"], dest, n, fps, size,
                              converter.resize_image_with_padding)
                totals[cam] += hist
                for key, v in _pixel_stats(hist, n).items():
                    per_view[f"stats/observation.images.{cam}/{key}"] = v
            view_stats.append(per_view)
            if (i+1) % chunk_size == 0 or i == len(order)-1:
                block = [pa.Table.from_pandas(df, schema=schema, preserve_index=False)
                         for df in tables[i//chunk_size*chunk_size:]]
                pq.write_table(pa.concat_tables(block), work/"data"/part/"file-000.parquet")
        stats = converter.calculate_statistics(tables, {}, True)
        stats.update({f"observation.images.{cam}": _pixel_stats(hist, cursor) for cam, hist in totals.items()})
        (work/"meta/stats.json").write_text(json.dumps(stats, indent=2))
        converter.create_meta_files(work, lengths, cursor, len(cfg["action_names"]), cfg["qdim"], cameras,
                                    {}, task, chunk_size, fps, size, size, tables, {}, cfg["robot_type"])
        summary = work/"meta/episodes/chunk-000/file-000.parquet"
        episodes_table = pq.read_table(summary)
        for field in view_stats[0]:
            episodes_table = episodes_table.append_column(field, pa.array([r[field] for r in view_stats]))
        pq.write_table(episodes_table, summary)
        # 逐文件重新读取已经写好的列，核对动作、状态、全局偏移与源回合。
        first = 0
        for file in sorted((work/"data").rglob("*.parquet")):
            table = pq.read_table(file, columns=["episode_index", "action", "observation.state", "index"])
            for indices in np.split(np.arange(len(table)), np.flatnonzero(np.diff(table["episode_index"]))+1):
                record = table.slice(int(indices[0]), len(indices))
                i = record["episode_index"][0].as_py()
                group = h5[f"traj_{order[i]}"]
                np.testing.assert_array_equal(record["index"].to_numpy(), np.arange(first, first+len(indices)))
                np.testing.assert_array_equal(np.array(record["action"].to_pylist(), np.float32), group["actions"][:])
                np.testing.assert_array_equal(np.array(record["observation.state"].to_pylist(), np.float32),
                                              group["obs/agent/qpos"][:-1])
                first += len(indices)
        if first != cursor:
            raise ValueError("官方数据集导出行数不一致")
        spec = dataset_meta(cfg, "official_replay")
        spec.update(observation="qpos", camera_hz=fps, alignment="latest", dataset_format="maniskill",
                    native_cameras=cameras)
        (work/"meta/starvla.json").write_text(json.dumps(spec, indent=2))
        (work/"meta/replay.jsonl").write_text("".join(json.dumps(row)+"\n" for row in origins))
