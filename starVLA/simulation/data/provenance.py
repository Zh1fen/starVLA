"""用原生动作、任务、控制器和种子标识源回合。路径和合并后的编号不参与计算。"""
from hashlib import sha256
import json

import numpy as np


def action_id(env_id, seed, control, actions):
    h = sha256()

    def update(item):
        h.update(json.dumps(item, sort_keys=True, separators=(",", ":")).encode()+b"\0")

    def feed(x):
        if hasattr(x, "keys"):
            for key in sorted(x):
                update(key)
                feed(x[key])
            return
        a = np.ascontiguousarray(x, dtype="<f4")
        if a.ndim != 2 or not a.size or not np.isfinite(a).all():
            raise ValueError("来源动作必须是非空有限矩阵")
        update(a.shape)
        h.update(a.tobytes())

    update([env_id, seed, control])
    feed(actions)
    return h.hexdigest()


def origin_digest(row):
    """绑定来源与派生动作。转换控制器后两个 UID 可不同，路径移动不影响校验。"""
    fields = ("seed", "steps", "source_type", "source_episode", "source_uid", "action_uid",
              "export_uid", "episode_id" if "episode_id" in row else "episode")
    payload = json.dumps([row.get(k) for k in fields], separators=(",", ":")).encode()
    return sha256(payload).hexdigest()


def load_origins(path, rows):
    """支持旧合并清单。只读当前归档，永不跟随清单中的外部路径。"""
    if path.name != "trajectory.h5" or not (path.parent/"sources.jsonl").is_file():
        return {}
    items = [json.loads(x) for x in (path.parent/"sources.jsonl").read_text().splitlines()]
    if len(items) != len(rows):
        raise ValueError("原始来源清单数量与轨迹不符")
    result = {}
    for row, item in zip(rows, items, strict=True):
        idx = row["episode_id"]
        if (item.get("episode_id") != idx or item.get("seed") != row["episode_seed"]
                or item.get("steps") != row["elapsed_steps"]):
            raise ValueError("来源清单的回合号、种子或长度与轨迹不符")
        if item.get("version") == 1 and not all(item.get(k) for k in ("source_uid", "action_uid")):
            raise ValueError("版本 1 的来源清单缺少动作摘要")
        if "origin_digest" in item and item["origin_digest"] != origin_digest(item):
            raise ValueError("来源清单与派生动作的绑定不一致")
        result[idx] = item
    return result


def lineage(source, row, actions, *, output_id=None, control=None, output_actions=None):
    """保留最初输入与上一跳。控制器转换改变 action_uid，原始 source_uid 不变。"""
    idx, seed = row["episode_id"], row["episode_seed"]
    base = source.origins.get(idx, {})
    mode = row.get("control_mode", source.recorded.get("actual_control"))
    uid = action_id(source.env_info["env_id"], seed, mode, actions)
    if base.get("action_uid", uid) != uid:
        raise ValueError(f"轨迹 {idx} 的动作已改变，与来源清单不符")
    original = base.get("source_uid", uid)
    if output_actions is None:
        output_uid, steps = uid, row["elapsed_steps"]
    else:
        output_uid = action_id(source.env_info["env_id"], seed, control, output_actions)
        steps = len(output_actions)
    return dict(version=1, episode_id=idx if output_id is None else output_id,
                seed=seed, steps=steps, path=str(source.path), episode=idx,
                source_type=base.get("source_type", source.source_type),
                source_desc=base.get("source_desc", source.source_desc),
                source_path=base.get("source_path", base.get("path", str(source.path))),
                source_episode=base.get("source_episode", base.get("episode", source.source_ids[idx])),
                source_steps=base.get("source_steps", row["elapsed_steps"]),
                source_control=base.get("source_control", mode),
                source_uid=original, action_uid=output_uid)


def write_origins(folder, records):
    ids = {r["source_uid"] for r in records}
    if len(ids) != len(records):
        raise ValueError("重复合并同一原始回合或它的派生轨迹")
    with (folder/"sources.jsonl").open("x") as output:
        for row in records:
            print(json.dumps(dict(row, origin_digest=origin_digest(row))), file=output)


def check_camera_states(capture, current, camera, stride):
    """按曝光步对齐，延迟交付不改变拍摄当时的本体状态。控制步之间的曝光没有同步状态可对照。"""
    if (stride <= 0 or capture.ndim != 1 or not capture.size or not np.issubdtype(capture.dtype, np.integer)
            or len(capture) != len(current) or capture[0] != 0 or np.any(capture[1:] < capture[:-1])
            or np.any(capture > np.arange(len(current))*stride)):
        raise ValueError("相机曝光步无效或晚于对应控制步")
    same = np.diff(capture) == 0
    if (camera.shape != current.shape or not np.isfinite(camera).all() or not np.isfinite(current).all()
            or not np.array_equal(camera[:-1][same], camera[1:][same])):
        raise ValueError("同帧本体状态改变或状态无效")
    control, offset = np.divmod(capture, stride)
    boundary = offset == 0
    if not np.array_equal(camera[boundary], current[control[boundary]]):
        raise ValueError("曝光时的本体状态与该物理步记录的控制状态不一致")


def verify_export(root, meta, columns, bounds):
    """核对导出的扁平动作。多臂原生字典和展平后的摘要分开记录。"""
    if "data_version" not in meta:
        if any(k in meta for k in ("observation_source", "timing_origin", "origin_digest")):
            raise ValueError("示范包含新版来源字段却未声明 data_version")
        return
    source = meta.get("observation_source")
    clock = {"online": "online", "replay": "replay", "official_replay": "none"}
    if (type(meta["data_version"]) is not int or meta["data_version"] != 1
            or meta.get("origin_digest", "sha256") != "sha256"
            or source not in clock or meta.get("timing_origin") != clock[source]
            or (source == "official_replay") != (meta.get("observation") == "qpos")):
        raise ValueError("不支持的示范版本或观测与时序来源不一致")
    rows = (root/"meta/replay.jsonl").read_text().splitlines()
    for i, (line, (a, b)) in enumerate(zip(rows, bounds, strict=True)):
        row = json.loads(line)
        uid = action_id(meta["env_id"], row["seed"], meta["actual_control"], columns["action"][a:b])
        bound = "origin_digest" in meta or "origin_digest" in row
        if (not row.get("source_uid") or not row.get("action_uid") or row.get("export_uid") != uid
                or (source == "online" and row["source_uid"] != uid)
                or (bound and row.get("origin_digest") != origin_digest(row))
                or (isinstance(meta["actual_control"], str) and uid != row["action_uid"])):
            raise ValueError(f"回合 {i} 的动作、控制器或来源摘要不一致")
        if source == "official_replay":
            continue
        hz, rate = meta["physics_hz"], meta["control_hz"]
        if (type(hz) is not int or type(rate) is not int or rate <= 0 or hz < rate or hz % rate
                or meta["alignment"] not in ("aligned", "latest")):
            raise ValueError("非法的控制频率或本体对齐方式")
        stride = hz//rate
        control = np.arange(b-a)*stride
        capture = columns["observation.camera_tick"][a:b].reshape(-1)
        frame = columns["observation.frame_id"][a:b].reshape(-1)
        camera = columns["observation.camera_state"][a:b]
        current = columns["observation.current_state"][a:b]
        check_camera_states(capture, current, camera, stride)
        state = capture if meta["alignment"] == "aligned" else control
        timing = columns["timing"][a:b]
        same = np.diff(frame) == 0
        if (not np.array_equal(columns["control_tick"][a:b].reshape(-1), control)
                or not np.array_equal(columns["observation.state_tick"][a:b].reshape(-1), state)
                or len(capture) != b-a or len(frame) != b-a
                or frame[0] < 0 or np.any(np.diff(frame) < 0)
                or np.any(same != (np.diff(capture) == 0))
                or timing.shape != (b-a, 4) or not np.isfinite(timing).all()
                or np.any(np.diff(timing, axis=1) < 0) or np.any(np.diff(timing, axis=0) < 0)
                or np.any(timing[1:, 2] < timing[:-1, 3])
                or np.any(np.diff(timing[:, :2], axis=0)[same] != 0)):
            raise ValueError(f"回合 {i} 的相机、控制或本体时间不一致")
        chosen = camera if meta["alignment"] == "aligned" else current
        if not np.array_equal(columns["observation.state"][a:b], chosen):
            raise ValueError(f"回合 {i} 的同帧本体状态或观测对齐不一致")


def dataset_meta(cfg, source):
    return dict(cfg, data_version=1, origin_digest="sha256", observation_source=source,
                timing_origin={"online": "online", "replay": "replay",
                               "official_replay": "none"}[source])
