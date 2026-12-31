"""仿真数据和模型的边界。CPU 可运行，不会创建物理场景。"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from starVLA.simulation.data.dataset import (
    check_rows, episode_split, range_stats, source_groups,
)
from starVLA.simulation.data.video import VideoView
from starVLA.simulation.policy.models import (
    check_policy_spec, configure_framework, policy_spec, restore_progress,
)


def test_split_is_by_origin_not_export_id(tmp_path):
    bounds = [(0, 3), (3, 6), (6, 9), (9, 12)]
    rows = [dict(episode=i, source_uid=str(seed), seed=seed, steps=3, verified=True)
            for i, seed in enumerate([8, 9, 8, 10])]
    file = tmp_path/"meta/replay.jsonl"
    file.parent.mkdir()
    file.write_text("".join(json.dumps(r)+"\n" for r in rows))
    groups = source_groups(tmp_path, bounds)
    for seed in range(12):
        train, val, used, valid = episode_split(bounds, 2, .34, seed, groups=groups)
        assert (0 in valid) == (2 in valid)
        assert not set(used).intersection(val)
        assert set(train + val) == {0, 1, 3, 4, 6, 7, 9, 10}
        assert all(i//3 == (i+1)//3 for i in train+val)
    with pytest.raises(ValueError, match="同源"):
        episode_split(bounds, 2, .25, 17, groups=[7]*4)
    with pytest.raises(ValueError, match="不连续"):
        episode_split([(0, 4), (5, 8)], 2, .5, 12)


@pytest.mark.parametrize("change", [dict(seed=-1), dict(steps=1), dict(episode=1), dict(verified=False),
                                    dict(replay_success=False), dict(source_uid="2")])
def test_corrupt_provenance_is_rejected(tmp_path, change):
    rows = [dict(episode=i, source_uid=str(i+1), steps=3, seed=i+1, verified=True) for i in range(2)]
    rows[0].update(change)
    file = tmp_path/"meta/replay.jsonl"
    file.parent.mkdir()
    file.write_text("".join(json.dumps(r)+"\n" for r in rows))
    with pytest.raises(ValueError):
        source_groups(tmp_path, [(0, 3), (3, 6)])


@pytest.mark.parametrize("key", ["index", "frame_index", "episode_index", "timestamp"])
def test_frame_alignment(key):
    fields = dict(index=np.arange(4), frame_index=np.tile([0, 1], 2), episode_index=np.repeat([0, 1], 2),
                  timestamp=np.tile([0., .05], 2))
    bounds = [(0, 2), (2, 4)]
    check_rows(fields, bounds, 20)
    fields[key][2] += 1
    with pytest.raises(ValueError, match="第 1 个"):
        check_rows(fields, bounds, 20)


def test_video_budget_seek_across_files(tmp_path):
    av = pytest.importorskip("av")
    reference, files, episodes = [], [], []
    for f, n in enumerate([37, 29]):
        path = tmp_path/f"part{f}.mp4"
        files.append(path)
        with av.open(str(path), "w") as mux:
            stream = mux.add_stream("libx264", rate=20)
            stream.width = stream.height = 32
            stream.pix_fmt = "yuv420p"
            stream.gop_size = 9
            for k in range(n):
                rgb = np.full((32, 32, 3), 100*f+3*k, np.uint8)
                for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                    mux.mux(packet)
            for packet in stream.encode():
                mux.mux(packet)
        start = len(reference)
        with av.open(str(path)) as file:
            reference.extend(frame.to_ndarray(format="rgb24") for frame in file.decode(video=0))
        for a, b in [(0, 10), (10, n)]:
            episodes.append({"dataset_from_index": start+a, "dataset_to_index": start+b,
                             "videos/cam/from_timestamp": a/20, "videos/cam/to_timestamp": b/20})

    class Dataset:
        root = Path(tmp_path)
        meta = SimpleNamespace(episodes=episodes, fps=20, get_video_file_path=lambda i, key: files[i//2])

        def __len__(self):
            return len(reference)

    for budget in (3, 16, len(reference)):
        cam = VideoView(Dataset(), "cam", 32, budget*32**2*3)
        for i in [36, 37, 0, 65, *np.random.default_rng(4).permutation(len(cam))]:
            np.testing.assert_array_equal(cam[i], reference[i])
            assert cam.cached <= budget
        with pytest.raises(IndexError):
            _ = cam[len(cam)]
    episodes[3]["videos/cam/from_timestamp"] += .05
    with pytest.raises(ValueError, match="错位"):
        VideoView(Dataset(), "cam", 32, 32**2*3)


@pytest.mark.parametrize("bad", [dict(name="unknown"), dict(n_obs_steps=2), dict(horizon=8),
                                 dict(chunk_size=10), dict(module="foreign"), dict(num_inference_steps=110)])
def test_policy_declares_temporal_contract(bad):
    cfg = pytest.importorskip("omegaconf").OmegaConf
    f = cfg.create(dict(name="DiffusionPolicy", chunk_size=16))
    f.update(bad)
    with pytest.raises(ValueError):
        configure_framework(f)


def test_diffusion_numerics_and_model_contract():
    cfg = pytest.importorskip("omegaconf").OmegaConf
    f = cfg.create(dict(name="DiffusionPolicy", chunk_size=16, image_keys=["a", "b"], state_dim=2,
                        action_dim=2, image_size=[96, 96]))
    params = range_stats(np.array([-3., 1.]), np.array([1., 1.]))
    assert params == dict(mean=[-1., 1.], std=[2., .01])
    d = cfg.create(dict(simulation=dict(actual_control="position", observation="qpos"),
                        stats=dict(state=params, action=params), fps=20))
    d.policy_spec = policy_spec(f, d)
    assert f.horizon == f.n_action_steps == 16
    assert d.policy_spec.state == "qpos" and not d.policy_spec.uses_language
    check_policy_spec(f, d)
    d.stats.state.std[0] = 0
    with pytest.raises(ValueError, match="归一化"):
        check_policy_spec(f, d)
    f.image_keys = ["b", "a"]
    with pytest.raises(ValueError, match="声明"):
        check_policy_spec(f, d)
    model = SimpleNamespace(_ema=SimpleNamespace(optimization_step=0))
    restore_progress(model, 9)
    assert model._ema.optimization_step == 9


def test_control_and_camera_match_the_observations():
    from starVLA.simulation.recorder import check_trace
    from copy import deepcopy

    state = np.arange(3)
    image = dict(episode_id=0, frame_id=4, tick=0, captured=1., available=1.1)
    frames, trace = [], dict(camera=[image], control=[])
    for k in (0, 1):
        frames.append((dict(image, state=state+k, current_state=state+k,
                            camera_state=state, state_tick=k*10), None))
        trace["control"].append(dict(episode_id=0, frame_id=4, frame_tick=0, step=k, state_tick=k*10,
                                     observed=1.2+k, issued=1.3+k, applied=1.4+k, end=1.5+k))
    cfg = dict(physics_hz=500, control_hz=50, alignment="latest")
    assert check_trace(frames, trace, cfg) == 10
    for change in (dict(step=2), dict(frame_id=3), dict(frame_tick=5), dict(observed=1.), dict(state_tick=3)):
        broken = deepcopy(trace)
        broken["control"][1].update(change)
        with pytest.raises(ValueError):
            check_trace(frames, broken, cfg)
    broken = deepcopy(trace)
    broken["control"][1]["observed"] = 1.45
    with pytest.raises(ValueError, match="控制时序"):
        check_trace(frames, broken, cfg)
    changed = deepcopy(frames)
    changed[1][0]["camera_state"] = state + 1
    with pytest.raises(ValueError, match="同帧"):
        check_trace(changed, trace, cfg)
    cfg["alignment"] = "aligned"
    with pytest.raises(ValueError):
        check_trace(frames, trace, cfg)
    trace["control"][1]["state_tick"] = 0
    frames[1][0].update(state=state, state_tick=0)
    assert check_trace(frames, trace, cfg) == 10


def test_partial_capture_is_not_a_dataset(tmp_path):
    from starVLA.simulation.maniskill.trajectory import recording_output, Trajectories

    with pytest.raises(KeyboardInterrupt):
        with recording_output(tmp_path) as stage:
            (stage/"trajectory.h5").write_bytes(b"partial")
            raise KeyboardInterrupt
    assert not list(tmp_path.iterdir())
    (tmp_path/".recording").touch()
    with pytest.raises(ValueError, match="尚未提交"):
        Trajectories(tmp_path)


def test_conversion_records_actual_duration_and_trajectory():
    from starVLA.simulation.maniskill.trajectory import conversion_metrics

    def group(n):
        state = np.zeros((n+1, 15))
        state[:, 13] = np.linspace(0., 1., n+1)
        item = np.zeros((n+1, 3))
        item[:, 1] = np.linspace(0., .4, n+1)
        return {"actions": np.zeros((n, 2)), "env_states/actors": {"item": item},
                "env_states/articulations": {"arm": state}}

    x, y = group(2), group(4)
    y["env_states/actors"]["item"][-1, 2] = .01
    v = conversion_metrics(x, y, dict(control_hz=10), dict(control_hz=20))
    assert v["input_seconds"] == v["output_seconds"] == .2
    assert v["actors"]["item"]["final"] == pytest.approx(.01)
    assert v["joints"]["arm"]["peak"] == 0
    y["env_states/actors"]["item"][0, 2] = .01
    with pytest.raises(ValueError, match="初态"):
        conversion_metrics(x, y, dict(control_hz=10), dict(control_hz=20))


def test_pixel_statistics_over_all_samples():
    from starVLA.simulation.maniskill.export import _pixel_stats

    rgb = np.random.default_rng(78).integers(0, 256, size=(23, 13, 6, 3), dtype=np.uint8)
    hist = np.stack([np.bincount(a.ravel(), minlength=256) for a in np.moveaxis(rgb, -1, 0)])
    stats = _pixel_stats(hist, len(rgb))
    for name in ("mean", "std", "min", "max"):
        values = getattr(np, name)(rgb/255., axis=(0, 1, 2))
        np.testing.assert_allclose(np.squeeze(stats[name]), values)


def test_qpos_only_conversion_checks_trajectory():
    from starVLA.simulation.maniskill.trajectory import conversion_metrics

    src = {"actions": np.zeros((2, 1)), "obs/agent/qpos": np.array([[0.], [.3], [1.]])}
    ref = dict(control_hz=20)
    target = {"actions": np.zeros((2, 1))}
    with pytest.raises(ValueError, match="关节轨迹"):
        conversion_metrics(src, target, ref, ref)
    target["obs/agent/qpos"] = np.array([[0.], [.8], [1.]])
    assert conversion_metrics(src, target, ref, ref)["joints"]["qpos"]["peak"] == pytest.approx(.5)


def test_export_rejects_modified_action_or_frame(tmp_path):
    from starVLA.simulation.data.provenance import verify_export, action_id, dataset_meta, origin_digest

    m = dataset_meta(dict(env_id="Test", actual_control="joint", control_hz=10, physics_hz=100,
                          alignment="latest"), "replay")
    data = {"control_tick": np.array([0, 10]), "observation.camera_tick": np.array([0, 0]),
            "observation.state_tick": np.array([0, 10]), "observation.frame_id": np.array([0, 0]),
            "timing": np.zeros((2, 4)), "action": np.zeros((2, 1))}
    uid = action_id("Test", 4, "joint", data["action"])
    (tmp_path/"meta").mkdir()
    for key in ("observation.state", "observation.camera_state", "observation.current_state"):
        data[key] = np.zeros((2, 3))
    row = dict(seed=4, action_uid=uid, export_uid=uid, source_uid="f"*64)
    row["origin_digest"] = origin_digest(row)
    manifest = tmp_path/"meta/replay.jsonl"
    manifest.write_text(json.dumps(row))
    verify_export(tmp_path, m, data, [(0, 2)])
    for key in data:
        copy = {k: v.copy() for k, v in data.items()}
        copy[key].flat[0] += 1
        with pytest.raises(ValueError):
            verify_export(tmp_path, m, copy, [(0, 2)])
    with pytest.raises(ValueError, match="来源"):
        verify_export(tmp_path, dict(m, timing_origin="online"), data, [(0, 2)])
    for changed in [dict(row, source_uid=uid), dict(row, source_episode=3)]:
        manifest.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="来源"):
            verify_export(tmp_path, m, data, [(0, 2)])


@pytest.mark.parametrize("fault", ["source", "camera_state", "state", "same_frame_times",
                                    "observation_order", "execution_order", "frame_time", "control_overlap"])
def test_online_identity_and_timing(tmp_path, fault):
    from starVLA.simulation.data.provenance import action_id, verify_export

    m = dict(data_version=1, observation_source="online", timing_origin="online", env_id="Test",
             actual_control="joint", control_hz=10, physics_hz=100, alignment="latest")
    data = {"control_tick": np.array([0, 10, 20]), "observation.camera_tick": np.array([0, 0, 20]),
            "observation.state_tick": np.array([0, 10, 20]), "observation.frame_id": np.array([1, 1, 2]),
            "timing": np.array([[-.1, 0., .01, .04], [-.1, 0., .1, .12], [.15, .17, .2, .21]]),
            "action": np.zeros((3, 1)), "observation.state": np.arange(3)[:, None],
            "observation.current_state": np.arange(3)[:, None], "observation.camera_state": np.array([[0], [0], [2]])}
    uid = action_id("Test", 4, "joint", data["action"])
    path = tmp_path/"meta/replay.jsonl"
    path.parent.mkdir()
    row = dict(seed=4, action_uid=uid, export_uid=uid, source_uid=uid)
    path.write_text(json.dumps(row))
    verify_export(tmp_path, m, data, [(0, 3)])
    if fault == "source":
        path.write_text(json.dumps(dict(row, source_uid="f"*64)))
    elif fault == "camera_state":
        data["observation.camera_state"][1, 0] += 1
    elif fault == "state":
        data["observation.state"][1, 0] += 1
    elif fault == "same_frame_times":
        data["timing"][1, :2] -= .05
    elif fault == "observation_order":
        data["timing"][1, 2] = .005
    elif fault == "execution_order":
        data["timing"][1, 2:] = [.02, .03]
    elif fault == "frame_time":
        data["timing"][2, :2] = [-.2, -.1]
    else:
        data["timing"][1, 2] = .03
    with pytest.raises(ValueError):
        verify_export(tmp_path, m, data, [(0, 3)])


@pytest.mark.parametrize("alignment", ["latest", "aligned"])
@pytest.mark.parametrize("source", ["trace", "export"])
def test_delayed_boundary_matches_exposure_state(tmp_path, alignment, source):
    """第 10 个物理步曝光，第 20 步才看到图像。跨控制周期保留曝光时的状态。"""
    from starVLA.simulation.recorder import check_trace
    from starVLA.simulation.data.provenance import action_id, verify_export

    cfg = dict(data_version=1, observation_source="online", timing_origin="online", env_id="Test",
               actual_control="joint", control_hz=10, physics_hz=100, alignment=alignment)
    views = [dict(episode_id=3, frame_id=0, tick=0, captured=-.1, available=0.),
             dict(episode_id=3, frame_id=1, tick=10, captured=.09, available=.17)]
    now = np.arange(3)[:, None]
    camera = np.array([[0], [0], [1]])
    selected = now if alignment == "latest" else camera
    ticks = np.array([0, 10, 20] if alignment == "latest" else [0, 0, 10])
    actions = np.zeros((3, 1))
    if source == "trace":
        frames, trace = [], dict(camera=views, control=[])
        for i, view in enumerate([views[0], *views]):
            frames.append((dict(view, state=selected[i], current_state=now[i], camera_state=camera[i],
                                state_tick=ticks[i]), actions[i]))
            trace["control"].append(dict(episode_id=3, frame_id=view["frame_id"], frame_tick=view["tick"],
                                         step=i, state_tick=ticks[i], observed=.01+i/10, issued=.02+i/10,
                                         applied=.03+i/10, end=.1+i/10))
        def verify():
            check_trace(frames, trace, cfg)
    else:
        uid = action_id("Test", 4, "joint", actions)
        manifest = tmp_path/"meta/replay.jsonl"
        manifest.parent.mkdir()
        manifest.write_text(json.dumps(dict(seed=4, action_uid=uid, export_uid=uid, source_uid=uid)))
        cols = {"control_tick": np.array([0, 10, 20]), "observation.camera_tick": np.array([0, 0, 10]),
                "observation.state_tick": ticks, "observation.frame_id": np.array([0, 0, 1]),
                "timing": np.array([[-.1, 0., .01, .03], [-.1, 0., .11, .13], [.09, .17, .21, .23]]),
                "action": actions, "observation.state": selected,
                "observation.current_state": now, "observation.camera_state": camera}
        def verify():
            verify_export(tmp_path, cfg, cols, [(0, 3)])
    verify()
    camera[-1] = now[-1]
    with pytest.raises(ValueError, match="曝光"):
        verify()
    # 两个控制步之间拍摄时，没有同一物理步的控制观测可用于逐元素比对。
    camera[-1] = 5
    if alignment == "aligned":
        ticks[-1] = 15
    if source == "trace":
        views[-1].update(tick=15, captured=.14)
        frames[-1][0].update(views[-1], state_tick=ticks[-1])
        trace["control"][-1].update(frame_tick=15, state_tick=ticks[-1])
    else:
        cols["observation.camera_tick"][-1] = 15
        cols["timing"][-1, 0] = .14
    verify()


def test_diffusion_normalizer_restores_into_existing_parameters():
    """从 CPU 权重恢复已就位的归一化层。主模型和 EMA 都会走这条路径。"""
    import torch
    from starVLA.model.framework.VM4A.DiffusionPolicy import LinearNormalizer, SingleFieldLinearNormalizer

    saved = LinearNormalizer()
    saved["front"] = SingleFieldLinearNormalizer.create_identity()
    saved["action"] = SingleFieldLinearNormalizer.create_identity()
    target = LinearNormalizer()
    target.load_state_dict(saved.state_dict())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    target.to(device=device, dtype=torch.float64)
    original = dict(target.named_parameters())
    with torch.no_grad():
        saved.params_dict["front"]["scale"].fill_(2)
    target.load_state_dict(saved.state_dict(), strict=True)
    image = torch.ones((1, 3, 4, 4), device=device, dtype=torch.float64)
    output = target.normalize({"front": image})["front"]
    assert output.device == device and output.dtype == image.dtype
    torch.testing.assert_close(output, 2 * image)
    assert all(p is original[k] and not p.requires_grad for k, p in target.named_parameters())
    with pytest.raises(RuntimeError, match="Missing key"):
        target.load_state_dict({"params_dict.action.offset": torch.ones(1)}, strict=True)
    # 非严格的部分加载也不应删除其余相机或动作字段。
    target.load_state_dict({"params_dict.action.offset": torch.ones(1)}, strict=False)
    assert target.params_dict["action"]["offset"].item() == 1
    torch.testing.assert_close(target.normalize({"front": image})["front"], 2 * image)


def test_validation_publication_and_resume(tmp_path, monkeypatch):
    """在发布权重和指标之间中断，旧指针仍能读，续训只认已恢复的训练进度。"""
    import torch
    from starVLA.simulation.policy.checkpoint import (
        checkpoint_candidates, publish_validation, recover_validation,
    )

    def save(step, score):
        publish_validation(tmp_path, dict(step=step, val_l1=score), {"x": torch.tensor(step)})

    save(2, .2)
    save(3, .4)
    original = Path.replace

    def interrupt(path, dest):
        if dest.name == "validation.jsonl":
            raise InterruptedError
        return original(path, dest)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(InterruptedError):
            save(4, .1)
    _, files = checkpoint_candidates(tmp_path)
    assert list(files) == [2]
    assert torch.load(files[2], weights_only=True)["x"].item() == 2
    assert json.loads((tmp_path/"best_loss.json").read_text())["step"] == 2
    save(4, .1)
    (tmp_path/"best_loss.json").write_text("{")
    scores, files = checkpoint_candidates(tmp_path)
    assert list(files) == [4] and scores == {2: .2, 3: .4, 4: .1}
    recover_validation(tmp_path, 2)
    assert json.loads((tmp_path/"best_loss.json").read_text())["step"] == 2
    save(3, .15)
    scores, files = checkpoint_candidates(tmp_path)
    assert scores == {2: .2, 3: .15} and list(files) == [3]
    assert torch.load(files[3], weights_only=True)["x"].item() == 3


def test_unverified_best_cannot_replace_periodic_checkpoint(tmp_path):
    from starVLA.simulation.policy.checkpoint import checkpoint_candidates

    root = tmp_path/"checkpoints"
    marker = root/"steps_500_state"/"complete.json"
    marker.parent.mkdir(parents=True)
    weights = root/"steps_500_pytorch_model.pt"
    weights.write_bytes(b"500")
    marker.write_text(json.dumps(dict(step=500, model=weights.name)))
    (tmp_path/"validation.jsonl").write_text(json.dumps(dict(step=500, val_l1=.1)))
    (tmp_path/"best_loss.pt").write_bytes(b"1000")
    (tmp_path/"best_loss.json").write_text(json.dumps(dict(step=500, val_l1=.1)))
    assert checkpoint_candidates(tmp_path)[1] == {500: weights}
    (tmp_path/"best_loss.json").write_text("{")
    assert checkpoint_candidates(tmp_path)[1] == {500: weights}
    marker.write_text(json.dumps(dict(step=501, model=weights.name)))
    with pytest.raises(ValueError, match="断点"):
        checkpoint_candidates(tmp_path)
