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
