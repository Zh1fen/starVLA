"""以工作树以外的插件检查注册、采集、回放和双进程渲染。"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from contextlib import closing
from functools import partial

import numpy as np
import pytest

from starVLA.simulation import maniskill as ms
from starVLA.simulation.maniskill.rendering import Replica
from starVLA.simulation.renderer import Camera

PHYSICS = pytest.mark.skipif(os.environ.get("STARVLA_TEST_PHYSICS") != "1", reason="需要物理与 Vulkan")
MODULE = "external_lab"
TASK = "StarVLA-Lab-v1"
ROBOT = "starvla_lab_arm"


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    path = tmp_path / f"{MODULE}.py"
    shutil.copyfile(Path(__file__).with_name("fixtures") / "maniskill_lab.py", path)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), os.getenv("PYTHONPATH", "")]))
    return path


def _cli(*args, check=True):
    proc = subprocess.run([sys.executable, "-Bu", "-m", "examples.simBenchmarks.ManiSkill.run", *args],
                          check=False, timeout=240, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT)
    if check:
        assert not proc.returncode, proc.stdout
    return proc


def test_external_registry_and_diagnostics(plugin):
    pytest.importorskip("mani_skill")
    with pytest.raises(ImportError, match="--module missing_starvla_plugin"):
        ms.load_registry(["missing_starvla_plugin"])
    with pytest.raises(ValueError, match="模块名"):
        ms.load_registry(["a/plugin.py"])
    index = ms.catalog([MODULE])
    assert index["tasks"][TASK]["module"] == index["robots"][ROBOT]["module"] == MODULE
    assert "lab_steps" in index["policies"] and "lab_episode" in index["solvers"]


@PHYSICS
def test_external_record_and_fresh_process_replay(plugin, tmp_path):
    from starVLA.simulation.maniskill.trajectory import Trajectories

    opts = ["--module", MODULE, "--env-id", TASK, "--robot", ROBOT, "--control", "pd_joint_pos",
            "--mode", "step", "--steps", "3", "--size", "96", "--no-video"]
    demo = tmp_path / "solver"
    online = tmp_path / "policy"
    replay = tmp_path / "replay"
    schedule = tmp_path/"schedule.yaml"
    schedule.write_text("stop_on_done: false\n")
    _cli(*opts, "--config", schedule, "--policy", "lab_steps", "--scheduler", f"{MODULE}:LabScheduler",
         "--collect", tmp_path/"online_dataset", "--instruction", "Keep the block still.", "--output", online)
    online_trace = json.loads((online / "episode_0000.json").read_text())
    assert [r["source"] for r in online_trace["control"]] == [0, 0, 2]
    assert [r["action_index"] for r in online_trace["control"]] == [0, 0, 0]
    assert online_trace["stats"]["scheduler"] == "LabScheduler"
    assert online_trace["stats"]["source_type"] == Trajectories(online).source_type == "plugin"
    assert "scheduler" not in Trajectories(online).settings()
    for settings in (json.loads((online/"config.json").read_text()), Trajectories(online).recorded,
                     json.loads((tmp_path/"online_dataset/meta/starvla.json").read_text())):
        assert settings["action_spec"] == online_trace["stats"]["action_spec"]
        assert (settings["horizon"], settings["action_hz"], settings["control_hz"]) == (5, 10, 20)
    assert json.loads((tmp_path/"online_dataset/meta/info.json").read_text())["fps"] == 20
    _cli(*opts, "--policy", "lab_episode", "--record", "--output", demo)
    assert json.loads((online / "results.json").read_text())["verified"] == 1
    assert json.loads((demo / "record.json").read_text())["saved"] == 1
    assert "modules" not in Trajectories(demo).settings()
    # 插件在搜索路径中，但回放进程必须由用户明确授权导入。
    bad = _cli("--replay", demo, "--no-video", "--output", tmp_path / "unauthorized", check=False)
    assert bad.returncode and "未注册任务" in bad.stdout and TASK in bad.stdout, bad.stdout
    views = tmp_path / "replay.yaml"
    views.write_text("cameras: {outside: base_camera}\n")
    _cli("--replay", demo, "--module", MODULE, "--config", views, "--no-video", "--output", replay,
         "--collect", tmp_path / "dataset", "--instruction", "Hold the cube in place.")
    assert json.loads((replay / "results.json").read_text())["verified"] == 1
    meta = json.loads((tmp_path / "dataset/meta/info.json").read_text())
    assert meta["total_frames"] == 3 and meta["total_episodes"] == 1
    assert [k for k in meta["features"] if k.startswith("observation.images.")] == ["observation.images.outside"]
    assert json.loads((replay / "config.json").read_text())["cameras"] == {"outside": "base_camera"}


def _mask(rgb, channel):
    x = rgb.astype(np.int16)
    background = np.max(np.delete(x, channel, axis=-1), axis=-1)
    # 木纹也偏红。只选高饱和度且亮度足够的目标。
    return (x[..., channel] > 2 * background) & (x[..., channel] - background > 55)


def _centroid(mask):
    return np.column_stack(np.where(mask)).mean(axis=0)


@PHYSICS
def test_rendered_scene_matches_physics_at_exposure(plugin, tmp_path, monkeypatch):
    """额外的主进程参考渲染只用于离线验收，不参与实时性能统计。"""
    import sapien
    from mani_skill.utils.sapien_utils import look_at
    from examples.simBenchmarks.ManiSkill import tasks
    from examples.simBenchmarks.ManiSkill.configs import resolve_config
    from PIL import Image
    from starVLA.simulation.runtime import Clock

    cfg = resolve_config(dict(env_id=TASK, robot=ROBOT, modules=[MODULE], steps=8,
                              cameras={"outside": "base_camera", "tool": "hand_camera"},
                              control="pd_joint_pos", size=224, mode="step",
                              env_kwargs={"objective": "lift"}), {})
    with closing(tasks.make(cfg, camera=True)) as env:
        ms.configure(env, cfg)
        adapter = ms.Environment(env, cfg)
        frames, rows = {}, []

        def reference():
            obs = env._get_obs_sensor_data()
            return np.stack([obs[key]["rgb"][0].cpu().numpy() for key in cfg["cameras"].values()])

        outside = None

        def lens(eye):
            nonlocal outside
            pose = look_at(eye, [0., 0., .04]).sp
            outside = pose.to_transformation_matrix()
            env.scene.sensors["base_camera"].camera.set_local_pose(pose)

        def project(xyz):
            # 从已下发的相机位姿和主场景物体中心独立计算投影。SAPIEN 的 x 为前方。
            intrinsics = env.scene.sensors["base_camera"].camera.get_intrinsic_matrix()[0].cpu().numpy()
            x, y, z, _ = np.linalg.solve(outside, np.r_[xyz, 1.])
            u, v, _ = intrinsics @ np.array([-y/x, -z/x, 1.])
            return np.array([v, u])

        def compare(name, tick, reset=None, channel=0, *, scheduled=False):
            if scheduled:
                obs = camera.receive(True)
            elif reset is not None:
                obs = camera.reset(adapter, reset)
            else:
                camera.capture(tick)
                obs = camera.receive(True)
            ref, actual = reference(), np.stack(obs["image"])
            frames[name] = ref[0]
            Image.fromarray(np.concatenate([*ref, *actual], axis=1)).save(tmp_path / f"{name}.png")
            assert obs["tick"] == tick
            masks = [_mask(img[0], channel) for img in (ref, actual)]
            i, u = np.logical_and(*masks).sum(), np.logical_or(*masks).sum()
            shift = projection_error = 0.
            if name != "blocked":
                assert min(x.sum() for x in masks) > 12, (name, [x.sum() for x in masks])
                shift = float(np.linalg.norm(_centroid(masks[0]) - _centroid(masks[1])))
                center = project(env.cube.pose.sp.p)
                projection_error = max(float(np.linalg.norm(_centroid(x)-center)) for x in masks)
            error = float(np.abs(ref.astype(float) - actual).mean(axis=(1, 2, 3)).max())
            row = dict(scene=name, tick=tick, max_view_mae=error, target_pixels=int(masks[0].sum()),
                       iou=float(i/u) if u else 1., shift_px=shift, projection_px=projection_error)
            rows.append(row)
            print("RENDER", json.dumps(row), flush=True)
            assert error <= max(.5, noise + .25), row
            if name != "blocked":
                assert row["iou"] >= .97 and shift <= 1. and projection_error <= 2., row
            else:
                assert max(x.sum() for x in masks) < 5, row

        with closing(Camera(partial(Replica, tasks.make), cfg)) as camera:
            adapter.reset(42)
            eye = [.60, 0., .32]
            lens(eye)
            noise = float(np.abs(reference().astype(float)-reference()).mean(axis=(1, 2, 3)).max())
            assert noise <= .5
            print("STATIC_NOISE", noise, flush=True)
            compare("start", 0, dict(seed=42))
            env.cube.set_pose(sapien.Pose([0., .08, .02]))
            # 真实控制器执行一个控制周期，同时更新关节与刚体。
            command = adapter.action_layout()["neutral"].copy()
            command[0] += .1
            dt = cfg["physics_hz"] // cfg["control_hz"]
            clock = Clock(cfg, camera.capture, camera.receive)
            after = env._after_control_step

            def recolor():
                after()
                if clock.ticks == 2 * dt:
                    env.paint([.01, .01, .95, 1.])

            # 不手工补拍。第二个控制周期只在任务的末回调里变色。
            with monkeypatch.context() as patch:
                patch.setattr(env, "_after_control_step", recolor)
                with adapter.bind(clock, None):
                    adapter.step(command)
                    compare("moved", dt, scheduled=True)
                    adapter.step(command)
                    compare("blue", 2*dt, channel=2, scheduled=True)
            assert [row["tick"] for row in camera.events] == [0, dt, 2*dt]
            env.blocker.set_pose(sapien.Pose((np.asarray(eye) + env.cube.pose.sp.p) / 2))
            compare("blocked", 2*dt, channel=2)
            env.blocker.set_pose(sapien.Pose([.3, .8, .2]))
            lens([.45, .35, .3])
            compare("camera", 2*dt, channel=2)
            # 主场景主动重建并加入新物体。副本必须重建、刷新相机句柄。
            adapter.reset(42, dict(reconfigure=True, version=1))
            lens(eye)
            compare("rebuilt", 0)
            adapter.reset(43, dict(reconfigure=True, version=0))
            lens(eye)
            compare("next_episode", 0, dict(seed=43, options=dict(reconfigure=True, version=0)))
            assert camera.latest["episode_id"] == 1 and camera.dropped == 0
        red = lambda key: _mask(frames[key], 0)
        assert np.linalg.norm(_centroid(red("moved"))-_centroid(red("start"))) > 8
        assert red("blue").sum() < 5
        assert np.abs(frames["camera"].astype(float)-frames["blue"]).mean() > 2.
        assert _mask(frames["rebuilt"], 1).sum() > 15
        assert _mask(frames["next_episode"], 1).sum() < 5
        (tmp_path / "render.json").write_text(json.dumps(rows, indent=2))


@PHYSICS
@pytest.mark.parametrize("stop,expected_steps", [(True, 2), (False, 4)])
def test_real_native_horizon_and_fixed_budget(stop, expected_steps):
    """用 Gym 覆盖真实 PickCube 时限，验证原生截断与显式固定预算可同时追溯。"""
    from examples.simBenchmarks.ManiSkill import tasks
    from examples.simBenchmarks.ManiSkill.configs import resolve_config
    from starVLA.simulation.evaluator import run_episode

    cfg = resolve_config(dict(env_id="PickCube-v1", size=64, steps=4, mode="step", stop_on_done=stop,
                              control="pd_joint_pos", env_kwargs=dict(max_episode_steps=2)), {})
    with closing(tasks.make(cfg)) as raw:
        ms.configure(raw, cfg)
        env = ms.Environment(raw, cfg)
        env.reset(71)
        with closing(Camera(partial(Replica, tasks.make), cfg)) as camera:
            stats, trace, _ = run_episode(env, camera, cfg, ms.controller_for(raw, cfg, 71), 71)
        assert not stats["success"] and stats["truncated"] and not stats["terminated"]
        assert stats["steps"] == expected_steps and stats["step_budget"] == 4
        assert [r["truncated"] for r in trace["control"]] == [False]+[True]*(expected_steps-1)
