"""跨格式轨迹契约与官方接入。小型伪数据测试无需图形环境，物理测试单独开启。"""
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from examples.simBenchmarks.ManiSkill import run
from starVLA.simulation import maniskill as ms
from starVLA.simulation.recorder import output_dataset
from starVLA.simulation.maniskill.trajectory import Episode, Trajectories

gym = pytest.importorskip("gymnasium")
h5py = pytest.importorskip("h5py")
pytest.importorskip("mani_skill")


def sample(folder, actions=None):
    path = folder / "trajectory.h5"
    env = dict(env_id="PickCube-v1", env_kwargs=dict(obs_mode="none", shader_dir="default", sim_backend="auto",
               render_backend="sapien_cuda:7", control_mode="pd_joint_pos", robot_uids="panda"))
    episodes = []
    with h5py.File(path, "w") as data:
        for i in (0, 2):
            row = dict(episode_seed=i + 70, episode_id=i, control_mode="pd_joint_pos", elapsed_steps=3,
                       reset_kwargs=dict(options=dict(reconfigure=True), seed=[i + 70]), success=True)
            episodes.append(row)
            data[f"traj_{i}/actions"] = np.zeros((3, 2), np.float32) if actions is None else actions
    path.with_suffix(".json").write_text(json.dumps(dict(env_info=env, episodes=episodes)))
    return path


def env_stub():
    return SimpleNamespace(agent=SimpleNamespace(control_mode="pd_joint_pos"),
                           single_action_space=gym.spaces.Box(-1., 1., (2,)))


def test_read_standard_manifest_without_sidecar(tmp_path):
    path = sample(tmp_path)
    before = path.with_suffix(".json").read_bytes()
    for source in (path, path.with_suffix(".json"), tmp_path):
        archive = Trajectories(source, start=1, count=1)
        cfg = archive.settings()
        assert cfg["env_id"] == "PickCube-v1" and cfg["robot"] == "panda"
        assert cfg["seed"] == 72 and cfg["control"] == "pd_joint_pos"
        assert cfg["env_kwargs"] == {} and "render_device" not in cfg and cfg["episodes"] == 1
        with archive.open() as raw:
            ep = archive.read(raw, archive.rows[0], env_stub())
            assert ep.options == {"reconfigure": True} and ep.seed == 72
            assert ep.actions.shape == (3, 2)
            assert ep.controller(4)({"step": 2}).shape == (4, 2)
    assert path.with_suffix(".json").read_bytes() == before


@pytest.mark.parametrize("start,count", [(-1, 1), (1, 2), (0, 0), (2, None)])
def test_invalid_slice_is_not_silently_shortened(tmp_path, start, count):
    with pytest.raises(ValueError, match="超出范围"):
        Trajectories(sample(tmp_path), start, count)


@pytest.mark.parametrize("actions", [np.ones((3, 3)), np.zeros((2, 2)), np.full((3, 2), np.nan),
                                     np.full((3, 2), 2.)])
def test_bad_action_cannot_be_silently_clipped(tmp_path, actions):
    archive = Trajectories(sample(tmp_path, actions))
    with archive.open() as raw, pytest.raises(ValueError, match="动作"):
        archive.read(raw, archive.rows[0], env_stub())


def test_manifest_failure_and_controller_conflicts(tmp_path):
    path = sample(tmp_path)
    archive = Trajectories(path)
    with archive.open() as raw:
        with pytest.raises(ValueError, match="标记为失败"):
            archive.read(raw, dict(archive.rows[0], success=False), env_stub(), require_success=True)
        with pytest.raises(ValueError, match="控制器"):
            archive.read(raw, dict(archive.rows[0], control_mode="pd_ee_delta_pose"), env_stub())
    meta = json.loads(path.with_suffix(".json").read_text())
    meta["episodes"][0]["reset_kwargs"]["seed"] = 7
    path.with_suffix(".json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="episode_seed"):
        Trajectories(path)


def test_dictionary_actions_follow_gym_order(tmp_path):
    path = sample(tmp_path)
    env = env_stub()
    env.single_action_space = gym.spaces.Dict({"arm_b": gym.spaces.Box(-1., 1., (2,)),
                                               "arm_a": gym.spaces.Box(-1., 1., (1,))})
    with h5py.File(path, "a") as data:
        del data["traj_0/actions"]
        data["traj_0/actions/arm_b"] = np.zeros((3, 2))
        data["traj_0/actions/arm_a"] = np.ones((3, 1))
    archive = Trajectories(path)
    with archive.open() as raw:
        actual = archive.read(raw, archive.rows[0], env).actions
        np.testing.assert_array_equal(actual, np.tile([1., 0., 0.], (3, 1)))


def test_npz_keeps_initial_and_does_not_load_modules(tmp_path):
    path = tmp_path / "episode_0000.npz"
    cfg = dict(env_id="Test-v1", modules=["untrusted"], policy="untrusted:factory", reset_options=dict(version=2))
    np.savez(path, initial=np.ones((1, 3)), actions=np.zeros((2, 2)), seed=7, settings=json.dumps(cfg))
    archive = Trajectories(path)
    assert archive.settings()["policy"] == "replay" and "modules" not in archive.settings()
    with archive.open() as data:
        ep = archive.read(data, archive.rows[0], env_stub())
        assert ep.options == {"version": 2}
        np.testing.assert_array_equal(ep.initial, np.ones((1, 3)))


def test_incomplete_dataset_is_never_published(tmp_path):
    dest = tmp_path / "data"
    with pytest.raises(RuntimeError, match="interrupted"):
        with output_dataset(dest) as staging:
            staging.mkdir()
            raise RuntimeError("interrupted")
    assert not dest.exists() and not list(tmp_path.iterdir())
    dest.mkdir()
    with pytest.raises(FileExistsError), output_dataset(dest):
        pytest.fail("不允许覆盖")


def test_solver_and_controller_names_are_distinct(monkeypatch):
    monkeypatch.setattr(ms.registry, "_SOLVERS", {})
    monkeypatch.setattr(ms.registry, "_POLICIES", {})

    @ms.register_solver("new_demo")
    def builder(env, cfg):
        return (env, cfg)

    assert ms.solver("new_demo") is builder
    with pytest.raises(ValueError, match="已注册"):
        ms.register_policy("new_demo")(builder)
    with pytest.raises(ValueError, match="保留"):
        ms.register_solver("replay")


def test_teleop_stream_validates_before_step(tmp_path):
    from examples.simBenchmarks.ManiSkill.experts.teleop import Teleoperation

    env = env_stub()
    actions = []

    def step(action):
        actions.append(action)
        return (None, None, None, None, {"success": np.array(True)})

    rec = SimpleNamespace(reset=lambda **kw: None, step=step, unwrapped=env)
    file = tmp_path / "input.jsonl"
    file.write_text("[0, 0.5]\nrestart\n[0.4, 0.2]\n\n[2, 7]\n")
    demo = Teleoperation(env, dict(steps=2, teleop_input=str(file)))
    try:
        assert demo(rec, 1)["restart"]
        assert demo(rec, 1)["ok"]
        with pytest.raises(ValueError, match="动作"):
            demo(rec, 2)
        assert len(actions) == 2
    finally:
        demo.close()


def test_replay_checks_reference_before_writing():
    env = env_stub()
    env.agent.robot = SimpleNamespace(get_qpos=lambda: SimpleNamespace(shape=(1, 2)))
    states = np.zeros((3, 2), np.float32)
    actions = np.zeros((2, 2), np.float32)
    ep = Episode(10, actions, qpos=states.copy())
    frames = [(dict(current_state=x), a) for x, a in zip(states[:2], actions, strict=True)]
    from unittest.mock import patch
    with patch.object(ms, "state", return_value=states[-1]):
        assert ep.check(env, frames, {"qdim": 2})["joint_max_error"] == 0
        ep.qpos[1, 0] = .1
        with pytest.raises(ValueError, match="关节位置"):
            ep.check(env, frames, {"qdim": 2})


@pytest.mark.parametrize("args", [
    ["--collect", "dummy", "--policy", "random"],
    ["--checkpoint", "weights.pt", "--policy", "pick", "--record"],
    ["--policy", "feedback", "--record", "--per-cell", "2", "--episodes", "2"],
    ["--policy", "teleop", "--record", "--teleop-port", "0", "--teleop-input", "-"],
    ["--replay", "missing.h5", "--record"], ["--replay-engine", "maniskill"],
    ["--target-control", "pd_joint_pos"], ["--dataset-format", "maniskill"],
])
def test_invalid_requests_do_not_create_output(tmp_path, args):
    out = tmp_path / "run"
    with pytest.raises(SystemExit):
        run.main(["--output", str(out), *args])
    assert not out.exists()


@pytest.mark.skipif(os.getenv("STARVLA_TEST_PHYSICS") != "1", reason="需要仿真机和 Vulkan")
def test_standard_pickcube_no_sidecar_roundtrip(tmp_path):
    """录制短动作检查非托盘任务。回放失败示范可用来诊断，不得进入训练集。"""
    from mani_skill.utils.wrappers.record import RecordEpisode

    from examples.simBenchmarks.ManiSkill import tasks

    cfg = run.resolve_config({"env_id": "PickCube-v1", "control": "pd_joint_pos"}, {})
    env = tasks.make(cfg)
    ms.configure(env, cfg)
    source = tmp_path / "origin"
    rec = RecordEpisode(env, output_dir=source, save_on_reset=False, trajectory_name="trajectory",
                        save_video=False, record_reward=False)
    try:
        rec.reset(seed=25)
        for _ in range(3):
            rec.step(ms.action_layout(env, cfg)["neutral"])
        rec.flush_trajectory()
    finally:
        rec.close()
    archive = Trajectories(source)
    assert not (source / "record.json").exists()
    run.main(["--replay", str(source), "--no-video", "--output", str(tmp_path / "test")])
    result = json.loads((tmp_path / "test/results.json").read_text())
    assert result["completed"] == 1 and result["episodes"][0]["joint_max_error"] == 0.
    with archive.open() as data, pytest.raises(ValueError, match="标记为失败"):
        archive.read(data, archive.rows[0], env_stub(), require_success=True)


def test_replay_preserves_ids_drops_runtime_inputs(tmp_path):
    path = sample(tmp_path)
    cfg = dict(env_id="PickCube-v1", policy="teleop", teleop_port=18766, teleop_input="old.jsonl",
               attempts=20, per_cell=1, modules=["custom_task"], render_device="cuda:6", fixed_steps=True)
    sidecar = tmp_path / "record.json"
    sidecar.write_text(json.dumps(dict(cfg=cfg, source_ids=[18, 27])))
    source = Trajectories(path, start=1)
    assert source.source_ids[2] == 27
    assert source.settings()["policy"] == "replay"
    assert not (set(source.settings()) & (set(cfg) - {"env_id", "policy"}))
    for bad in ([18], [27, 27], [7, -1]):
        sidecar.write_text(json.dumps(dict(cfg=cfg, source_ids=bad)))
        with pytest.raises(ValueError, match="回合映射"):
            Trajectories(path)


def test_native_defaults_and_reset_seed_fallback(tmp_path):
    path = sample(tmp_path)
    manifest = json.loads(path.with_suffix(".json").read_text())
    manifest["episodes"][0].pop("episode_seed")
    manifest["env_info"]["env_kwargs"]["sim_config"] = dict(control_freq=30)
    path.with_suffix(".json").write_text(json.dumps(manifest))
    cfg = Trajectories(path).settings()
    assert cfg["seed"] == 70 and cfg["control_hz"] == 30
    assert cfg["native_rates"] == ["physics_hz"]
    assert "physics_hz" not in cfg


def test_multiarm_flatten_follows_environment_order():
    from collections import OrderedDict

    from starVLA.simulation.maniskill.trajectory import _actions

    space = gym.spaces.Dict(OrderedDict([("right", gym.spaces.Box(-1, 1, shape=(1,))),
                                         ("left", gym.spaces.Box(-1, 1, shape=(2,)))]))
    raw = dict(left=[[0, 1], [1, 0]], right=[[-1], [0]])
    np.testing.assert_array_equal(_actions(raw, space, 2), [[-1, 0, 1], [0, 1, 0]])
    with pytest.raises(ValueError, match="多臂"):
        _actions(dict(left=raw["left"]), space, 2)


def test_web_rejects_stale_frame_and_early_save():
    from examples.simBenchmarks.ManiSkill.experts.teleop import _Web

    web = _Web.__new__(_Web)
    web.revision, web.steps, web.saved = 3, 1, 0
    web.cfg = dict(episodes=1, steps=2)
    web.success = False
    with pytest.raises(ValueError, match="画面"):
        web.command(dict(op="step", revision=2))
    with pytest.raises(ValueError, match="步数"):
        web.command(dict(op="step", revision=3, repeat=2))
    with pytest.raises(ValueError, match="尚未成功"):
        web.command(dict(op="save", revision=3))
    assert web.saved == 0 and web.steps == 1
    web.success = True
    assert web.command(dict(op="save", revision=3)) == dict(done=True, saved=1)
    assert web.result["ok"]


@pytest.mark.skipif(os.getenv("STARVLA_TEST_PLANNER") != "1", reason="需要独立 MPLib 环境和 Vulkan")
def test_official_motionplan_replay_and_dataset(tmp_path):
    """真实调用 MP_SOLUTIONS、replay_cpu_sim 和 convert_to_lerobot。"""
    out, ds = tmp_path / "motion", tmp_path / "dataset"
    run.main(["--policy", "motionplanning", "--env-id", "PickCube-v1", "--episodes", "2",
              "--instruction", "Pick up the cube.", "--seed", "5", "--size", "96",
              "--dataset-format", "maniskill", "--collect", str(ds), "--output", str(out), "--no-video"])
    raw, replay = Trajectories(out), Trajectories(out / "replayed")
    info = json.loads((ds / "meta/info.json").read_text())
    actual = [json.loads(line) for line in (ds / "meta/replay.jsonl").read_text().splitlines()]
    assert len(raw.rows) == len(replay.rows) == info["total_episodes"] == len(actual) == 2
    assert info["total_frames"] == sum(row["elapsed_steps"] for row in raw.rows)
    from omegaconf import OmegaConf
    from examples.simBenchmarks.ManiSkill.train import CONFIG_DIR, Demonstrations
    cfg = OmegaConf.load(CONFIG_DIR / "act.yaml")
    dataset = Demonstrations(ds, cfg)
    assert len(dataset) == info["total_frames"]
    assert dataset[dataset.val[0]]["action"].shape == (24, 8)
    assert cfg.framework.state_dim == 9
    assert [r["seed"] for r in actual] == [r["episode_seed"] for r in raw.rows]
    assert [r["source_episode"] for r in actual] == [0, 1]
    with raw.open() as inputs, replay.open() as outputs:
        for i in (0, 1):
            g = outputs[f"traj_{i}"]
            np.testing.assert_array_equal(g["actions"][:], inputs[f"traj_{i}/actions"][:])
            assert g["success"][-1]
            assert len(g["obs/agent/qpos"]) == len(g["actions"]) + 1


@pytest.mark.skipif(os.getenv("STARVLA_TEST_PHYSICS") != "1", reason="需要仿真机和 Vulkan")
def test_dual_arm_actions_roundtrip(tmp_path):
    """两个手臂同型号，在第一条机械臂施加动作，检查动作排序和完整的两臂参考状态。"""
    from examples.simBenchmarks.ManiSkill import tasks
    from starVLA.simulation.maniskill.trajectory import native_recorder

    cfg = run.resolve_config(dict(env_id="TwoRobotStackCube-v1", size=96), {})
    env = tasks.make(cfg)
    ms.configure(env, cfg)
    env.reset(seed=107)
    env.starvla_fixed_horizon = True
    ms.step(env, ms.action_layout(env, cfg)["neutral"], dict(cfg, stop_on_done=False))
    assert env.elapsed_steps.item() == 1
    source = tmp_path / "dual"
    rec = native_recorder(env, source)
    actions = []
    try:
        rec.reset(seed=107)
        for k in range(6):
            action = ms.action_layout(env, cfg)["neutral"].copy()
            action[0] += .04 if k < 3 else -.04
            actions.append(action)
            rec.step(gym.spaces.unflatten(env.single_action_space, action))
        rec.flush_trajectory()
    finally:
        rec.close()
    archive = Trajectories(source)
    with archive.open() as data:
        np.testing.assert_array_equal(data["traj_0/actions"][:], actions)
    out = tmp_path / "replay"
    run.main(["--replay", str(source), "--no-video", "--size", "96", "--output", str(out)])
    stats = json.loads((out / "results.json").read_text())["episodes"][0]
    assert stats["steps"] == 6 and stats["joint_max_error"] < 1e-5 and stats["actor_max_error_m"] < 1e-5


def test_merge_native_reindexes_and_preserves_sources(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    source = sample(first)
    other = sample(second, actions=np.ones((3, 2), np.float32))
    before = other.with_suffix(".json").read_bytes()
    out = tmp_path / "merged"
    run.main(["--merge", str(first), str(other), "--output", str(out)])
    assert other.with_suffix(".json").read_bytes() == before
    joined = Trajectories(out)
    origins = [json.loads(line) for line in (out / "sources.jsonl").read_text().splitlines()]
    assert [row["episode_id"] for row in joined.rows] == [0, 1, 2, 3]
    assert [row["episode"] for row in origins] == [0, 2, 0, 2]
    assert [row["path"] for row in origins] == [str(source)] * 2 + [str(other)] * 2
    with joined.open() as data:
        np.testing.assert_array_equal(data["traj_1/actions"][:], 0)
        np.testing.assert_array_equal(data["traj_2/actions"][:], 1)


def test_merge_rejects_duplicates_and_conflicting_configuration(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    a, b = sample(first), sample(second)
    out = tmp_path / "merged"
    with pytest.raises(ValueError, match="重复合并"):
        run.merge_native([a, first], out)
    with h5py.File(b, "a") as data:
        data["traj_2/actions"][0, 0] = np.nan
    with pytest.raises(ValueError, match="取值"):
        run.merge_native([a, b], out)
    manifest = json.loads(b.with_suffix(".json").read_text())
    manifest["episodes"][1]["control_mode"] = "pd_ee_delta_pose"
    b.with_suffix(".json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="控制器"):
        run.merge_native([a, b], out)
    with pytest.raises(SystemExit):
        run.main(["--merge", str(first), str(second), "--output", str(out), "--record"])
    assert not out.exists()


def test_checkpoint_recording_overrides_yaml_expert(tmp_path):
    parser = run.build_parser()
    args = parser.parse_args(["--checkpoint", "weights.pt", "--collect", str(tmp_path / "data")])
    cfg, source, solver = run.prepare(args, parser, {"policy": "feedback"})
    assert cfg["policy"] == "checkpoint" and cfg["checkpoint"] == "weights.pt"
    assert solver is None and source is None


def test_checkpoint_selection_overrides_yaml_expert():
    parser = run.build_parser()
    args = parser.parse_args(["--select-from", "experiment"])
    cfg, source, solver = run.prepare(args, parser, {"policy": "feedback", "checkpoint": "stale.pt"})
    assert cfg["policy"] == "checkpoint" and cfg["select_from"] == "experiment"
    assert "checkpoint" not in cfg and solver is None and source is None


@pytest.mark.parametrize("record", [False, True])
@pytest.mark.parametrize("fault", ["none", "ik", "early_ik", "joint", "actor"])
def test_verify_terminal_state_and_ik(monkeypatch, record, fault):
    """任务成功也不能掩盖末步拒绝、手臂偏离或物体滑移。"""
    import torch
    from starVLA.simulation.maniskill import trajectory
    from starVLA.simulation.robot.action import describe
    from starVLA.simulation.robot.embodiment import embodiment

    robot = embodiment("panda_wristcam")
    mode = "pd_ee_delta_pose"
    cfg = dict(actual_control=mode, qdim=9, control_hz=50, ik_guard_version=1,
               robot_spec=describe(robot, mode, 50, [0, 0, 0, 1, 0, 0, 0]))
    solver = SimpleNamespace(compute_ik=lambda: None)

    class Env:
        agent = SimpleNamespace(controller=SimpleNamespace(controllers={"arm": SimpleNamespace(kinematics=solver)}))
        single_action_space = gym.spaces.Box(-1., 1., (7,))

        def reset(self, seed):
            self.q = np.zeros(9)
            self.steps = 0
            self.cube = torch.zeros((1, 13))

        def get_state(self):
            return torch.tensor(self.q)

        def get_state_dict(self):
            return {"actors": {"cube": self.cube}}

        def step(self, action):
            self.steps += 1
            if (fault == "ik" and self.steps == 2) or (fault == "early_ik" and self.steps == 1):
                solver.compute_ik()
            if fault == "joint" and self.steps == 2:
                self.q[0] += .01
            if fault == "actor" and self.steps == 2:
                self.cube[0, 0] += .01
            return None, None, np.array(False), np.array(False), dict(success=np.array(True))

    env = Env()
    env.reset(0)
    monkeypatch.setattr(ms, "check_base", lambda *_: None)
    monkeypatch.setattr(ms, "state", lambda env: env.q)
    frames = [(dict(current_state=env.q.copy()), np.zeros(7)) for _ in range(2)]
    result = trajectory.verify(env, 0, env.q.copy(), frames, cfg, recording=env if record else None)
    assert result["replay_success"] is (fault == "none")
    assert result["replay_arm_rejections"] == int(fault in ("early_ik", "ik"))
    assert result["replay_joint_max_error"] == pytest.approx(.01 if fault == "joint" else 0.)
    assert result["replay_actor_max_error_m"] == pytest.approx(.01 if fault == "actor" else 0.)


@pytest.mark.parametrize("fault", ["none", "ik", "action", "controller"])
def test_official_same_control_is_guarded_and_atomic(tmp_path, monkeypatch, fault):
    import torch
    from starVLA.simulation.maniskill import trajectory
    from starVLA.simulation.robot.action import describe
    from starVLA.simulation.robot.embodiment import embodiment

    mode = "pd_ee_delta_pose"
    path = sample(tmp_path, np.zeros((3, 7), np.float32))
    manifest = path.with_suffix(".json")
    manifest.write_text(manifest.read_text().replace("pd_joint_pos", mode))
    archive = Trajectories(path)
    spec = describe(embodiment("panda_wristcam"), mode, 50, [0, 0, 0, 1, 0, 0, 0])
    cfg = dict(archive.settings(), actual_control=mode, ik_guard_version=1, robot_spec=spec)
    out = tmp_path / "replayed"

    class Solver:
        def compute_ik(self):
            return None

    def make(cfg, camera=False):
        env = env_stub()
        env.agent.control_mode = mode
        def reset(seed, options):
            assert options["reconfigure"]
            env.solver = Solver()
            solvers.append(env.solver)
            env.agent.controller = SimpleNamespace(controllers={"arm": SimpleNamespace(kinematics=env.solver)})
            env.seed = seed

        def step(action):
            if fault == "ik" and env.seed == 72:
                env.solver.compute_ik()
            return None, None, False, False, {"success": True}

        env.agent.robot = SimpleNamespace(pose=SimpleNamespace(raw_pose=torch.tensor([0., 0, 0, 1, 0, 0, 0])))
        env.single_action_space = gym.spaces.Box(-1., 1., (7,))
        env.reset, env.step = reset, step
        env.close = env.flush_trajectory = lambda: None
        env.reset(0, {"reconfigure": True})
        return env

    def record(env, folder, *_):
        folder.mkdir(exist_ok=True)
        fake = sample(folder, np.full((3, 7), .1 if fault == "action" else 0., np.float32)).with_suffix(".json")
        if fault != "controller":
            fake.write_text(fake.read_text().replace("pd_joint_pos", mode))
        return env

    # 使用 ManiSkill 官方循环本身，包括它在每回合开始时调用的 reset。
    solvers = []
    monkeypatch.setattr(ms, "configure", lambda *_: None)
    monkeypatch.setattr(trajectory, "native_recorder", record)
    if fault == "none":
        out.mkdir()  # 旧的 Phase 1 复录脚本会预建空目录。
        result, target = trajectory.replay_official(archive, cfg, make, out, target_control=mode)
        assert result.recorded["ik_guard_version"] == target["ik_guard_version"] == 1
        with pytest.raises(FileExistsError):
            trajectory.replay_official(archive, cfg, make, out, target_control=mode)
    else:
        message = "控制器不符" if fault == "controller" else "拒绝|官方回放动作"
        with pytest.raises((ValueError, RuntimeError), match=message):
            trajectory.replay_official(archive, cfg, make, out, target_control=mode)
        assert not out.exists()
    assert len(solvers) == 3 and all("compute_ik" not in vars(item) for item in solvers)


@pytest.mark.parametrize("option", ["--checkpoint", "--select-from"])
@pytest.mark.parametrize("setting", [dict(per_cell=4), dict(attempts=500), dict(teleop_port=0),
                                     dict(teleop_input="input.jsonl")])
def test_checkpoint_drops_inherited_expert_options_but_rejects_explicit(option, setting):
    parser = run.build_parser()
    raw = dict(policy="teleop" if next(iter(setting)).startswith("teleop") else "feedback", **setting)
    argv = [option, "experiment"]
    cfg, _, solver = run.prepare(parser.parse_args(argv), parser, raw)
    assert solver is None and not setting.keys() & cfg.keys()
    key, value = next(iter(setting.items()))
    with pytest.raises(SystemExit):
        run.prepare(parser.parse_args(argv + ["--"+key.replace("_", "-"), str(value)]), parser, raw)
    with pytest.raises(SystemExit):
        run.prepare(parser.parse_args(argv + ["--policy", "hold"]), parser, raw)


def test_merged_copy_nested_source_and_tamper(tmp_path):
    import shutil

    for i, tag in enumerate(("a", "b", "c")):
        folder = tmp_path/tag
        folder.mkdir()
        sample(folder, np.full((3, 2), .1*i, np.float32))
    shutil.copytree(tmp_path/"a", tmp_path/"copy")
    with pytest.raises(ValueError, match="重复"):
        run.merge_native([tmp_path/"a", tmp_path/"copy"], tmp_path/"bad")
    assert not (tmp_path/"bad").exists()
    merged, nested = tmp_path/"ab", tmp_path/"abc"
    run.merge_native([tmp_path/"a", tmp_path/"b"], merged)
    run.merge_native([merged, tmp_path/"c"], nested)
    first, second = Trajectories(merged), Trajectories(nested, start=2, count=2)
    assert first.origins[3]["source_uid"] == second.origins[3]["source_uid"]
    assert second.origins[3]["source_path"] == str(tmp_path/"b/trajectory.h5")
    assert second.origins[3]["source_episode"] == 2
    with pytest.raises(ValueError, match="重复"):
        run.merge_native([merged, tmp_path/"a"], tmp_path/"bad")
    with h5py.File(nested/"trajectory.h5", "a") as h5:
        h5["traj_3/actions"][0] = .4
    with second.open() as raw, pytest.raises(ValueError, match="来源清单"):
        second.read(raw, second.rows[1], env_stub())
    with h5py.File(tmp_path/"c/trajectory.h5", "a") as h5:
        h5["traj_0/success"] = [True, True, False]
    with pytest.raises(ValueError, match="失败"):
        run.merge_native([merged, tmp_path/"c"], tmp_path/"bad")


def test_npz_source_after_replay(tmp_path):
    """检查完整回放在仿真结束时调用的来源解析，旧录制不得猜测来源。"""
    from starVLA.simulation.data.provenance import lineage, action_id

    cfg = dict(env_id="Test-v1", actual_control="pd_joint_pos", policy="third_party")
    path = tmp_path/"episode_0007.npz"
    commands = np.zeros((2, 2), dtype=np.float32)
    uid = action_id("Test-v1", 7, "pd_joint_pos", commands)
    for extra, kind, idx in [({}, "legacy_npz", 0),
                             (dict(source_type="policy", source_episode=3, source_uid=uid), "policy", 3)]:
        np.savez(path, initial=np.ones((1, 3)), actions=commands, seed=7, settings=json.dumps(cfg), **extra)
        archive = Trajectories(path)
        with archive.open() as raw:
            row = archive.rows[0]
            item = lineage(archive, row, archive.read(raw, row, env_stub()).actions)
        assert (item["source_type"], item["source_episode"], item["source_uid"]) == (kind, idx, uid)
    np.savez(path, initial=np.ones((1, 3)), actions=commands+.25, seed=7, settings=json.dumps(cfg),
             source_type="policy", source_episode=3, source_uid=uid)
    with pytest.raises(ValueError, match="来源"):
        Trajectories(path)
    (tmp_path/".recording").touch()
    with pytest.raises(ValueError, match="尚未提交"):
        Trajectories(path)


@pytest.mark.skipif(not os.getenv("STARVLA_TEST_PHYSICS"), reason="需要 ManiSkill 无头渲染")
def test_npz_record_replay_and_collect(tmp_path):
    from pathlib import Path
    from starVLA.simulation.data.provenance import action_id

    raw, out, data = (tmp_path/k for k in ("raw", "out", "dataset"))
    task = Path(run.__file__).parent/"configs/piper_x.yaml"
    run.main(["--config", str(task), "--size", "112", "--seed", "7510", "--episodes", "1",
              "--record", "--no-video", "--output", str(raw)])
    run.main(["--replay", str(raw/"episode_0000.npz"), "--no-video", "--collect", str(data),
              "--output", str(out)])
    live = json.loads((raw/"sources.jsonl").read_text())
    replay = json.loads((data/"meta/replay.jsonl").read_text())
    with np.load(raw/"episode_0000.npz", allow_pickle=False) as z:
        uid = action_id("StarVLA-Tabletop-v1", 7510, "pd_joint_pos", z["actions"])
    assert live["source_uid"] == replay["source_uid"] == replay["export_uid"] == uid
    assert replay["source_type"] == "scripted" and replay["replay_success"]
    assert json.loads((data/"meta/starvla.json").read_text())["timing_origin"] == "replay"


@pytest.mark.parametrize("outcome", ["partial", "empty", "error"])
def test_parallel_publication_with_one_or_no_archives(tmp_path, monkeypatch, outcome):
    """保留实际分区、HDF5 合并与发布，只替换物理录制和进程启动。"""
    from concurrent.futures import ThreadPoolExecutor
    from starVLA.simulation.maniskill import parallel
    from starVLA.simulation.data.provenance import lineage, write_origins

    def record(cfg, make, directory, *, record, partition):
        assert record and partition
        seed = cfg["seed"]
        if outcome == "error" and seed == 71:
            raise OSError("模拟磁盘错误")
        success = outcome != "empty" and seed == 70
        row = dict(seed=seed, replay_success=success, success=success)
        if success:
            path = sample(directory)
            manifest = json.loads(path.with_suffix(".json").read_text())
            manifest["episodes"] = manifest["episodes"][:1]
            path.with_suffix(".json").write_text(json.dumps(manifest))
            archive = Trajectories(directory)
            with archive.open() as h5:
                entry = lineage(archive, archive.rows[0], h5["traj_0/actions"])
            write_origins(directory, [entry])
            row["source_uid"] = entry["source_uid"]
        (directory/"results.json").write_text(json.dumps(dict(
            requested=1, completed=1, verified=int(success), episodes=[row])))

    monkeypatch.setattr(parallel, "run_series", record)
    monkeypatch.setattr(parallel, "ProcessPoolExecutor", lambda n, **_: ThreadPoolExecutor(n))
    cfg = dict(seed=70, episodes=2, parallel=2)
    if outcome == "error":
        with pytest.raises(OSError, match="模拟磁盘错误"):
            parallel.parallel_record(cfg, None, tmp_path)
        assert not (tmp_path/"results.json").exists() and not (tmp_path/"merged").exists()
        return
    if outcome == "empty":
        with pytest.raises(RuntimeError, match="没有成功"):
            parallel.parallel_record(cfg, None, tmp_path)
        assert not (tmp_path/"merged").exists()
    else:
        parallel.parallel_record(cfg, None, tmp_path)
        merged = Trajectories(tmp_path/"merged")
        assert len(merged.rows) == 1 and merged.rows[0]["episode_seed"] == 70
    result = json.loads((tmp_path/"results.json").read_text())
    assert result["completed"] == result["requested"] == 2
    assert result["verified"] == int(outcome == "partial")
    assert [r["merged_episode"] for r in result["episodes"]] == (
        [0, None] if outcome == "partial" else [None, None])
