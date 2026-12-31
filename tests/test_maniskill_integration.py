"""只用 CPU 验证配置、动作布局和时钟钩子。原生注册表测试不创建 SAPIEN 场景。"""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from starVLA.simulation import maniskill as ms
from starVLA.simulation.runtime import Actions
from examples.simBenchmarks.ManiSkill.configs import CONFIG_DIR, config_path
from examples.simBenchmarks.ManiSkill.run import resolve_config


def test_builtin_configs_and_user_paths(tmp_path):
    for name in ("panda", "piper_x", "push", "tabletop", "act"):
        path = CONFIG_DIR / f"{name}.yaml"
        assert path.is_file() and config_path(path) == path
        assert config_path(CONFIG_DIR.parent / path.name) == path
    custom = tmp_path / "panda.yaml"
    assert config_path(custom) == custom
    custom.write_text("seed: 77")
    assert config_path(custom) == custom


def test_evaluation_without_training_imports():
    import subprocess
    import sys

    # 新解释器隔离 pytest 收集时可能已经导入的训练模块。
    subprocess.run([sys.executable, "-B", "-c", """
import sys
from examples.simBenchmarks.ManiSkill import run
from starVLA.simulation import evaluator, policy
assert run.run_episode is evaluator.run_episode
assert run.load_policy is policy.load_policy
assert "examples.simBenchmarks.ManiSkill.train" not in sys.modules
assert "starVLA.training.train_starvla" not in sys.modules
"""], check=True)


def test_variable_action_layout():
    layout = dict(neutral=np.array([.25, 0., -.25], np.float32), keep=np.array([True, False, True]),
                  low=np.full(3, -2.), high=np.full(3, 2.))
    cfg = dict(mode="step", delay_ms=0, refresh=3, horizon=1)
    actions = Actions(lambda obs: [[1.4, .55, -3.]], cfg, layout)
    try:
        np.testing.assert_allclose(actions.get({"step": 0})[0], [1.4, .55, -2.])
        np.testing.assert_allclose(actions.get({"step": 1})[0], [1.4, 0., -2.])
        np.testing.assert_array_equal(layout["keep"], [True, False, True])
    finally:
        actions.close()


def test_callbacks_survive_exception():
    order = []
    env = SimpleNamespace(_before_simulation_step=lambda: order.append("pre"),
                          _after_simulation_step=lambda: order.append("post"))
    clock = SimpleNamespace(wait=lambda: order.append("wait"), finish=lambda: order.append("finish"))
    with pytest.raises(RuntimeError):
        with ms.clock_hooks(env, clock):
            env._before_simulation_step()
            env._after_simulation_step()
            raise RuntimeError
    env._before_simulation_step()
    env._after_simulation_step()
    assert order == ["wait", "pre", "post", "finish", "pre", "post"]


def test_task_and_robot_registration():
    pytest.importorskip("mani_skill")
    from examples.simBenchmarks.ManiSkill import tasks  # noqa: F401
    index = ms.catalog()
    assert {ms.PICK, "StarVLA-Tabletop-v1", "PushCube-v1"} <= index["tasks"].keys()
    assert "so100" in index["robots"]
    assert index["tasks"]["PickCubeSO100-v1"]["robots"] == ["so100"]
    with pytest.raises(ValueError, match="支持"):
        ms.create("PushCube-v1", robot_uids="so100")
    with pytest.raises(ValueError, match="未注册"):
        ms.create("NotRegistered-v0")
    cfg = resolve_config(dict(env_id="PickCubeSO100-v1"), {})
    assert cfg["control"] is None and cfg["policy"] == "hold"
    assert cfg["steps"] == 50 and cfg["mode"] == "step"
    assert resolve_config({}, {})["policy"] == "pick"


def test_multi_agent_unflatten():
    gym = pytest.importorskip("gymnasium")
    spaces = gym.spaces.Dict({k: gym.spaces.Box(-1., 1., shape=(n,)) for k,n in [("a", 2), ("b", 3)]})
    def step(action):
        np.testing.assert_allclose(action["a"], [0., .1])
        np.testing.assert_allclose(action["b"], [.2, .3, .4])
        return None, None, np.array([True]), np.array([False]), {"success": np.array([True])}
    result = ms.step(SimpleNamespace(single_action_space=spaces, step=step), np.arange(5)/10,
                     {"env_id": "TwoRobotStackCube-v1"})
    assert result.success and result.done and result.terminated and not result.truncated


def test_piper_x_vertical_ik_against_urdf():
    pytest.importorskip("mani_skill")
    import xml.etree.ElementTree as ET
    from scipy.spatial.transform import Rotation
    from examples.simBenchmarks.ManiSkill.robots.piper_x import PiperX, OUTPUT
    from examples.simBenchmarks.ManiSkill.experts.piper_x import vertical_ik

    path = OUTPUT/"piper_x.urdf"
    if not path.exists():
        pytest.skip("未安装 PiPER X 描述包")
    root = ET.parse(path).getroot()
    assert root.get("name") == PiperX.uid
    assert all((path.parent/m.get("filename")).is_file() for m in root.iter("mesh"))
    joints = {j.find("child").get("link"): j for j in root.findall("joint")}
    chain, name = [], "tcp"
    while name in joints:
        chain.append(joints[name])
        name = chain[-1].find("parent").get("link")
    assert name == "base_link"
    for xyz in [[.38, -.08, .019], [.38, .14, .026], [.395, 0, .12]]:
        angles = dict(zip(PiperX.arm_joint_names, vertical_ik(xyz), strict=True))
        pos, rot = np.zeros(3), Rotation.identity()
        for joint in reversed(chain):
            origin = joint.find("origin")
            pos += rot.apply(np.fromstring(origin.get("xyz"), sep=" "))
            rot *= Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" "))
            if joint.get("type") == "revolute":
                angle = angles[joint.get("name")]
                lim = joint.find("limit")
                assert float(lim.get("lower")) < angle < float(lim.get("upper"))
                rot *= Rotation.from_rotvec(angle*np.fromstring(joint.find("axis").get("xyz"), sep=" "))
        np.testing.assert_allclose(pos, xyz, atol=2e-6)
        np.testing.assert_allclose(rot.as_matrix(), np.diag([-1, 1, -1]), atol=2e-6)
    with pytest.raises(ValueError, match="超出"):
        vertical_ik([1., 0., .02])


def test_piper_x_registered():
    pytest.importorskip("mani_skill")
    from examples.simBenchmarks.ManiSkill import tasks  # noqa: F401
    index = ms.catalog()
    assert "piper_x" in index["robots"]
    assert "piper_x" in index["tasks"]["StarVLA-Tabletop-v1"]["robots"]
    assert "piper_x" not in index["tasks"][ms.PICK]["robots"]


def test_policy_plugin_and_legacy_path(monkeypatch):
    from examples.simBenchmarks.ManiSkill.run import controller_for
    monkeypatch.setattr(ms.registry, "_POLICIES", {})

    @ms.register_policy("test_pick")
    def build(env, cfg):
        return lambda obs: (env, cfg["horizon"], obs["step"])

    cfg = dict(policy="test_pick", horizon=3)
    assert controller_for("sample", cfg, 1)({"step": 5}) == ("sample", 3, 5)
    assert ms.factory("numpy:zeros") is np.zeros
    with pytest.raises(ValueError, match="已注册"):
        ms.register_policy("test_pick")(lambda env, cfg: None)
    with pytest.raises(ValueError, match="保留"):
        ms.register_policy("hold")
    with pytest.raises(ValueError, match="未知策略"):
        ms.factory("test_unknown")


def test_step_budget_and_stop_defaults():
    assert resolve_config({}, {})["stop_on_done"] is False
    assert resolve_config({"stop_on_done": True}, {})["stop_on_done"] is True
    assert resolve_config({"env_id": "external", "steps": 7}, {})["stop_on_done"] is True


def test_fixed_horizon_requires_task_opt_in_and_advances_elapsed_steps():
    gym = pytest.importorskip("gymnasium")
    env = SimpleNamespace(starvla_fixed_horizon=True, _elapsed_steps=0,
                          single_action_space=gym.spaces.Box(-1., 1., (1,)))
    events = []
    env._step_action = events.append
    result = ms.step(env, 3, {"stop_on_done": False})
    assert result.success is None and not result.done
    assert events == [3] and env._elapsed_steps == 1


def test_tabletop_plugin_registration(monkeypatch):
    pytest.importorskip("mani_skill")
    from examples.simBenchmarks.ManiSkill import tasks
    from examples.simBenchmarks.ManiSkill.experts import panda, piper_x
    cls = tasks.Tabletop
    monkeypatch.setattr(cls, "_table_adapters", cls._table_adapters.copy())
    monkeypatch.setattr(cls, "starvla_presets", cls.starvla_presets.copy())
    monkeypatch.setattr(cls, "SUPPORTED_ROBOTS", list(cls.SUPPORTED_ROBOTS))
    assert ms.factory("pick") is panda.pick_expert
    assert ms.factory("push") is panda.PushExpert
    assert ms.factory("examples.simBenchmarks.ManiSkill.piper_x:PickExpert") is piper_x.PickExpert
    assert ms.factory("examples.simBenchmarks.ManiSkill.experts.piper_x:PickExpert") is piper_x.PickExpert
    from examples.simBenchmarks.ManiSkill.tabletop import Tabletop
    from examples.simBenchmarks.ManiSkill.piper_x import PickExpert, PiperX, initialize_tabletop
    assert Tabletop is cls
    assert (PiperX, PickExpert, initialize_tabletop) == (tasks.PiperX, piper_x.PickExpert, tasks.initialize_tabletop)
    assert cls._table_adapters["piper_x"] == (tasks.initialize_tabletop, piper_x.PickExpert)
    assert cls._table_adapters["panda_wristcam"][1] is panda.panda_table_expert
    with pytest.raises(ValueError, match="初始化"):
        cls.register_robot("new_uid")
    cls.register_robot("new_uid", initialize=lambda agent, idx: None,
                       expert=lambda env, cfg: cfg["horizon"], preset={"base": [-.5, 0]})
    info = ms.catalog()["tasks"]["StarVLA-Tabletop-v1"]
    assert "new_uid" in info["robots"] and info["presets"]["new_uid"] == {"base": [-.5, 0]}
    with pytest.raises(ValueError, match="重复"):
        cls.register_robot("new_uid")
    with pytest.raises(ValueError, match="仅适用"):
        ms.factory("table")(object(), {})


def test_native_controller_is_preserved_in_all_modes(monkeypatch):
    pytest.importorskip("mani_skill")
    from examples.simBenchmarks.ManiSkill import tasks
    controller = object()
    calls = []
    env = SimpleNamespace(single_action_space=SimpleNamespace(shape=(7,)), device="cpu",
                          agent=SimpleNamespace(controller=controller, set_action=calls.append))
    monkeypatch.setattr(tasks, "build", lambda cfg, camera: env)
    for mode in ("step", "realtime_sync", "realtime_async"):
        cfg = resolve_config({}, {"mode": mode})
        assert tasks.make(cfg).agent.controller is controller
        assert tasks.make(cfg, camera=True).agent.controller is controller
    assert not calls  # 建场景时不能通过 set_action 改写驱动目标。


@pytest.mark.skipif(os.getenv("STARVLA_TEST_PHYSICS") != "1", reason="需要 ManiSkill 和仿真机")
@pytest.mark.parametrize("name", ["panda", "piper_x"])
def test_mode_identical_physics_for_same_actions(name):
    """固定控制输入，隔离调度差异。要求三种模式使用相同控制器和物理转移。"""
    from examples.simBenchmarks.ManiSkill import tasks, run

    path = CONFIG_DIR / f"{name}.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    reference = None
    inputs = []
    for mode in ("step", "realtime_sync", "realtime_async"):
        cfg = resolve_config(raw, {"mode": mode})
        env = tasks.make(cfg)
        try:
            env.reset(seed=17)
            ms.configure(env, cfg)
            assert cfg["stop_on_done"] is False
            if reference is None:
                classes = cfg["controller_classes"]
                expert = run.controller_for(env, cfg, 17)
            else:
                assert cfg["controller_classes"] == classes
            trajectory = []
            for step in range(cfg["steps"]):
                state = ms.state(env)
                if reference is None:
                    index = step % cfg["refresh"]
                    if not index:
                        block = expert(dict(step=step, state=state))
                    inputs.append(block[index].copy())
                ms.step(env, inputs[step].copy(), cfg)
                trajectory.append(np.r_[ms.state(env), env.cube.pose.sp.p])
            assert bool(env.evaluate()["success"].item()), mode
            if reference is None:
                reference = trajectory
            else:
                np.testing.assert_allclose(trajectory, reference, atol=1e-4, rtol=0)
        finally:
            env.close()


def test_pick_expert_phase_boundary_and_last_target():
    pytest.importorskip("mani_skill")
    from examples.simBenchmarks.ManiSkill.experts.panda import Expert

    def site(x):
        return SimpleNamespace(pose=SimpleNamespace(sp=SimpleNamespace(p=np.array([x, 0., 0.]))))

    env = SimpleNamespace(cube=site(.2), goal_site=site(-.2))
    state = np.zeros(16, dtype=np.float32)
    # 夹爪在第 71 步闭合。块跨越阶段边界和计划末尾时仍应保持原时间表。
    pick = Expert(env, 3)
    assert not hasattr(pick, "plan")  # 仅关节规划专家会让入口自动延长回合。
    actions = pick(dict(step=70, state=state))
    np.testing.assert_array_equal(actions[:, -1], [1, -1, -1])
    np.testing.assert_allclose(actions[:, 0], .55)
    np.testing.assert_allclose(actions[:2, 2], [.18, .18 * (1 - .17 * .9)])
    last = pick(dict(step=310, state=state))
    np.testing.assert_allclose(last[:, 0], -.55)
    np.testing.assert_array_equal(last[:, -1], 1)
    env.objective = "lift"
    lift = Expert(env, 3)(dict(step=310, state=state))
    np.testing.assert_allclose(lift[:, 0], .55)
    np.testing.assert_array_equal(lift[:, -1], -1)


def test_controller_and_view_compatibility():
    recorded = dict(robot_type="sample", actual_control="position", action_names=["a"], state_names=["q"],
                    cameras={"front": "base", "wrist": "hand"})
    current = dict(recorded, controller_classes={"arm": "ArmController"})
    ms.check_interface(recorded, current)
    ms.check_interface(current, current)
    with pytest.raises(ValueError, match="controller_classes"):
        ms.check_interface(current, dict(current, controller_classes={"arm": "OtherController"}))
    with pytest.raises(ValueError, match="相机顺序"):
        ms.check_interface(recorded, dict(current, cameras={"wrist": "hand", "front": "base"}))
    with pytest.raises(ValueError, match="state_names"):
        ms.check_interface(recorded, dict(current, state_names=["other"]))


def test_published_gallery_presets_match_registered_tabletop():
    import json
    pytest.importorskip("mani_skill")
    from examples.simBenchmarks.ManiSkill import tasks
    script = CONFIG_DIR.parent / "gallery" / "registry.js"
    published = json.loads(script.read_text(encoding="utf-8").split(" = ", 1)[1].strip().removesuffix(";"))
    actual = ms.catalog()
    for category, uid in (("tasks", ms.PICK), ("tasks", "StarVLA-Tabletop-v1"), ("robots", "piper_x")):
        assert published[category][uid]["module"] == actual[category][uid]["module"]
    assert published["tasks"]["StarVLA-Tabletop-v1"]["presets"] == tasks.Tabletop.starvla_presets


@pytest.mark.skipif(os.getenv("STARVLA_TEST_PHYSICS") != "1", reason="需要仿真机和 Vulkan")
@pytest.mark.parametrize("name", ["panda", "piper_x"])
def test_host_readback_matches_native_rgb(name):
    from examples.simBenchmarks.ManiSkill import tasks, run
    from starVLA.simulation.maniskill.rendering import _host_cameras, _host_rgb

    raw = yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    cfg = resolve_config(raw, {"mode": "step"})
    env = tasks.make(cfg)
    try:
        ms.configure(env, cfg)
        camera = tasks.make(cfg, camera=True)
        try:
            env.reset(seed=17)
            camera.reset(seed=17)
            expert = run.controller_for(env, cfg, 17)
            keys = list(cfg["cameras"].values())
            handles = _host_cameras(camera, keys)
            assert handles and len(handles) == 2
            result = np.empty((len(keys), cfg["size"], cfg["size"], 3), dtype=np.uint8)
            for k in range(181):
                if k % cfg["refresh"] == 0:
                    block = expert(dict(step=k, state=ms.state(env)))
                ms.step(env, block[k % cfg["refresh"]], cfg)
                if k not in (0, 75, 120, 180):
                    continue
                camera.set_state(env.get_state().clone())
                frame = camera._get_obs_sensor_data()
                reference = np.stack([frame[key]["rgb"][0].cpu().numpy() for key in keys])
                _host_rgb(camera, handles, result)
                np.testing.assert_array_equal(reference, result)
                if k == 0:
                    initial = result.copy()
            assert np.any(initial != result)
        finally:
            camera.close()
    finally:
        env.close()


def test_policy_time_features_reset_and_match_batch():
    from starVLA.simulation.policy.legacy import time_state
    states = np.ones((4, 16), dtype=np.float32)
    times = [0, 1, 0, 1]
    periods = [512., 128., 32.]
    train = time_state(states, times, periods)
    assert train.shape == (4, 22) and train.dtype == np.float32
    assert not np.array_equal(train[0], train[1])
    np.testing.assert_array_equal(train[0], train[2])
    for i, step in enumerate(times):
        np.testing.assert_array_equal(train[i], time_state(states[i], step, periods))
    assert time_state(states, times, []) is states
    with pytest.raises(ValueError, match="周期"):
        time_state(states, times, [0])


def test_tcp_conversion_uses_actual_application_state_and_preserves_hold():
    from starVLA.simulation.policy.legacy import tcp_targets, tcp_control
    x = np.zeros(16, np.float32)
    x[9:12] = [.05, .12, .2]
    u = np.array([.3, -.2, .1, .2, .4, -.1, -1.], np.float32)
    target = tcp_targets(x, u)
    np.testing.assert_allclose(tcp_control(target, dict(current_state=x)), u, atol=2e-7)
    def policy(obs):
        return np.stack([target, target])
    policy.to_control = tcp_control
    cfg = dict(mode="step", delay_ms=0, horizon=2, refresh=3, control="pd_ee_delta_pose")
    layout = dict(neutral=[0.]*6 + [1.], keep=[False]*6 + [True], low=-1., high=1.)
    actions = Actions(policy, cfg, layout)
    try:
        np.testing.assert_allclose(actions.get(dict(step=0, current_state=x))[0], u, atol=2e-7)
        moved = x.copy()
        moved[9:12] += [.02, -.35, .01]
        second, source = actions.get(dict(step=1, state=x, current_state=moved))
        assert source == 0
        np.testing.assert_allclose(second, [.1, 1., 0., .2, .4, -.1, -1.], atol=3e-7)
        held, source = actions.get(dict(step=2))
        assert source == -1
        np.testing.assert_array_equal(held, [0.]*6+[-1.])
    finally:
        actions.close()


def test_initial_red_centroid_and_controller_guards():
    from starVLA.simulation.policy.legacy import check_tcp_layout, red_centroid
    frame = np.zeros((12, 20, 3), np.uint8)
    frame[4:7, 11:14, 0] = 255
    frame[:3, :, 1] = 255
    frame[9:] = 225
    np.testing.assert_allclose(red_centroid(frame), [12/20, 5/12], atol=1e-6)
    with pytest.raises(ValueError, match="首帧"):
        red_centroid(np.zeros_like(frame))
    state = ["j"]*9 + ["tcp_x", "tcp_y", "tcp_z"]
    control = ["dx", "dy", "dz", "drx", "dry", "drz", "gripper"]
    check_tcp_layout(state, control, "panda_wristcam", "latest")
    for args in [(state, control, "panda", "aligned"), (state, control[::-1], "panda", "latest"),
                 (state, control, "piper_x", "latest")]:
        with pytest.raises(ValueError, match="Panda"):
            check_tcp_layout(*args)


def test_relative_tcp_chunk_anchor_and_legacy_modes():
    from starVLA.simulation.policy.legacy import action_representation, relative_tcp_chunk, tcp_targets

    assert action_representation({}) == "native"
    assert action_representation(dict(tcp_targets=True)) == "absolute"
    assert action_representation(dict(action_representation="relative")) == "relative"
    with pytest.raises(ValueError, match="未知动作表示"):
        action_representation(dict(action_representation="unknown"))

    x = np.zeros((4, 16), np.float32)
    x[:, 9] = [.1, .11, .13, .16]
    u = np.zeros((4, 7), np.float32)
    u[:, 0] = [.1, .2, .3, .4]
    u[:, 3:] = [.3, -.1, .2, -1.]
    targets = tcp_targets(x, u)
    windows = np.stack([targets[:3], targets[1:]])
    anchors = x[:2, 9:12]
    rel = relative_tcp_chunk(windows, anchors)
    np.testing.assert_allclose(rel[:, :, 0], [[.01, .03, .06], [.02, .05, .09]], atol=1e-7)
    np.testing.assert_array_equal(rel[:, :, 3:], windows[:, :, 3:])
    np.testing.assert_allclose(relative_tcp_chunk(rel, anchors, inverse=True), windows, atol=1e-7)
    np.testing.assert_array_equal(windows[0], targets[:3])


def test_relative_tcp_late_block_keeps_original_origin():
    from starVLA.simulation.policy.legacy import relative_tcp_chunk, tcp_control

    def predict(obs):
        rel = np.zeros((3, 7), np.float32)
        rel[:, 0] = [.01, .03, .06]
        rel[:, -1] = -1.
        return relative_tcp_chunk(rel, obs["state"][9:12], inverse=True)

    predict.to_control = tcp_control
    cfg = dict(mode="realtime_async", delay_ms=0, horizon=3, refresh=3, control="pd_ee_delta_pose")
    layout = dict(neutral=[0.]*6 + [1.], keep=[False]*6 + [True], low=-1., high=1.)
    actions = Actions(predict, cfg, layout)
    try:
        obs = np.zeros(16, np.float32)
        obs[9] = .10
        result = actions.infer(dict(step=0, state=obs))
        actions.accept(result, 2)
        now = obs.copy()
        now[9] = .14
        u, source = actions.get(dict(step=2, current_state=now))
        assert source == 0 and actions.events[-1]["expired"] == 2
        # 0.10 + 0.06 - 0.14 = 0.02 m，控制器输入是 0.2。
        np.testing.assert_allclose(u, [.2, 0, 0, 0, 0, 0, -1], atol=2e-7)
    finally:
        actions.close()


def test_anchor_noise_preserves_entire_physical_chunk():
    from starVLA.simulation.policy.legacy import perturb_anchor

    rng = np.random.default_rng(1)
    state = rng.normal(size=26).astype(np.float32)
    commands = rng.normal(size=(24, 7)).astype(np.float32)
    initial, targets = state.copy(), commands.copy()
    offset = np.array([.012, -.009, .015], dtype=np.float32)
    sx = np.array([.026, .100, .057], dtype=np.float32)
    sa = np.array([.010, .040, .053], dtype=np.float32)
    x, a = perturb_anchor(state, commands, offset, sx, sa)
    np.testing.assert_allclose(x[9:12] * sx, state[9:12] * sx + offset, atol=1e-7)
    np.testing.assert_allclose(x[9:12] * sx + a[:, :3] * sa,
                               state[9:12] * sx + commands[:, :3] * sa, atol=1e-7)
    np.testing.assert_array_equal(a[:, 3:], commands[:, 3:])
    np.testing.assert_array_equal(x[:9], state[:9])
    np.testing.assert_array_equal(x[12:], state[12:])
    np.testing.assert_array_equal(state, initial)
    np.testing.assert_array_equal(commands, targets)


def test_anchor_noise_keeps_overlapping_windows_and_validation_clean(monkeypatch):
    from examples.simBenchmarks.ManiSkill.train import Demonstrations

    data = Demonstrations.__new__(Demonstrations)
    data.horizon, data.noise = 2, .015
    data.images = []
    data.train_mask = np.array([True, True, False, False, False])
    data.window_mask = np.array([True, True, False, True, False])
    data.anchors = np.zeros((5, 3), np.float32)
    data.states = np.zeros((5, 16), np.float32)
    data.actions = np.zeros((5, 7), np.float32)
    data.action_stats = dict(mean=[0.] * 7, std=[1.] * 7)
    data.state_scale = data.action_scale = np.ones(3, np.float32)
    offsets = iter([np.full(3, .015), np.full(3, -.015)])
    monkeypatch.setattr(np.random, "normal", lambda *args, **kwargs: next(offsets))
    first, second, val = data[0], data[1], data[3]
    np.testing.assert_allclose(first["state"][9:12], .015)
    np.testing.assert_allclose(first["action"][:, :3], -.015)
    np.testing.assert_allclose(second["action"][:, :3], .015)
    np.testing.assert_array_equal(val["action"], np.zeros((2, 7)))
    np.testing.assert_array_equal(val["state"], np.zeros(16))
    np.testing.assert_array_equal(data.states, np.zeros((5, 16)))
    np.testing.assert_array_equal(data.actions, np.zeros((5, 7)))


def test_native_demo_sampling_and_directory_guards(tmp_path):
    from examples.simBenchmarks.ManiSkill.tools.native_demos import cell, replay

    assert cell([-.065, -.105]) == (0, 0)
    assert cell([.065, -.015]) == (3, 3)
    centers = [cell([-.065 + (i+.5)*.13/4, -.105 + (j+.5)*.09/4])
               for i in range(4) for j in range(4)]
    assert len(set(centers)) == 16
    for pos in ([np.nan, .1], [.2, -.05], [0., -.15]):
        with pytest.raises(ValueError):
            cell(pos)
    with pytest.raises(FileExistsError):
        replay(tmp_path/"missing", tmp_path)


@pytest.mark.skipif(os.getenv("STARVLA_TEST_PHYSICS") != "1", reason="需要仿真机和 Vulkan")
def test_native_record_episode_and_rgb_replay(tmp_path):
    import json
    import h5py
    import pyarrow.parquet as pq
    from mani_skill.utils.wrappers.record import RecordEpisode
    from examples.simBenchmarks.ManiSkill import tasks
    from examples.simBenchmarks.ManiSkill.experts.panda import solve_feedback
    from examples.simBenchmarks.ManiSkill.tools.native_demos import replay

    cfg = resolve_config({}, {"mode": "step"})
    env = tasks.make(cfg)
    ms.configure(env, cfg)
    raw, ds = tmp_path/"native", tmp_path/"lerobot"
    rec = RecordEpisode(env, output_dir=raw, trajectory_name="trajectory", save_video=False,
                        save_on_reset=False, record_reward=False)
    try:
        row = solve_feedback(rec, 4100, True)
        assert row["ok"] and row["steps"] < 300
        assert row["ends"]["close"] < row["ends"]["lift"] < row["ends"]["open"]
        assert np.linalg.norm(row["offset"]) > 0
        rec.flush_trajectory()
    finally:
        rec.close()
    (raw/"record.json").write_text(json.dumps(dict(cfg=cfg, counts=[[1]])))
    replay(raw, ds)
    meta = json.loads((ds/"meta/info.json").read_text())
    assert meta["total_episodes"] == 1 and meta["total_frames"] == row["steps"]
    for key in ("observation.current_state", "observation.camera_state"):
        assert meta["features"][key]["names"] == cfg["state_names"]
    with h5py.File(raw/"trajectory.h5") as reader:
        data = pq.read_table(next((ds/"data").rglob("*.parquet")))
        np.testing.assert_allclose(data["action"].to_pylist(), reader["traj_0/actions"][:])
        assert reader["traj_0/success"][-1]
    for name in ["front", "wrist"]:
        assert list((ds/"videos"/f"observation.images.{name}").rglob("*.mp4"))


def test_optional_features_reset_and_match_training():
    from starVLA.simulation.policy.legacy import ObservationFeatures

    blank = np.zeros((10, 10, 3), np.uint8)
    left, right = blank.copy(), blank.copy()
    left[1, 2, 0], right[5, 7, 0] = 255, 255
    views = [np.stack([left, blank, right, blank]), np.stack([right, blank, left, blank])]
    x = np.ones((4, 16), np.float32)
    cfg = dict(initial_red_view="tool", time_periods=[10.])
    features = ObservationFeatures(cfg, ["fixed", "tool"])
    training = features.training(x, views, [(0, 2), (2, 4)], np.array([0, 0, 1, 1]))
    for i in range(4):
        obs = dict(step=i % 2, episode_id=i // 2, image=[v[i] for v in views])
        np.testing.assert_array_equal(features.online(x[i], obs), training[i])
    with pytest.raises(ValueError, match="当前回合"):
        features.online(x[0], dict(obs, episode_id=99))
    features.reset()
    with pytest.raises(ValueError, match="当前回合"):
        features.online(x[0], obs)
    changed = ObservationFeatures(cfg, ["tool", "fixed"])
    np.testing.assert_allclose(changed.online(x[0], dict(step=0, image=[left, right]))[:2], [.2, .1])
    with pytest.raises(ValueError, match="参照相机"):
        ObservationFeatures(cfg, ["fixed"])
    with pytest.raises(ValueError, match="红色"):
        changed.online(x[0], dict(step=0, image=[blank, blank]))


@pytest.mark.parametrize("uid,dim,command_dim", [("panda_wristcam", 16, 8), ("piper_x", 15, 7)])
def test_default_act_uses_only_images_and_proprioception(tmp_path, monkeypatch, uid, dim, command_dim):
    import sys
    import torch
    from omegaconf import OmegaConf
    from starVLA.simulation.policy import load_policy

    calls = []

    class Model:
        def __init__(self, cfg):
            assert cfg.framework.state_dim == dim

        def load_state_dict(self, weights, strict):
            assert strict

        def to(self, device):
            return self

        def eval(self):
            return self

        def predict_action(self, examples):
            calls.append(examples[0])
            return dict(normalized_actions=np.zeros((1, 3, command_dim), np.float32))

    monkeypatch.setattr("starVLA.simulation.policy.checkpoint.create_model", Model)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cameras = {"side": "lab_camera", "inside": "tool_camera"}
    env = dict(robot_type=uid, actual_control="pd_joint_pos", control_hz=50,
               state_names=[f"s{i}" for i in range(dim)], action_names=[f"a{i}" for i in range(command_dim)],
               cameras=cameras, horizon=3, size=32, alignment="latest")
    framework = dict(chunk_size=3, state_dim=dim, action_dim=command_dim, image_keys=list(cameras),
                     image_size=[32, 32])
    stats = {k: dict(mean=[0.]*n, std=[1.]*n) for k, n in [("action", command_dim), ("state", dim)]}
    data = dict(simulation=env, alignment="latest", fps=50, stats=stats)
    checkpoint = tmp_path / "model.pt"
    torch.save({}, checkpoint)
    with pytest.raises(ValueError, match="重新训练"):
        load_policy(checkpoint, env)
    cfg = OmegaConf.create(dict(framework=framework, datasets=dict(vla_data=data)))
    OmegaConf.save(cfg, tmp_path / "config.yaml")
    fn = load_policy(checkpoint, env)
    blue = np.full((32, 32, 3), [0, 0, 231], dtype=np.uint8)
    images = [blue, np.zeros_like(blue)]
    state = np.arange(dim, dtype=np.float32)
    # 仅传实测状态和两张无红色图像。无时间戳、时步、任务字段或物体真值。
    assert fn(dict(state=state, image=images)).shape == (3, command_dim)
    assert list(calls[0]) == ["image", "state"] and len(calls[0]["image"]) == 2
    np.testing.assert_array_equal(calls[0]["state"], state)
    np.testing.assert_array_equal(calls[0]["image"], images)
    with pytest.raises(ValueError, match="相机顺序"):
        load_policy(checkpoint, dict(env, cameras=dict(reversed(cameras.items()))))
    with pytest.raises(ValueError, match="state_names"):
        load_policy(checkpoint, dict(env, state_names=env["state_names"][::-1]))
    del cfg.datasets.vla_data.simulation
    OmegaConf.save(cfg, tmp_path / "config.yaml")
    with pytest.raises(ValueError, match="重新训练"):
        load_policy(checkpoint, env)


def test_training_requires_an_unambiguous_physical_space():
    from examples.simBenchmarks.ManiSkill.train import select_actions
    from omegaconf import OmegaConf

    cfg = OmegaConf.create({})
    with pytest.raises(ValueError, match="--action-space"):
        select_actions(cfg, representation="relative")
    select_actions(cfg, legacy_tcp="relative")
    assert cfg.action_representation == "relative" and "action" not in cfg
    select_actions(cfg, space="eef", representation="relative")
    assert cfg.action.space == "eef" and cfg.action.representation == "relative"
    assert "action_representation" not in cfg
    select_actions(cfg, representation="absolute")
    assert cfg.action.representation == "absolute"
    with pytest.raises(ValueError, match="--legacy-tcp"):
        select_actions(cfg, legacy_tcp="absolute")
    with pytest.raises(ValueError, match="absolute"):
        select_actions(cfg, representation="native")


def test_inherited_fast_path_requires_explicit_opt_in():
    import gymnasium as gym

    class Base:
        starvla_fixed_horizon = True

        def _step_action(self, action):
            pytest.fail("子任务未声明快速路径")

    class Child(Base):
        single_action_space = gym.spaces.Box(-1., 1., (2,))

        def step(self, action):
            return None, None, np.array(False), np.array(True), {"success": np.array(False)}

    result = ms.step(Child(), np.zeros(2, np.float32), dict(stop_on_done=False))
    assert result.truncated and not result.terminated and not result.success


@pytest.mark.parametrize("camera,available", [(False, True), (False, False), (True, True)])
def test_arrow_init_precedes_primary_scene(monkeypatch, camera, available):
    """模拟可选的 Arrow。既不加载原生动态库，也不依赖已安装的仿真器。"""
    import builtins
    import sys
    from starVLA.simulation.maniskill import environment

    events = []
    original = builtins.__import__

    def traced(name, *args, **kwargs):
        if name == "pyarrow":
            if not available:
                raise ModuleNotFoundError(name, name=name)
            events.append("arrow")
            return SimpleNamespace()
        return original(name, *args, **kwargs)

    def create(*args, **kwargs):
        events.append("scene")
        return SimpleNamespace(unwrapped=SimpleNamespace())

    monkeypatch.setattr(environment, "load_registry", lambda *_: ({}, {}))
    monkeypatch.setattr(environment, "create", create)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(builtins, "__import__", traced)
    cfg = dict(env_id="fixture", physics_hz=100, control_hz=20, size=8, render_device="sapien_cuda:0")
    ms.build(cfg, camera=camera)
    assert events == (["arrow", "scene"] if available and not camera else ["scene"])


@pytest.mark.parametrize("limit", [None, 2, 4])
def test_build_preserves_native_time_limit(monkeypatch, limit):
    """用上游真正的时限包装器做对照，裸环境本身不会给出 truncated。"""
    gym = pytest.importorskip("gymnasium")
    pytest.importorskip("mani_skill")
    import torch
    from mani_skill.utils.registration import TimeLimitWrapper
    from starVLA.simulation.maniskill import environment

    class Raw(gym.Env):
        single_action_space = gym.spaces.Box(-1., 1., shape=(1,))
        device = "cpu"
        num_envs = 1

        def reset(self, **kwargs):
            self.elapsed_steps = torch.zeros(1, dtype=torch.int32)

        def step(self, action):
            self.elapsed_steps += 1
            done = self.elapsed_steps == 3
            return None, None, done, torch.zeros_like(done), {"success": done}

    native = TimeLimitWrapper(Raw(), max_episode_steps=limit)
    monkeypatch.setattr(environment, "create", lambda *a, **kw: native)
    monkeypatch.setattr(environment, "load_registry", lambda *_: ({}, {}))
    cfg = dict(env_id="fixture", physics_hz=100, control_hz=20, size=8, render_device="none")
    env = ms.build(cfg)
    action = np.zeros(1, np.float32)
    native.reset()
    expected = [bool(native.step(action)[3].item()) for _ in range(5)]
    env.reset()
    assert [ms.step(env, action, cfg).truncated for _ in range(5)] == expected
    env.reset()
    for step in range(1, 6):
        result = ms.step(env, action, cfg)
        if result.done:
            break
    assert step == min(limit or 5, 3)
    assert result.success is (step == 3)


@pytest.mark.parametrize("camera_hz,expected", [
    (20, [(25, 2), (50, 5), (75, 7), (100, 10)]),
    (50, [(10*i, i) for i in range(1, 11)]),
])
def test_exposure_includes_native_after_control_step(camera_hz, expected):
    pytest.importorskip("mani_skill")
    from mani_skill.envs.sapien_env import BaseEnv
    from starVLA.simulation.runtime import Clock

    class Scene:
        agent = None
        gpu_sim_enabled = False
        _sim_steps_per_control = 10
        scene = SimpleNamespace(step=lambda: None)
        count = 0

        def _before_control_step(self): pass
        def _before_simulation_step(self): pass
        def _after_simulation_step(self): pass

        def _after_control_step(self):
            self.count += 1

    env = Scene()
    ticks = []
    clock = Clock(dict(physics_hz=500, control_hz=50, camera_hz=camera_hz, mode="step"),
                  lambda tick: ticks.append((tick, env.count)))
    with ms.clock_hooks(env, clock):
        for _ in range(10):
            BaseEnv._step_action(env, None)
    assert ticks == expected and clock.ticks == 100
    assert not {k for k in vars(env) if k.startswith(("_before", "_after"))}


def test_multiarm_opt_in_still_unflattens_dict():
    gym = pytest.importorskip("gymnasium")
    space = gym.spaces.Dict({k: gym.spaces.Box(-1., 1., (1,)) for k in ("left", "right")})

    def step(action):
        assert action["left"].item() == .5 and action["right"].item() == -.5
        return None, None, np.array(False), np.array(True), {}

    env = SimpleNamespace(starvla_fixed_horizon=True, single_action_space=space, step=step,
                          _step_action=lambda a: pytest.fail("多臂不应绕过正常 step"))
    assert ms.step(env, np.array([.5, -.5]), {"stop_on_done": False}).truncated


def test_rerender_can_change_views_but_not_physics():
    old = dict(robot_type="external", actual_control="position", action_names=["a"], state_names=["q"],
               control_hz=20, physics_hz=100, cameras={"front": "base", "wrist": "hand"},
               controller_classes={"arm": "example.Controller"})
    for views in ({"side": "base"}, {"wrist": "hand", "front": "base"}):
        new = dict(old, cameras=views)
        ms.check_interface(old, new, replay=True)
        with pytest.raises(ValueError, match="相机|cameras"):
            ms.check_interface(old, new)
        for key, value in (("actual_control", "delta"), ("action_names", ["b"]), ("state_names", ["x"]),
                           ("control_hz", 50), ("physics_hz", 200), ("controller_classes", {})):
            with pytest.raises(ValueError, match=key):
                ms.check_interface(old, dict(new, **{key: value}), replay=True)


def test_configuration_keeps_physical_budget_and_resolves_rates():
    from examples.simBenchmarks.ManiSkill import run

    parser = run.build_parser()
    args = parser.parse_args(["--control-hz", "25", "--inference-hz", "7", "--policy", "hold"])
    cfg, _, _ = run.prepare(args, parser, {})
    assert cfg["control_hz"] == 25 and cfg["steps"] == 150 and cfg["inference_hz"] == 7
    assert "refresh" not in cfg
    assert cfg["timing_sources"]["steps"] == "duration"
    args = parser.parse_args(["--control-hz", "25", "--steps", "42", "--policy", "hold"])
    cfg, _, _ = run.prepare(args, parser, {})
    assert cfg["steps"] == 42 and cfg["timing_sources"]["steps"] == "cli"
    args = parser.parse_args(["--inference-hz", "7"])
    with pytest.raises(SystemExit):
        run.prepare(args, parser, {"refresh": 4})
    args = parser.parse_args(["--refresh", "7"])
    with pytest.raises(SystemExit):
        run.prepare(args, parser, {"inference_hz": 7})
    for bad in (dict(inference_hz=60), dict(control_hz=30), dict(action_hz=60),
                dict(camera_hz=51), dict(horizon=False), dict(physics_hz=0)):
        with pytest.raises(SystemExit):
            run.prepare(parser.parse_args([]), parser, bad)


def test_single_action_cli_preflight(tmp_path, capsys):
    from examples.simBenchmarks.ManiSkill import run

    out = tmp_path/"evaluation"
    parser = run.build_parser()
    with pytest.raises(SystemExit) as rejected:
        run.main(["--horizon", "1", "--inference-hz", "5", "--output", str(out)])
    assert rejected.value.code == 2 and "realtime_sync" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        run.prepare(parser.parse_args([]), parser, dict(horizon=1, mode="realtime_async"))
    for args in (["--mode", "step"], ["--mode", "realtime_sync"], ["--inspect"],
                 ["--checkpoint", "with-unknown-fps.pt"], ["--policy", "external"]):
        cfg, _, _ = run.prepare(parser.parse_args(["--horizon", "1", *args]), parser, {})
        assert cfg["horizon"] == 1
    assert not out.exists()


@pytest.mark.parametrize("origin", ["plugin", "checkpoint", "select"])
def test_single_action_rejected_before_recording(tmp_path, monkeypatch, origin):
    from starVLA.simulation.maniskill import collection
    from starVLA.simulation.scheduling import ActionSpec

    def unexpected(*args, **kwargs):
        pytest.fail("策略声明无效时不应开启相机或录制")

    # 模拟只能在重置场景后取得输出频率的插件。
    policy = SimpleNamespace(action_spec=ActionSpec(1, 50, 2))
    env = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(ms, "configure", lambda env, cfg: None)
    monkeypatch.setattr(ms, "Environment", lambda *_: SimpleNamespace(reset=lambda *_: None))
    monkeypatch.setattr(ms, "controller_for", lambda *_: policy)
    monkeypatch.setattr(collection, "load_policy", lambda *_: policy)
    monkeypatch.setattr(collection, "Camera", unexpected)
    monkeypatch.setattr(collection, "native_recorder", unexpected)
    monkeypatch.setattr(collection.recorder, "dataset_writer", unexpected)
    cfg = resolve_config({}, dict(policy="external", action_names=["x", "y"]))
    out = tmp_path/"out"
    out.mkdir()
    if origin == "select":
        (tmp_path/"validation.jsonl").write_text('{"step": 1, "val_l1": 0.1, "model": "best_loss_step_1.pt"}')
        (tmp_path/"best_loss_step_1.pt").touch()
        with pytest.raises(ValueError, match="horizon=1"):
            collection.select_checkpoint(tmp_path, out, cfg, lambda cfg: env)
        assert not (out/"step_1").exists()
        return
    checkpoint = tmp_path/"model.pt" if origin == "checkpoint" else None
    with pytest.raises(ValueError, match="horizon=1"):
        collection.run_series(cfg, lambda cfg: env, out, dataset=tmp_path/"data", checkpoint=checkpoint)
    assert not list(out.iterdir())


def test_config_boundaries_and_replay_without_policy_clock(tmp_path):
    import json
    from examples.simBenchmarks.ManiSkill import run

    parser = run.build_parser()
    for argv in (["--action-hz", "10", "--policy", "pick"], ["--inference-hz", "0"],
                 ["--control-hz", "30"], ["--horizon", "0"], ["--refresh", "0"],
                 ["--inference-hz", "7", "--refresh", "6"]):
        with pytest.raises(SystemExit):
            run.prepare(parser.parse_args(argv), parser, {})
    cfg, _, _ = run.prepare(parser.parse_args(["--inference-hz", "2.5", "--checkpoint", "model.pt"]),
                            parser, {"policy": "pick"})
    assert cfg["inference_hz"] == 2.5 and "refresh" not in cfg
    assert cfg["timing_sources"]["inference_hz"] == "cli"
    archive = tmp_path/"demo.npz"
    raw = dict(cfg, action_hz=10, horizon=50, scheduler="must_not_import:Mock",
               action_spec=dict(horizon=50, action_hz=10))
    np.savez(archive, actions=np.ones((7, 3)), settings=json.dumps(raw), seed=1)
    replay, _, _ = run.prepare(parser.parse_args(["--replay", str(archive)]), parser, {})
    assert replay["mode"] == "step" and replay["refresh"] == 1
    assert not {"action_hz", "action_spec", "inference_hz", "scheduler"}.intersection(replay)
    with pytest.raises(SystemExit):
        run.prepare(parser.parse_args(["--replay", str(archive), "--scheduler", "unknown:Class"]), parser, {})
    with pytest.raises(ValueError, match="Scheduler"):
        run.load_scheduler("numpy:array")
    for key in ("--inference-hz", "--action-hz", "--control-hz", "--horizon", "--refresh"):
        with pytest.raises(SystemExit):
            run.prepare(parser.parse_args(["--replay", str(archive), key, "5"]), parser, {})


def test_duration_tracks_control_overrides():
    from examples.simBenchmarks.ManiSkill.configs import resolve_config
    assert resolve_config({"control_hz": 100}, {})["steps"] == 600
    # 任务 YAML 与命令行的两次覆盖也必须相对任务原定时长换算。
    assert resolve_config({"control_hz": 100}, {"control_hz": 25})["steps"] == 150
    piper = dict(env_id="StarVLA-Tabletop-v1", robot="piper_x", control_hz=50, steps=361)
    assert resolve_config(piper, {"control_hz": 25})["steps"] == 181
    assert resolve_config(piper, {"control_hz": 25, "steps": 90})["steps"] == 90
