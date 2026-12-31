"""固定锚点、控制器和离线运动学回归。物理回放单独使用 Phase 0 示例。"""
import json
import os
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy")
from starVLA.simulation import maniskill as ms
from starVLA.simulation.robot.action import (
    ActionCodec, ActionFormat, CommandGuard, describe, native_targets, validate_spec,
)
from starVLA.simulation.robot.embodiment import embodiment
from starVLA.simulation.robot.kinematics import (
    Kinematics, inverse, pose_matrix, pose_vector, rotation_labels, rotation_matrix, transform,
)
from starVLA.simulation.runtime import Actions


def robot(uid):
    if uid != "piper_x":
        pytest.importorskip("mani_skill")
    r = embodiment(uid)
    if not r.urdf.exists():
        pytest.skip("请先准备本体资产")
    return r


def sample(r):
    q = r.limits[:, :2].mean(axis=1)
    return np.r_[q, r.finger_targets(.25), [.35, -.15, .4], [.5, .5, .5, .5]]


BASE = [.3, -.2, .1, .7071067811865476, 0., 0., .7071067811865476]
ROBOTS = ["panda_wristcam", "piper_x"]


@pytest.mark.parametrize("uid", ROBOTS)
def test_spec_and_finger_signs(uid):
    r = robot(uid)
    data = describe(r, "pd_joint_pos", 50, BASE)
    assert validate_spec(data, uid, "pd_joint_pos", 50) == r
    assert data["dt"] == .02
    bad = deepcopy(data)
    bad["robot"]["arm"][:2] = bad["robot"]["arm"][1::-1]
    with pytest.raises(ValueError):
        validate_spec(bad, uid, "pd_joint_pos", 50)
    with pytest.raises(ValueError):
        ActionCodec(bad, ActionFormat("joint"))
    with pytest.raises(ValueError):
        validate_spec(data, uid, "pd_ee_delta_pose", 50)
    with pytest.raises(ValueError):
        validate_spec(data, uid, "pd_joint_pos", 25)
    full = .08 if uid == "panda_wristcam" else .10
    width = np.array([0., full/2, full])
    targets = r.finger_targets(r.gripper_command(width))
    np.testing.assert_allclose(r.opening(targets), width, atol=1e-8)
    np.testing.assert_allclose(targets[:, 1], r.mimic*targets[:, 0])
    np.testing.assert_allclose(r.opening(r.finger_targets([-2, 2])), [0, full], atol=1e-8)
    with pytest.raises(ValueError):
        r.finger_targets(np.nan)
    np.testing.assert_allclose(r.flange_from_tcp[2, 3], .1034 if r.dof == 7 else .1345)
    np.testing.assert_allclose(inverse(r.flange_from_tcp) @ r.flange_from_tcp, np.eye(4), atol=1e-12)


@pytest.mark.parametrize("kind", ["rotvec", "rotation_6d", "quat_wxyz", "euler_xyz"])
def test_rotation_conventions(kind):
    vectors = np.array([[0., 0., 0.], [np.pi-1e-7, 0., 0.], [-.3, .1, 1.1]])
    rot = rotation_matrix(vectors, "rotvec")
    np.testing.assert_allclose(rotation_matrix(rotation_labels(rot, kind), kind), rot, atol=1e-7)
    q = rotation_labels(rot, "quat_wxyz")
    np.testing.assert_allclose(rotation_matrix(-q, "quat_wxyz"), rot, atol=1e-7)
    with pytest.raises(ValueError):
        rotation_matrix([1, 0, 0, 2, 0, 0], "rotation_6d")


@pytest.mark.parametrize("uid", ROBOTS)
@pytest.mark.parametrize("space", ["joint", "eef"])
@pytest.mark.parametrize("rep", ["absolute", "relative"])
def test_physical_action_windows_and_invalid_inputs(uid, space, rep):
    r = robot(uid)
    fmt = ActionFormat(space, rep)
    spec = describe(r, fmt.controller, 50, BASE)
    codec = ActionCodec(spec, fmt)
    state = sample(r)
    x = np.tile(state, (77, 1))
    x[:, 0] += np.arange(len(x))*.001
    x[:, r.qdim] += np.arange(len(x))*.001
    rng = np.random.default_rng(7)
    raw = rng.uniform(-.3, .3, (len(x), r.dof+1 if space == "joint" else 7))
    if space == "joint":
        raw[:, :-1] = x[:, :r.dof] + raw[:, :-1]*.01
    original = raw.copy()
    targets = native_targets(spec, x, raw)
    np.testing.assert_array_equal(raw, original)
    for h in (10, 24, 50):
        ix = np.arange(7)[:, None]+np.arange(h)
        labels = codec.encode(targets[ix], x[:7])
        decoded = codec.decode(labels, x[:7])
        np.testing.assert_allclose(decoded, targets[ix], atol=1e-7)
        np.testing.assert_allclose(codec.control(decoded[2, 4], x[6]), raw[6], atol=1e-7)
        np.testing.assert_allclose(labels[..., -1], raw[ix, -1])
        if rep == "relative":
            assert not np.allclose(labels[2, 4], labels[3, 3])
    binary = ActionCodec(spec, ActionFormat(space, rep, gripper="binary"))
    np.testing.assert_array_equal(binary.encode(targets, state)[:, -1], np.where(raw[:, -1] > 0, 1, -1))
    with pytest.raises(ValueError):
        codec.decode(np.full((2, codec.dim), np.nan), state)
    with pytest.raises(ValueError):
        codec.decode(np.zeros((2, codec.dim+1)), state)
    with pytest.raises(ValueError):
        codec.encode(targets, x)
    guard = CommandGuard(codec)
    with pytest.raises(ValueError):
        guard.command(np.full(codec.target_dim, np.inf), state)
    if space == "joint":
        bad = targets[0].copy()
        bad[0] = r.limits[0, 1]+.2
        assert guard.command(bad, state) is None and guard.counts["joint_limit"] == 1
        bad[0] = state[0]+.5
        limited = guard.command(bad, state)
        assert limited[0] == pytest.approx(state[0]+r.limits[0, 2]/50)
        assert guard.counts["velocity_limited"] == 1
    else:
        far = targets[0].copy()
        far[0] += 2
        assert np.max(np.abs(guard.command(far, state))) <= 1.
        assert guard.counts["delta_limited"] == 1
    assert np.isfinite(guard.command(targets[0], state)).all()


@pytest.mark.parametrize("uid", ROBOTS)
def test_relative_frames_and_delayed_replacement(uid):
    r = robot(uid)
    s = describe(r, "pd_ee_delta_pose", 50, BASE)
    x = sample(r)
    ref = inverse(pose_matrix(s["world_from_base"])) @ pose_matrix(x[r.qdim:])
    dp = np.array([.02, .01, -.01])
    inc = rotation_matrix([.05, -.01, .02], "rotvec")
    goal = transform(ref[:3, 3]+dp, inc @ ref[:3, :3])
    t = np.r_[pose_vector(goal), -.4]
    block = np.tile(t, (6, 1))
    base = ActionCodec(s, ActionFormat("eef"))
    tool = ActionCodec(s, ActionFormat("eef", frame="tool"))
    original = base.encode(block, x)
    np.testing.assert_allclose(original[0, :3], dp)
    np.testing.assert_allclose(rotation_matrix(original[0, 3:9], "rotation_6d"), inc, atol=1e-7)
    local = tool.encode(block, x)
    np.testing.assert_allclose(local[0, :3], ref[:3, :3].T @ dp)
    np.testing.assert_allclose(tool.decode(local, x), block, atol=1e-7)
    np.testing.assert_allclose(pose_matrix(block[0, :7]), ref @ (inverse(ref) @ goal), atol=1e-7)

    def policy(obs):
        return original

    policy.codec = base
    cfg = dict(mode="realtime_async", control=s["controller"], delay_ms=0, horizon=6, refresh=6)
    layout = dict(neutral=[0.]*6 + [1.], keep=[False]*6 + [True], low=-1., high=1.)
    actions = Actions(policy, cfg, layout)
    try:
        obs = dict(step=1, state_tick=5, state=x)
        result = actions.infer(obs)
        actions.accept(result, 4)
        moved = x.copy()
        moved[r.qdim+1] += .01
        action, source = actions.get(dict(step=4, state=x, current_state=moved))
        assert source == 1 and actions.events[-1]["expired"] == 3
        assert actions.events[-1]["anchor_tick"] == 5
        np.testing.assert_allclose(action, base.control(t, moved), atol=1e-6)
        actions.accept(actions.infer(dict(step=5, state_tick=50, state=moved)), 5)
        action, source = actions.get(dict(step=5, current_state=moved))
        assert source == 5 and actions.events[-1]["anchor_tick"] == 50
        np.testing.assert_allclose(action, base.control(t, x), atol=1e-6)
        actions.queue.clear()
        held, source = actions.get(dict(step=6))
        np.testing.assert_allclose(held, [0]*6+[-.4])
        assert source == -1
    finally:
        actions.close()


@pytest.mark.parametrize("uid", ROBOTS)
def test_native_delta_reference_and_grip(uid):
    r = robot(uid)
    x = np.tile(sample(r), (2, 1))
    x[1, 0] += .003
    a = np.tile([.1]+[0.]*(r.dof-1)+[.65], (2, 1))
    measured = native_targets(describe(r, "pd_joint_delta_pos", 50, BASE), x, a)
    previous = native_targets(describe(r, "pd_joint_target_delta_pos", 50, BASE), x, a)
    assert measured[1, 0]-x[0, 0] == pytest.approx(.013)
    assert previous[1, 0]-x[0, 0] == pytest.approx(.020)
    np.testing.assert_allclose(measured[:, -1], .65)
    a = np.tile([.1, 0, 0, 1., 1., 1., -.5], (2, 1))
    previous = native_targets(describe(r, "pd_ee_target_delta_pose", 50, BASE), x, a)
    measured = native_targets(describe(r, "pd_ee_delta_pose", 50, BASE), x, a)
    np.testing.assert_allclose(previous[1, :3]-measured[1, :3], [.01, 0, 0], atol=1e-8)
    delta = rotation_matrix(np.full(3, -.1/np.sqrt(3)), "euler_xyz")
    np.testing.assert_allclose(pose_matrix(previous[1, :-1])[:3, :3],
                               delta @ pose_matrix(measured[1, :-1])[:3, :3], atol=1e-7)


@pytest.mark.parametrize("uid", ROBOTS)
def test_fk_ik_offline_guards(uid):
    pytest.importorskip("sapien")
    r = robot(uid)
    kin = Kinematics(r)
    q = sample(r)[:r.dof]
    t = kin.fk(q)
    assert kin.ik(t, q, timeout_ms=0.).reason == "timeout"
    with pytest.raises(ValueError):
        kin.fk(np.zeros(r.dof+1))
    with pytest.raises(ValueError):
        kin.ik(np.full((4, 4), np.nan), q)
    with pytest.raises(ValueError):
        kin.ik(np.diag([1., 1., -1., 1.]), q)
    assert kin.ik(t, r.limits[:, 1]+.1).reason == "initial_limit"
    singular = np.array(
        [1.532674509, -6.66e-9, 1.8868164, -.30876812355, -2.65857283, 3.7025, 1.46097039]
        if r.dof == 7 else [1.3150963, 2.41227423, -2.838079805, -.145673318, -.37548015, 2.44712204])
    reject = kin.ik(kin.fk(singular), singular)
    assert reject.q is None and reject.reason == "singular"
    far = t.copy()
    far[0, 3] = 6.
    assert kin.ik(far, q).q is None
    close = kin.fk(q+.03)
    assert kin.ik(close, q, dt=.0001).reason == "velocity"
    result = kin.ik(close, q)
    assert result.reason == "ok"
    assert result.translation_m < .0002 and result.angle_rad < np.deg2rad(.02)
    # 构造关节接近边界但物理可达的样例，验证裸逆解不能直接下发。
    seed, goal = (
        ([-.1142, -1.7608, -2.7237, -1.5842, 2.8581, 3.3735, -1.993],
         [-.2713, -1.7297, -2.7414, -1.4738, 2.8963, 3.3593, -1.8898]) if r.dof == 7 else
        ([-.5092, 2.6917, -2.3009, .6195, 1.5513, 1.6867],
         [-.3404, 2.6562, -2.422, .5595, 1.5523, 1.8637]))
    target = kin.fk(goal)
    assert kin.ik(target, seed, bounded=False).reason == "joint_limit"
    retry = kin.ik(target, seed, timeout_ms=500)
    assert retry.bounded and retry.reason == "ok"
    assert ((r.limits[:, 0] <= retry.q) & (retry.q <= r.limits[:, 1])).all()


def test_ik_warmup_only_queries_native_solver():
    torch = pytest.importorskip("torch")
    from starVLA.simulation.maniskill.environment import _warmup_ik

    pose = object()
    measured = torch.arange(8, dtype=torch.float32).reshape(1, -1)
    calls = []

    def solve(*, pose, q0, is_delta_pose, current_pose, solver_config):
        calls.append((pose, current_pose, is_delta_pose, solver_config))
        torch.testing.assert_close(q0, measured)
        q0.zero_()  # 即使第三方求解器修改工作向量，也不能改实测关节。
        return torch.zeros((1, 6))

    arm = SimpleNamespace(ee_pose_at_base=pose, articulation=SimpleNamespace(get_qpos=lambda: measured),
                          kinematics=SimpleNamespace(compute_ik=solve),
                          config=SimpleNamespace(delta_solver_config={"type": "test"}))
    assert _warmup_ik(arm) is True
    assert calls == [(pose, pose, False, {"type": "test"})]
    assert measured[0, -1] == 7
    arm.kinematics.compute_ik = lambda **kwargs: None
    assert _warmup_ik(arm) is False
    arm.kinematics.compute_ik = lambda **kwargs: torch.tensor([[float("nan")]])
    assert _warmup_ik(arm) is False


def test_native_solver_guard_is_scoped(monkeypatch):
    torch = pytest.importorskip("torch")
    r = robot("piper_x")
    cfg = describe(r, "pd_ee_delta_pose", 50, BASE)
    guard = CommandGuard(ActionCodec(cfg, ActionFormat("eef")))
    q = torch.tensor(sample(r)[:r.dof])[None, :]

    class Solver:
        def compute_ik(self, value):
            return value

    solver = Solver()
    arm = SimpleNamespace(kinematics=solver, qpos=q)
    env = SimpleNamespace(agent=SimpleNamespace(controller=SimpleNamespace(controllers={"arm": arm})))
    with pytest.raises(RuntimeError, match="中断"):
        with ms.guarded_ik(env, guard):
            assert solver.compute_ik(None) is None
            assert solver.compute_ik(q*np.nan) is None
            assert solver.compute_ik(q+10) is None
            np.testing.assert_allclose(solver.compute_ik(q).numpy(), q.numpy())
            raise RuntimeError("中断")
    assert guard.counts == {"ik_failed": 1, "ik_nonfinite": 1, "joint_limit": 1}
    assert "compute_ik" not in vars(solver)
    assert solver.compute_ik(q) is q

    # 归档回放没有模型对象，必须从元数据恢复限速器，且逐回合复位。
    params = dict(ik_guard_version=1, robot_spec=cfg, actual_control=cfg["controller"])
    expected = q + torch.tensor(r.limits[:, 2]*cfg["dt"])
    for _ in range(2):
        with ms.guarded_ik(env, cfg=params) as replay:
            np.testing.assert_allclose(solver.compute_ik(q+.3).numpy(), expected.numpy())
            assert replay.counts == {"velocity_limited": 1}
            assert solver.compute_ik(None) is None and replay.last is None
            np.testing.assert_allclose(solver.compute_ik(q).numpy(), q.numpy())
    with monkeypatch.context() as patch:
        import time
        clock = iter([0., .03])
        patch.setattr(time, "perf_counter", lambda: next(clock))
        with ms.guarded_ik(env, guard):
            guard.begin_step()
            assert solver.compute_ik(q) is None
            assert guard.events == ["ik_timeout"] and guard.rejected
    guard.begin_step()
    assert not guard.rejected and not guard.events and guard.counts["ik_timeout"] == 1
    with pytest.raises(ValueError):
        with ms.guarded_ik(env, cfg=dict(params, ik_guard_version=2)):
            pytest.fail("不应执行未知的 IK 保护版本")


def test_same_size_different_robot_and_legacy_units():
    # 两种七维命令分属不同本体和控制器，不应根据长度推断语义。
    panda = describe(robot("panda_wristcam"), "pd_ee_delta_pose", 50, BASE)
    piper = describe(robot("piper_x"), "pd_joint_pos", 50, BASE)
    with pytest.raises(ValueError):
        validate_spec(panda, "piper_x", "pd_joint_pos", 50)
    with pytest.raises(ValueError):
        validate_spec(piper, "panda_wristcam", "pd_ee_delta_pose", 50)
    with pytest.raises(ValueError):
        CommandGuard(ActionCodec(piper, ActionFormat("eef")))
    with pytest.raises(ValueError):
        rotation_matrix([0., 0., 0.], "xyz_degrees")


def test_delayed_xyz_example():
    r = robot("panda_wristcam")
    spec = describe(r, "pd_ee_delta_pose", 50, [0, 0, 0, 1, 0, 0, 0])
    codec = ActionCodec(spec, ActionFormat("eef"))
    x = sample(r)
    x[r.qdim] = .30
    targets = np.tile(np.r_[x[r.qdim:], -.5], (4, 1))
    targets[:, 0] = [.31, .32, .34, .35]
    labels = codec.encode(targets, x)
    np.testing.assert_allclose(labels[:, 0], [.01, .02, .04, .05])
    delayed = x.copy()
    delayed[r.qdim] = .315
    decoded = codec.decode(labels, x)
    assert codec.control(decoded[2], delayed)[0]*spec["scale"] == pytest.approx(.025)


def _run_targets(env, cfg, codec, targets, seed):
    """用真实动作队列执行已知物理目标，逐步反馈实测状态，不写回参考轨迹。"""
    def policy(obs):
        idx = np.minimum(np.arange(cfg["horizon"])+obs["step"], len(targets)-1)
        return codec.encode(targets[idx], obs["state"])

    policy.codec = codec
    env.reset(seed=seed)
    ms.check_base(env, cfg)
    initial = env.get_state().cpu().numpy().copy()
    frames = []
    actions = Actions(policy, cfg, ms.action_layout(env, cfg))
    try:
        with ms.guarded_ik(env, actions.guard):
            for k in range(len(targets)):
                x = ms.state(env)
                obs = dict(step=k, state=x, state_tick=k*cfg["physics_hz"]//cfg["control_hz"], current_state=x)
                action, source = actions.get(obs)
                assert source >= 0 and np.isfinite(action).all()
                frames.append((obs, action))
                ms.step(env, action, cfg)
    finally:
        actions.close()
    assert env.evaluate()["success"].item()
    assert set(actions.guard.counts) <= {"velocity_limited"}
    if codec.fmt.space == "eef":
        from starVLA.simulation.maniskill.trajectory import verify
        replay = verify(env, seed, initial, frames, dict(cfg, ik_guard_version=1))
        assert replay["replay_success"], replay
    return np.stack([o["state"] for o, _ in frames]), dict(actions.guard.counts)


@pytest.mark.skipif(os.getenv("STARVLA_TEST_PHYSICS") != "1", reason="需要 ManiSkill 和 Vulkan")
@pytest.mark.parametrize("name,folder", [("panda", "feedback"), ("piper_x", "piper_x")])
@pytest.mark.parametrize("space", ["joint", "eef"])
def test_control_matrix(name, folder, space):
    """每个本体和动作空间均执行两种表示、两个种子。缺少本地示范时显式跳过。"""
    import yaml
    from examples.simBenchmarks.ManiSkill import tasks
    from examples.simBenchmarks.ManiSkill.configs import CONFIG_DIR, resolve_config

    dataset = Path(os.getenv("STARVLA_TEST_DEMOS", "playground/Datasets/maniskill_io_261227_1634")) / folder
    if not (dataset/"meta/starvla.json").is_file():
        pytest.skip("需要 Phase 0 的 feedback 和 piper_x 示范")
    pq = pytest.importorskip("pyarrow.parquet")
    meta = json.loads((dataset/"meta/starvla.json").read_text())
    table = pq.read_table(dataset/"data", columns=["observation.current_state", "action", "episode_index"])
    state = np.array(table["observation.current_state"].to_pylist())
    raw = np.array(table["action"].to_pylist())
    labels = table["episode_index"].to_numpy()
    assert set(labels) == {0, 1}
    raw_cfg = yaml.safe_load((CONFIG_DIR/f"{name}.yaml").read_text())
    cfg = resolve_config(raw_cfg, dict(mode="step", control=ActionFormat(space).controller))
    env = tasks.make(cfg)
    try:
        ms.configure(env, cfg)
        live = cfg["robot_spec"]
        r = robot(meta["robot_type"])
        spec = describe(r, meta["actual_control"], meta["control_hz"], live["world_from_base"])
        for i in range(2):
            x, a = state[labels == i], raw[labels == i]
            seed = meta["seed"]+i
            native = native_targets(spec, x, a)
            source = ActionCodec(spec, ActionFormat(space))
            targets = source.convert(native, x)
            reference = None
            for rep in ("absolute", "relative"):
                codec = ActionCodec(live, ActionFormat(space, rep))
                code = codec.encode(targets, x[0])
                decoded = codec.decode(code, x[0])
                np.testing.assert_allclose(decoded, targets, atol=1e-6, rtol=0)
                if live["controller"] == spec["controller"]:
                    recovered = [codec.control(t, y) for t, y in zip(decoded, x, strict=True)]
                    np.testing.assert_allclose(recovered, a, atol=2e-6, rtol=0)
                path, counts = _run_targets(env, cfg, codec, targets, seed)
                np.testing.assert_allclose(path[0], x[0], atol=1e-6, rtol=0)
                tcp = path[:, r.qdim:r.qdim+3]
                mm = np.linalg.norm(tcp-x[:, r.qdim:r.qdim+3], axis=1)*1000
                if reference is None:
                    reference = tcp
                pair = float(np.max(np.linalg.norm(tcp-reference, axis=1))*1000)
                print("MATRIX", json.dumps(dict(robot=r.uid, space=space, representation=rep, seed=seed,
                                                steps=len(x), tcp_mm=np.quantile(mm, [.5, .95, 1]).tolist(),
                                                pair_mm=pair, guard=counts)))
                # 限速会改变专家轨迹，绝对与相对两种表示应给出近似相同的路径。
                assert pair < .1 and mm.max() < 10 and np.median(mm) < 1
    finally:
        env.close()


@pytest.mark.skipif(os.getenv("STARVLA_TEST_PHYSICS") != "1", reason="需要 ManiSkill 和 Vulkan")
@pytest.mark.parametrize("name,mode", [
    (name, mode) for name in ("panda", "piper_x")
    for mode in ("pd_joint_pos", "pd_joint_delta_pos", "pd_ee_delta_pose")
] + [("panda", mode) for mode in ("pd_joint_target_delta_pos", "pd_ee_pose", "pd_ee_target_delta_pose")])
def test_native_controller_target(name, mode):
    """与控制器内部实际收到的目标比对，避免用自己的编码器互相证明。"""
    import yaml
    from examples.simBenchmarks.ManiSkill import tasks
    from examples.simBenchmarks.ManiSkill.configs import CONFIG_DIR, resolve_config

    raw = yaml.safe_load((CONFIG_DIR/f"{name}.yaml").read_text())
    cfg = resolve_config(raw, dict(mode="step", control=mode))
    env = tasks.make(cfg)
    try:
        ms.configure(env, cfg)
        env.reset(seed=23)
        ms.check_base(env, cfg)
        s = cfg["robot_spec"]
        r = robot(s["robot"]["uid"])
        arm = env.agent.controller.controllers["arm"]
        fingers = env.agent.controller.controllers["gripper"]
        zero = ms.action_layout(env, cfg)["neutral"]
        states, commands = [], []
        for i, grip in enumerate((-1., .15, 1.)):
            a = zero.copy()
            if s["space"] == "joint":
                a[:2] += np.array([.002, -.003])*(i+1)
            else:
                a[:3] += [.002, -.003, .001]
                a[3:6] += [.01, .02, -.03] if i == 0 else [-.03, .01, .02]
            a[-1] = grip
            states.append(ms.state(env))
            commands.append(a)
            ms.step(env, a, cfg)
            target = native_targets(s, states, commands)[-1]
            if s["space"] == "joint":
                np.testing.assert_allclose(ms._array(arm._target_qpos), target[:-1], atol=2e-6, rtol=0)
            else:
                actual = pose_matrix(ms._array(arm._target_pose.raw_pose))
                np.testing.assert_allclose(actual, pose_matrix(target[:-1]), atol=2e-6, rtol=0)
            np.testing.assert_allclose(ms._array(fingers._target_qpos), r.finger_targets(grip), atol=1e-6)
        env.reset(seed=23)
        np.testing.assert_allclose(ms.action_layout(env, cfg)["neutral"], zero, atol=1e-6)
    finally:
        env.close()


@pytest.mark.parametrize("column", [False, True])
def test_lerobot_target_columns_and_anchor(column):
    omega = pytest.importorskip("omegaconf").OmegaConf
    from examples.simBenchmarks.ManiSkill.train import physical_targets, window_stats

    r = robot("piper_x")
    spec = describe(r, "pd_joint_pos", 50, BASE)
    x = np.tile(sample(r), (9, 1))
    x[:, 0] += np.arange(len(x))*.01
    a = np.column_stack([x[:, :r.dof]+.001, np.full(len(x), .4)])
    names = list(r.arm + r.fingers) + ["x", "y", "z", "w", "qx", "qy", "qz"]
    commands = list(r.arm) + ["grip"]
    meta = dict(robot_type=r.uid, actual_control=spec["controller"], control_hz=50, robot_spec=spec,
                state_names=names, action_names=commands)
    features = {"observation."+k: dict(dtype="float32", shape=[len(names)], names=None)
                for k in ("state", "current_state", "camera_state")}
    features["observation.state"]["names"] = names
    features["action"] = dict(dtype="float32", shape=[len(commands)], names=commands)
    data = SimpleNamespace(meta=SimpleNamespace(info=dict(robot_type=r.uid), features=features))
    d = dict(fps=50, simulation=meta, action=dict(space="joint"))
    cfg = omega.create(dict(framework={}, datasets=dict(vla_data=d)))
    width = r.opening(x[:, r.dof:r.qdim])
    cols = {"action": a, "observation.current_state": x, "controller.target": a.copy(),
            "observation.gripper_width": width[:, None] if column else width}
    # 模拟相机落后一个物理采样。控制目标由当时状态重建，标签原点取实际请求。
    anchors = x[np.maximum(np.arange(len(x))-1, 0)]
    bounds = [(0, 5), (5, 9)]
    codec, targets = physical_targets(data, cfg, cols, bounds, anchors)
    np.testing.assert_allclose(codec.encode(targets[1:4], anchors[1])[:, 0], [.011, .021, .031])
    before = window_stats(codec, targets, anchors, [0, 1, 2], 3)
    targets[5:] += 100
    assert window_stats(codec, targets, anchors, [0, 1, 2], 3) == before
    cols["controller.target"][5, 0] += 1.
    with pytest.raises(ValueError, match="controller.target"):
        physical_targets(data, cfg, cols, bounds, anchors)
    cols["controller.target"] = a.copy()
    width[0] += .01
    with pytest.raises(ValueError, match="夹爪"):
        physical_targets(data, cfg, cols, bounds, anchors)


@pytest.mark.parametrize("uid", ROBOTS)
def test_float32_limits_and_half_turn_base(uid):
    r = robot(uid)
    angle = float(np.float32(np.pi))
    base = [-.38, 0., 0., np.cos(angle/2), 0., 0., np.sin(angle/2)]
    spec = describe(r, "pd_ee_delta_pose", 50, base)
    codec = ActionCodec(spec, ActionFormat("joint"))
    opposite = deepcopy(spec)
    opposite["world_from_base"][3:] = [-v for v in spec["world_from_base"][3:]]
    assert validate_spec(opposite, uid, spec["controller"], 50) == r
    meta = dict(robot_type=uid, actual_control=spec["controller"], cameras={}, state_names=[],
                action_names=[], robot_spec=spec)
    ms.check_interface(meta, dict(meta, robot_spec=opposite))
    opposite["world_from_base"][0] += .001
    with pytest.raises(ValueError, match="基座"):
        ms.check_interface(meta, dict(meta, robot_spec=opposite))
    opposite["world_from_base"][-1] *= 2.
    with pytest.raises(ValueError):
        validate_spec(opposite, uid, spec["controller"], 50)

    pytest.importorskip("sapien")
    kin = Kinematics(r)
    q = sample(r)[:r.dof]
    q[0] = r.limits[0, 1]
    tcp = kin.fk(q)
    x = np.r_[q, r.finger_targets(.3), pose_vector(pose_matrix(base) @ tcp)][None].astype(np.float32)
    assert x[0, 0] > q[0]  # float32 量化使合法上限略微向外偏移
    native = native_targets(spec, x, np.zeros((1, 7)))
    converted = codec.convert(native, x)[0, :-1]
    assert ((r.limits[:, 0] <= converted) & (converted <= r.limits[:, 1])).all()
    np.testing.assert_allclose(kin.fk(converted), tcp, atol=1e-5)
    for edge, sign in [(0, -1), (1, 1)]:
        q[0] = r.limits[0, edge] + sign*2e-6
        assert kin.ik(tcp, q).reason == "initial_limit"


@pytest.mark.parametrize("uid", ROBOTS)
def test_joint_rejection_preserves_gripper_and_source(uid):
    r = robot(uid)
    x = sample(r)
    spec = describe(r, "pd_joint_pos", 50, BASE)
    q = x[:r.dof].copy()
    bad = np.r_[q, -1.]
    bad[0] = r.limits[0, 1]+.1

    def policy(obs):
        return np.stack([np.r_[q+.001, 1.], bad])

    policy.codec = ActionCodec(spec, ActionFormat("joint", "absolute"))
    layout = dict(neutral=np.r_[q, 1.], keep=np.ones(r.dof+1, bool),
                  low=np.r_[r.limits[:, 0], -1.], high=np.r_[r.limits[:, 1], 1.])
    actions = Actions(policy, dict(mode="step", horizon=2, refresh=3, delay_ms=0), layout)
    try:
        def apply(k):
            actions.guard.begin_step()
            return actions.get(dict(step=k, state=x, current_state=x, state_tick=k))

        good, _ = apply(0)
        rejected, source = apply(1)
        assert source == 0 and actions.guard.rejected and rejected[-1] == -1.
        np.testing.assert_array_equal(rejected[:-1], good[:-1])
        waiting, source = apply(2)
        assert source == -1 and not actions.guard.rejected
        np.testing.assert_array_equal(waiting, rejected)
    finally:
        actions.close()


@pytest.mark.parametrize("field", ["current_state", "camera_state", "action", "state", "controller_classes",
                                   "missing_names", "missing_column", "target"])
def test_training_and_deployment_reject_misordered_layout(field):
    from examples.simBenchmarks.ManiSkill.train import physical_targets
    from starVLA.simulation.policy import checkpoint_codec
    from omegaconf import OmegaConf

    r = robot("piper_x")
    x = sample(r)[None]
    x[0, :2] = [.2, .8]
    a = np.r_[x[0, :r.dof], .5][None]
    mode = "pd_joint_pos"
    names = [f"joint_{i+1}" for i in range(r.qdim)] + ["tcp_x", "tcp_y", "tcp_z", "qw", "qx", "qy", "qz"]
    commands = [f"arm_{i}" for i in range(r.dof)] + ["gripper_0"]
    meta = dict(robot_type=r.uid, actual_control=mode, control_hz=50, robot_spec=describe(r, mode, 50, BASE),
                state_names=names, action_names=commands, cameras={"front": "base_camera"},
                controller_classes={"arm": "joint", "gripper": "mimic"})
    features = {"observation."+k: dict(dtype="float32", shape=[len(names)], names=names.copy())
                for k in ("state", "current_state", "camera_state")}
    features["action"] = dict(dtype="float32", shape=[len(commands)], names=commands.copy())
    data = SimpleNamespace(meta=SimpleNamespace(info=dict(robot_type=r.uid), features=features))
    d = dict(fps=50, simulation=meta, action=dict(space="joint", representation="relative"),
             alignment="aligned" if field == "camera_state" else "latest")
    cfg = OmegaConf.create(dict(framework={}, datasets=dict(vla_data=d)))
    columns = {"action": a, "observation.current_state": x.copy(), "observation.camera_state": x.copy()}
    anchors = columns["observation.camera_state" if field == "camera_state" else "observation.current_state"]
    trained = cfg.datasets.vla_data
    codec, targets = physical_targets(data, cfg, columns, [(0, 1)], anchors)
    np.testing.assert_array_equal(codec.encode(targets, anchors[0])[0, :2], [0., 0.])
    checkpoint_codec(trained, meta)
    if field == "missing_names":
        features["observation.current_state"]["names"] = None
    elif field == "missing_column":
        del features["observation.current_state"]
    elif field == "target":
        fields = list(r.arm)+["gripper"]
        fields[:2] = fields[1::-1]
        features["controller.target"] = dict(dtype="float32", shape=[len(fields)], names=fields)
        columns["controller.target"] = a.copy()
    elif field == "controller_classes":
        trained.simulation.controller_classes.arm = "different"
        with pytest.raises(ValueError, match="controller_classes"):
            checkpoint_codec(trained, meta)
        return
    else:
        key = "action" if field == "action" else "observation."+field
        labels = features[key]["names"]
        labels[:2] = labels[1::-1]
        if key in columns:
            columns[key][:, :2] = columns[key][:, 1::-1]
        if field == "action":
            trained.simulation.action_names = labels
            with pytest.raises(ValueError):
                checkpoint_codec(trained, meta)
        elif field == "state":
            trained.simulation.state_names = labels
            for k in ("observation.current_state", "observation.camera_state"):
                features[k]["names"] = labels
    with pytest.raises(ValueError):
        physical_targets(data, cfg, columns, [(0, 1)], anchors)


def test_native_checkpoint_inherits_only_recorded_guard(tmp_path, monkeypatch):
    import torch
    from omegaconf import OmegaConf
    from starVLA.simulation.policy import load_policy

    class Model:
        def __init__(self, cfg):
            pass

        def load_state_dict(self, weights, strict):
            assert strict

        def to(self, device):
            return self

        def eval(self):
            return self

    monkeypatch.setattr("starVLA.simulation.policy.checkpoint.create_model", Model)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    r = robot("piper_x")
    mode = "pd_ee_delta_pose"
    state_names = [f"joint_{i+1}" for i in range(r.qdim)] + ["tcp_x", "tcp_y", "tcp_z", "qw", "qx", "qy", "qz"]
    env = dict(robot_type=r.uid, actual_control=mode, control_hz=50, robot_spec=describe(r, mode, 50, BASE),
               state_names=state_names, action_names=[f"arm_{i}" for i in range(6)]+["gripper_0"],
               cameras={"front": "base_camera"}, horizon=4, size=96, alignment="latest")
    framework = dict(chunk_size=4, state_dim=len(state_names), action_dim=7, image_size=[96, 96], image_keys=["front"])
    ckpt = tmp_path / "model.pt"
    torch.save({}, ckpt)
    for version in [None, 1, 2]:
        meta, cfg = env.copy(), env.copy()
        if version:
            meta["ik_guard_version"] = version
        data = dict(simulation=meta, alignment="latest", fps=50, stats={"state": {}, "action": {}})
        OmegaConf.save(OmegaConf.create(dict(framework=framework, datasets=dict(vla_data=data))),
                       tmp_path / "config.yaml")
        if version == 2:
            with pytest.raises(ValueError, match="保护"):
                load_policy(ckpt, cfg)
            continue
        policy = load_policy(ckpt, cfg)
        assert getattr(policy, "codec", None) is None and cfg.get("ik_guard_version") == version
        solver = SimpleNamespace(compute_ik=lambda: None)
        arm = SimpleNamespace(kinematics=solver)
        fake = SimpleNamespace(agent=SimpleNamespace(controller=SimpleNamespace(controllers={"arm": arm})))
        with ms.guarded_ik(fake, cfg=cfg) as guard:
            solver.compute_ik()
            if version:
                assert guard.rejected
            else:
                assert guard is None


@pytest.mark.parametrize("fault", ["valid", "action", "current_state", "camera_state", "state",
                                   "missing_control", "empty_controller", "missing_names", "freq",
                                   "robot", "dimension", "dtype", "qpos_order", "qpos_valid",
                                   "control_order", "control_missing_arm", "control_mismatch",
                                   "duplicate_labels", "image_layout", "payload_shape"])
def test_act_validates_native_dataset_without_kinematic_spec(tmp_path, monkeypatch, fault):
    """从真实的训练入口构造小型外接本体或双臂数据，不能从维度猜测列语义。"""
    from omegaconf import OmegaConf
    from examples.simBenchmarks.ManiSkill import train
    lerobot = pytest.importorskip("lerobot.datasets.lerobot_dataset")

    qpos = fault.startswith("qpos")
    ctrl = "position" if qpos else {"arm-0": "position", "arm-1": "position"}
    state, actions = ["q1", "q2"], ["left", "right"]
    spec = dict(robot_type="arm" if qpos else "arm+arm", actual_control=ctrl, qdim=2, control_hz=20,
                state_names=state, action_names=actions, cameras={"front": "base_camera"},
                controller_classes={"arm": "test.Controller"})
    if qpos:
        spec.update(observation="qpos", native_cameras=["base_camera"])

    def vector(labels):
        return dict(dtype="float32", shape=[2], names=list(labels))

    view = "base_camera" if qpos else "front"
    features = {"action": vector(["action_0", "action_1"] if qpos else actions),
                "observation.state": vector(["joint_0", "joint_1"] if qpos else state),
                "observation.images."+view: dict(dtype="video", shape=[4, 4, 3])}
    if not qpos:
        for name in ("current_state", "camera_state"):
            features["observation."+name] = vector(state)
    meta = SimpleNamespace(info=dict(robot_type=spec["robot_type"]), fps=20, features=features,
                           episodes=[dict(dataset_from_index=i, dataset_to_index=i+2) for i in (0, 2)])

    if fault in ("state", "action", "current_state", "camera_state", "qpos_order"):
        key = "action" if fault in ("action", "qpos_order") else "observation."+fault
        features[key]["names"].reverse()
    elif fault == "missing_control":
        del spec["actual_control"]
    elif fault == "empty_controller":
        ctrl["arm-0"] = ""
    elif fault == "control_order":
        spec["actual_control"] = {"arm-0": "position", "other-1": "position"}
    elif fault == "control_missing_arm":
        del ctrl["arm-0"]
    elif fault == "control_mismatch":
        spec["control"] = ["position", "velocity"]
    elif fault == "duplicate_labels":
        spec["action_names"] = features["action"]["names"] = ["same", "same"]
    elif fault == "image_layout":
        spec["cameras"] = {"side": "base_camera"}
    elif fault == "missing_names":
        for key in ("current_state", "camera_state"):
            features["observation."+key]["names"] = None
    elif fault == "freq":
        meta.fps = 50
    elif fault == "robot":
        meta.info["robot_type"] = "other"
    elif fault == "dimension":
        features["action"]["shape"] = [3]
    elif fault == "dtype":
        features["observation.state"]["dtype"] = "uint8"

    class Data:
        def __len__(self):
            return 4

    data = Data()
    data.meta = meta
    columns = {key: np.zeros((4, 2), np.float32) for key in features}
    columns["episode_index"] = np.array([0, 0, 1, 1])
    if fault == "payload_shape":
        columns["action"] = np.zeros((4, 3), np.float32)

    class Table:
        def __getitem__(self, key):
            return columns

    data.hf_dataset = SimpleNamespace(select_columns=lambda keys: SimpleNamespace(with_format=lambda fmt: Table()))
    monkeypatch.setattr(lerobot, "LeRobotDataset", lambda **kw: data)
    monkeypatch.setattr("starVLA.simulation.data.dataset.read_view",
                        lambda *a: np.zeros((4, 4, 4, 3), np.uint8))
    columns.update(index=np.arange(4), frame_index=np.tile([0, 1], 2), timestamp=np.tile([0., .05], 2))
    (tmp_path/"meta").mkdir()
    (tmp_path/"meta/starvla.json").write_text(json.dumps(spec))
    (tmp_path/"meta/replay.jsonl").write_text("".join(
        json.dumps(dict(episode=i, verified=True, steps=2, seed=i))+"\n" for i in (0, 1)))
    cfg = OmegaConf.create(dict(seed=1, framework=dict(chunk_size=2),
                                datasets=dict(vla_data=dict(alignment="latest", validation_fraction=.5))))
    if fault in ("valid", "qpos_valid"):
        assert len(train.Demonstrations(tmp_path, cfg)) == 4
    else:
        with pytest.raises(ValueError):
            train.Demonstrations(tmp_path, cfg)


@pytest.mark.parametrize("uid", ROBOTS)
@pytest.mark.parametrize("space", ["joint", "eef"])
@pytest.mark.parametrize("rep", ["relative", "absolute"])
def test_slow_policy_targets_preserve_rotation_grip_and_duration(uid, space, rep):
    """10 Hz 的目标按 50 Hz 伺服。跟随目标后应重新计算剩余增量，不会重复运动。"""
    from contextlib import closing
    from starVLA.simulation.scheduling import ActionSpec

    robot_model = robot(uid)
    x = sample(robot_model)
    n = robot_model.dof
    fmt = ActionFormat(space, rep)
    spec = describe(robot_model, fmt.controller, 50, BASE)
    codec = ActionCodec(spec, fmt)
    start = inverse(pose_matrix(spec["world_from_base"])) @ pose_matrix(x[-7:])
    t = np.arange(1, 51)*.001
    grip = np.where(t < .025, -.6, .8)[:, None]
    joint = space == "joint"
    if joint:
        targets = np.column_stack([x[:n]+t[:, None], grip])
    else:
        dp = np.stack((t, -.2*t, np.zeros_like(t)), axis=1)
        rot = rotation_matrix(dp*.7, "rotvec") @ start[:3, :3]
        targets = np.column_stack([pose_vector(transform(start[:3, 3]+dp, rot)), grip])
    block = codec.encode(targets, x)

    def predict(obs):
        return block

    predict.action_spec = ActionSpec(50, 10, codec.dim)
    predict.codec = codec
    cfg = dict(mode="step", delay_ms=0, control_hz=50, inference_hz=.2)
    width = n if joint else 6
    layout = dict(neutral=np.r_[x[:n] if joint else np.zeros(6), 1.], keep=[joint]*width+[True],
                  low=-np.inf, high=np.inf)
    y = x.copy()
    with closing(Actions(predict, cfg, layout)) as actions:
        for k in range(250):
            i = k//5
            cmd, source = actions.get(dict(step=k, state=x, current_state=y.copy(), state_tick=k*10))
            assert source == 0 and actions.action_index == i
            assert cmd[-1] == pytest.approx(grip[i, 0])
            if joint:
                y[:n] = cmd[:n]
                np.testing.assert_allclose(y[:n], targets[i, :n], atol=1e-6, rtol=0)
            else:
                if k % 5:
                    np.testing.assert_allclose(cmd[:6], 0., atol=2e-6, rtol=0)
                actual = native_targets(spec, y[None], cmd[None])[0]
                np.testing.assert_allclose(pose_matrix(actual[:7]), pose_matrix(targets[i, :7]),
                                           rtol=0, atol=1e-6)
                y[-7:] = pose_vector(pose_matrix(spec["world_from_base"]) @ pose_matrix(actual[:7]))
        assert not actions.queue and actions.requests == 1 and not actions.guard.counts


@pytest.mark.parametrize("uid", ROBOTS)
def test_model_clock_and_servo_clock_have_different_specs(uid, tmp_path, monkeypatch):
    import torch
    from omegaconf import OmegaConf
    from starVLA.simulation.policy import load_policy

    r = robot(uid)
    mode = "pd_ee_delta_pose"
    names = [f"joint_{i+1}" for i in range(r.qdim)] + ["tcp_x", "tcp_y", "tcp_z", "qw", "qx", "qy", "qz"]
    live = dict(robot_type=uid, control_hz=50, actual_control=mode, physics_hz=500,
                state_names=names, action_names=[f"arm_{i}" for i in range(6)]+["gripper_0"],
                robot_spec=describe(r, mode, 50, BASE), size=32, alignment="latest",
                cameras={"front": "camera"}, horizon=24, timing_sources={"horizon": "default"})
    recorded = dict(live, control_hz=10, robot_spec=describe(r, mode, 10, BASE))
    data = dict(simulation=recorded, action=dict(space="eef"), alignment="latest", fps=10, stats=None)
    fw = dict(chunk_size=50, action_dim=10, state_dim=len(names), image_keys=["front"], image_size=[32, 32])
    ckpt = tmp_path/"model.pt"
    torch.save({}, ckpt)

    class Model:
        def __init__(self, cfg):
            assert cfg.framework.chunk_size == 50

        def load_state_dict(self, weights, strict):
            assert strict

        def to(self, device):
            return self

        def eval(self):
            return self

    monkeypatch.setattr("starVLA.simulation.policy.checkpoint.create_model", Model)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    def save():
        OmegaConf.save(OmegaConf.create(dict(framework=fw, datasets=dict(vla_data=data))), tmp_path/"config.yaml")
    save()
    policy = load_policy(ckpt, live)
    assert policy.action_spec.horizon == live["horizon"] == 50
    assert policy.action_spec.action_hz == live["action_hz"] == 10
    assert policy.codec.spec["dt"] == .02 and live["control_hz"] == 50
    for key, value in (("horizon", 24), ("action_hz", 50)):
        wrong = dict(live, timing_sources={key: "cli"}, **{key: value})
        with pytest.raises(ValueError, match=key):
            load_policy(ckpt, wrong)
    data["fps"] = 5
    save()
    with pytest.raises(ValueError, match="帧率"):
        load_policy(ckpt, live)
    data["fps"] = 10
    del data["action"]
    fw["action_dim"] = 7
    save()
    with pytest.raises(ValueError, match="频率"):
        load_policy(ckpt, live)


@pytest.mark.skipif(os.getenv("STARVLA_TEST_PHYSICS") != "1", reason="需要 ManiSkill 和 Vulkan")
@pytest.mark.parametrize("name", ["panda", "piper_x"])
@pytest.mark.parametrize("space", ["eef", "joint"])
def test_physics_tracking_matches_expanded_targets(name, space):
    """同一条已知目标序列对照逐步解码。检验低频策略不会加快动作或重复叠加增量。"""
    from contextlib import closing
    import yaml
    from examples.simBenchmarks.ManiSkill import tasks
    from examples.simBenchmarks.ManiSkill.configs import CONFIG_DIR, resolve_config
    from starVLA.simulation.runtime import Clock
    from starVLA.simulation.scheduling import ActionSpec

    fmt = ActionFormat(space)
    raw = yaml.safe_load((CONFIG_DIR/f"{name}.yaml").read_text())
    raw.pop("refresh", None)
    raw.pop("horizon", None)
    cfg = resolve_config(raw, dict(mode="step", control=fmt.controller, inference_hz=.2, steps=250))
    with closing(tasks.make(cfg)) as env:
        before = env.get_state().clone()
        elapsed = env.elapsed_steps.clone()
        cfg["ik_warmup_ok"] = False  # 不得沿用归档的预热结果。
        ms.configure(env, cfg)
        if space == "eef":
            assert cfg["ik_warmup_ok"] is True
        else:
            assert "ik_warmup_ok" not in cfg
        np.testing.assert_array_equal(env.get_state().numpy(), before.numpy())
        np.testing.assert_array_equal(env.elapsed_steps.numpy(), elapsed.numpy())
        adapter = ms.Environment(env, cfg)
        adapter.reset(173)
        codec = ActionCodec(cfg["robot_spec"], fmt)
        x = adapter.observe()
        q = x[:codec.robot.dof]
        swing = .024*np.sin(np.linspace(0, 2*np.pi, 50))
        joints = np.tile(q, (50, 1))
        joints[:, 0] += swing
        if space == "eef":
            kin = Kinematics(codec.robot)
            arm = np.array([pose_vector(kin.fk(y)) for y in joints])
        else:
            arm = joints
        goals = np.column_stack((arm, np.where(np.arange(50) < 25, .8, .3)))

        def track(hz):
            adapter.reset(173)
            targets = np.repeat(goals, hz//10, axis=0)
            assert len(targets) == hz*5

            def policy(obs):
                return codec.encode(targets, obs["state"])

            policy.codec = codec
            policy.action_spec = ActionSpec(len(targets), hz, codec.dim)
            clock = Clock(cfg, lambda _: None)
            states, commands = [], []
            with closing(Actions(policy, cfg, adapter.action_layout())) as actor, adapter.bind(clock, actor.guard):
                for k in range(250):
                    actor.guard.begin_step()
                    y = adapter.observe().copy()
                    cmd, src = actor.get(dict(step=k, state=y, current_state=y, state_tick=clock.ticks))
                    assert src == 0 and actor.action_index == k*hz//50
                    assert cmd[-1] == pytest.approx(.8 if k < 125 else .3)
                    adapter.step(cmd)
                    commands.append(cmd)
                    states.append(adapter.observe().copy())
                assert actor.requests == 1 and not actor.queue and not actor.guard.rejections
                assert clock.ticks == 2500 and clock.ticks/clock.hz == 5
            return np.array(states), np.array(commands)

        slow, scmd = track(10)
        full, fcmd = track(50)
        joint_delta = np.max(abs(slow[:, :codec.robot.dof]-full[:, :codec.robot.dof]))
        tcp_delta = np.max(np.linalg.norm(slow[:, -7:-4]-full[:, -7:-4], axis=-1))
        travel = np.ptp(slow[:, 0])
        print("RATE_TRACK", name, space, "joint_rad", joint_delta, "tcp_m", tcp_delta, "range_rad", travel)
        assert travel > .01 and joint_delta < 1e-4 and tcp_delta < 1e-4
        np.testing.assert_allclose(scmd, fcmd, atol=1e-4, rtol=0)
