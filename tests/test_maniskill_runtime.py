"""验证仿真时序、数据划分与归一化，无需 GPU。"""
from contextlib import closing, contextmanager
import multiprocessing as mp

import numpy as np
import pytest

from starVLA.simulation.runtime import Actions, Clock
from starVLA.simulation.environment import StepResult
from starVLA.simulation.renderer import Camera


def config(mode="realtime_async"):
    return dict(mode=mode, horizon=4, refresh=2, delay_ms=0, physics_hz=500,
                control_hz=50, camera_hz=20, control="pd_ee_delta_pose")


def delta_layout():
    return dict(neutral=[0.]*6+[1.], keep=[False]*6+[True], low=-1., high=1.)


def chunk():
    return np.repeat(np.arange(4, dtype=np.float32)[:, None] / 4, 7, axis=1)


def test_stale_prefix_is_skipped_and_future_replaced():
    policy = Actions(None, config(), delta_layout())
    policy.accept((10, chunk(), 0., .04), 12)
    assert set(policy.queue) == {12, 13}
    np.testing.assert_equal(policy.queue[12][0], chunk()[2])
    assert policy.events[-1]["expired"] == 2
    policy.accept((13, chunk(), .04, .2), 18)
    assert not policy.queue
    policy.close()


def test_sync_keeps_first_action_and_holds_gripper():
    policy = Actions(None, config("realtime_sync"), delta_layout())
    policy.accept((0, chunk(), 0., .06), 3)
    a, source = policy.get({"step": 3})
    assert source == 0
    np.testing.assert_equal(a, chunk()[0])
    policy.queue.clear()
    a, source = policy.get({"step": 4})
    assert source == -1
    np.testing.assert_equal(a, np.zeros(7))
    policy.close()


def test_joint_fallback_retains_absolute_position():
    cfg = dict(config(), control="pd_joint_pos")
    q = np.arange(7, dtype=np.float32) * .4
    layout = dict(neutral=[*q, 1.], keep=[True]*8, low=-np.inf, high=np.inf)
    policy = Actions(None, cfg, layout)
    policy.next_request = 4
    a, source = policy.get(dict(step=0, state=q))
    np.testing.assert_array_equal(a[:7], q)
    assert source == -1 and a[-1] == 1
    policy.close()


def test_blocking_replans_and_rejects_invalid_outputs():
    calls = []
    def predict(obs):
        calls.append(obs["step"])
        return chunk()
    policy = Actions(predict, config("step"), delta_layout())
    for k in range(5):
        a, source = policy.get({"step": k})
        np.testing.assert_equal(a, chunk()[k % 2])
        assert source == k - k % 2
    assert calls == [0, 2, 4]
    policy.policy = lambda obs: np.full((4, 7), np.nan)
    with pytest.raises(ValueError):
        policy.get({"step": 6})
    policy.close()


def test_fractional_camera_period_has_no_drift():
    ticks = []
    clock = Clock(dict(config("step"), camera_hz=30), ticks.append)
    for _ in range(5000):
        clock.finish()
    assert len(ticks) == 300 and ticks[-1] == 5000
    assert set(np.diff(ticks)) == {16, 17}


def test_clock_uses_absolute_deadlines_and_recovers_after_slow_poll(monkeypatch):
    from starVLA.simulation import runtime

    now = 0.
    def advance(dt):
        nonlocal now
        assert dt >= 0
        now += dt

    monkeypatch.setattr(runtime, "perf_counter", lambda: now)
    monkeypatch.setattr(runtime, "sleep", advance)
    calls = []
    def poll():
        calls.append(now)
        advance(.004 if len(calls) == 1 else .0001)

    clock = Clock(config(), None, poll)
    started = []
    for _ in range(11):
        clock.wait()
        started.append(now)
        advance(.0002)
        clock.finish()
    # 第一次收图耗时 4 ms。第二个物理步迟到，之后仍按原时钟推进，不跳步。
    assert started[:4] == pytest.approx([0., .0042, .0044, .006])
    assert clock.applied == pytest.approx(.020)
    assert clock.overruns == 1 and clock.ticks == 11
    assert max(clock.lateness_ms) == pytest.approx(.4)
    assert all(t >= i / 500 - 1e-12 for i, t in enumerate(started))


def test_step_mode_has_no_poll_or_wall_clock_wait(monkeypatch):
    from starVLA.simulation import runtime

    def unexpected(*args):
        pytest.fail("步进模式不应等待实时时钟或轮询相机")

    monkeypatch.setattr(runtime, "sleep", unexpected)
    clock = Clock(config("step"), None, unexpected)
    for _ in range(10):
        clock.wait()
        clock.finish()
    assert clock.applied is not None and clock.lateness_ms == []


class _Scene:
    def __init__(self, result=StepResult()):
        self.result = result
        self.bound = self.closed = False
        self.samples = []
        self.steps = self.value = 0

    def reset(self, seed, options=None):
        self.value = self.steps = 0

    def observe(self):
        return np.array([self.value, self.steps], dtype=np.float32)

    def action_layout(self):
        return dict(neutral=np.zeros(2), keep=[False, True], low=-1., high=1.)

    @contextmanager
    def bind(self, clock, guard):
        self.bound = True
        self.clock = clock
        try:
            yield guard
        finally:
            self.bound = False

    def step(self, action):
        assert action.shape == (2,)
        self.clock.wait()
        self.steps += 1
        self.value = int(action[0])
        self.clock.finish()
        return self.result

    def success(self):
        return True

    def capture_render_state(self, tick):
        self.samples.append(tick)
        return self.value

    def close(self):
        self.closed = True


class _Replica:
    def __init__(self, cfg):
        self.gate = cfg.get("gate")

    def render(self, value, reset, views):
        if value == 1 and self.gate is not None:
            assert self.gate.wait(timeout=15)
        if value < 0:
            raise ValueError("bad snapshot")
        for i, view in enumerate(views):
            view[:] = value+i
        return "native"

    def close(self):
        pass


def _camera_config(mode="realtime_async", **kw):
    return dict(config(mode), size=4, seed=1, cameras={"left": "one", "right": "two"}, **kw)


def test_shared_camera_backpressure_history_and_worker_failure():
    gate = mp.get_context("spawn").Event()
    env = _Scene()
    with closing(Camera(_Replica, _camera_config(gate=gate))) as camera:
        first = camera.reset(env, dict(seed=1))
        assert first["readback"] == "native"
        env.value = 1
        camera.capture(25)
        camera.capture(50)
        assert camera.dropped == 1 and camera.receive() is first
        assert 50 not in env.samples and camera.skipped[0]["tick"] == 50
        gate.set()
        second = camera.receive(True)
        assert second["tick"] == 25
        assert second["captured"] <= second["rendered"] <= second["available"]
        for i in range(2):
            np.testing.assert_array_equal(first["image"][i], i)
            np.testing.assert_array_equal(second["image"][i], i+1)
        camera.blocking = True
        third = camera.reset(env, dict(seed=2))
        assert third["episode_id"] != second["episode_id"]
        assert not camera.pending and len(camera.events) == 1 and camera.dropped == 0
        env.value = -1
        with pytest.raises(RuntimeError, match="bad snapshot"):
            camera.capture(25)
    assert not camera.worker.is_alive()


def test_camera_state_stays_aligned_during_delayed_delivery_and_drops():
    gate = mp.get_context("spawn").Event()
    env = _Scene()
    with closing(Camera(_Replica, _camera_config(gate=gate))) as camera:
        camera.reset(env, dict(seed=1))
        env.value, env.steps = 1, 25
        camera.capture(25)
        env.steps = 50
        camera.capture(50)
        obs = camera.observe(5, 50, "aligned")
        assert obs["state"][1] == 0 and obs["image"][0].max() == 0
        gate.set()
        camera.receive(True)
        env.steps = 60
        obs = camera.observe(6, 60, "aligned")
        assert (obs["state_tick"], obs["state"][1], obs["current_state"][1]) == (25, 25, 60)
        obs = camera.observe(6, 60, "latest")
        assert (obs["state_tick"], obs["state"][1], obs["camera_state"][1]) == (60, 60, 25)
        assert obs["image"][0].min() == 1
        with pytest.raises(RuntimeError, match="未来"):
            camera.observe(1, 10, "latest")
        camera.latest["episode_id"] -= 1
        with pytest.raises(RuntimeError, match="当前回合"):
            camera.observe(7, 70, "aligned")


def test_split_and_normalization_only_use_training_episodes():
    from examples.simBenchmarks.ManiSkill.train import episode_split, stats
    from starVLA.simulation.policy import normalize

    args = ([(0, 5), (5, 10), (10, 15)], 3, .3, 17)
    train, val, rows, held = episode_split(*args)
    assert (train, val, rows, held) == episode_split(*args)
    assert len(val) == 3 and len(train) == 6 and len(rows) == 10
    assert all(i//5 == (i+2)//5 for i in train+val)
    assert not set(rows).intersection(j for i in val for j in range(i, i+3))
    data = np.full((15, 2), 999., dtype=np.float32)
    data[rows] = np.stack((np.arange(10), np.zeros(10)), axis=-1)
    spec = stats(data[rows])
    assert spec["mean"] == [4.5, 0.] and spec["std"][1] > 0
    np.testing.assert_allclose(normalize(normalize(data, spec), spec, inverse=True), data, atol=1e-4)
    with pytest.raises(ValueError):
        episode_split([(0, 10)], 3, .1, 0)


def test_async_requests_expiry_and_overlapping_chunks():
    policy = Actions(lambda obs: chunk(), config(), delta_layout())
    try:
        _, source = policy.get({"step": 0})
        assert source == -1 and policy.requests == 1
        policy.pending.result(timeout=2)
        a, source = policy.get({"step": 2})
        np.testing.assert_array_equal(a, chunk()[2])
        assert source == 0 and policy.requests == 2 and policy.events[0]["expired"] == 2
        policy.pending.result(timeout=2)
        a, source = policy.get({"step": 3})
        np.testing.assert_array_equal(a, chunk()[1])
        assert source == 2 and policy.events[1]["expired"] == 1
    finally:
        policy.close()


def test_replay_rejects_drift_even_if_task_successful(monkeypatch):
    from starVLA.simulation.maniskill import trajectory

    class Env:
        starvla_fixed_horizon = True
        single_action_space = np.empty(7)
        _elapsed_steps = 0

        def _step_action(self, action):
            self.position += .01

        def evaluate(self):
            return {"success": np.array(True)}

    env = Env()
    env.position = 0.  # 原场景在最后一次控制后的关节参考
    monkeypatch.setattr(trajectory, "restore", lambda env, *_: setattr(env, "position", 0.))
    monkeypatch.setattr(trajectory.ms, "state", lambda env: np.full(16, env.position))
    frames = [(dict(current_state=np.zeros(16)), np.zeros(7)) for _ in range(3)]
    result = trajectory.verify(env, 0, None, frames, dict(config(), stop_on_done=False, qdim=9))
    assert not result["replay_success"]
    assert result["replay_joint_max_error"] == pytest.approx(.03)


def test_timing_uses_first_application_and_excludes_unused_chunks():
    from starVLA.simulation.runtime import inference_stats

    events = [dict(step=0, start=1., policy_start=1.040, policy_end=1.042, end=1.043, expired=3),
              dict(step=6, start=1.120, policy_start=1.160, policy_end=1.162, end=1.163, expired=4)]
    controls = [dict(source=-1, applied=1.), dict(source=0, applied=1.060),
                dict(source=0, applied=1.080), dict(source=-1, applied=1.200)]
    stats = inference_stats(events, controls)
    assert stats["accepted"] == 2 and stats["applied_chunks"] == stats["unused_chunks"] == 1
    assert stats["expired"] == 7
    for key, expected in dict(delay_elapsed_ms=40, policy_ms=2, inference_ms=43,
                              ready_to_apply_ms=17, infer_to_apply_ms=60).items():
        assert stats[key]["p50"] == pytest.approx(expected)
    legacy = inference_stats([dict(step=0, start=1., end=1.04, expired=4)], [])
    assert "infer_to_apply_ms" not in legacy and "policy_ms" not in legacy
    assert legacy["inference_ms"]["max"] == pytest.approx(40.)
    assert inference_stats([], [])["applied_chunks"] == 0


def test_injected_delay_is_not_policy_time(monkeypatch):
    from starVLA.simulation import runtime
    now = [0.]
    monkeypatch.setattr(runtime, "perf_counter", lambda: now[0])
    monkeypatch.setattr(runtime, "sleep", lambda dt: now.__setitem__(0, now[0]+dt))

    def predict(obs):
        now[0] += .003
        return chunk()

    actions = Actions(predict, dict(config("step"), delay_ms=40), delta_layout())
    try:
        _, source = actions.get(dict(step=0))
        stats = runtime.inference_stats(actions.events, [dict(source=source, applied=.045)])
        assert stats["inference_ms"]["p50"] == pytest.approx(43.)
        assert stats["policy_ms"]["p50"] == pytest.approx(3.)
        assert stats["ready_to_apply_ms"]["p50"] == pytest.approx(2.)
    finally:
        actions.close()


@pytest.mark.parametrize("mode", ["step", "realtime_sync", "realtime_async"])
def test_generic_episode_uses_robot_layout_and_accounts_for_every_request(mode):
    from starVLA.simulation.evaluator import run_episode

    cfg = _camera_config(mode, steps=10, stop_on_done=False)
    cfg.update(physics_hz=50, control_hz=50, camera_hz=25)
    env = _Scene()
    with closing(env), closing(Camera(_Replica, cfg)) as camera:
        env.reset(42)
        stats, trace, frames = run_episode(env, camera, cfg, lambda obs: np.ones((4, 2), np.float32), 42)
    assert len(frames) == env.steps == stats["step_budget"] == 10
    assert env.closed and not env.bound and not camera.worker.is_alive()
    assert stats["requests"] == stats["accepted"]+stats["unaccepted"]
    assert stats["applied_chunks"] == len({r["source"] for r in trace["control"] if r["source"] >= 0})
    assert stats["accepted"] == stats["applied_chunks"]+stats["unused_chunks"]
    assert stats["frames"] + stats["dropped"] == 6 and stats["success"]
    timing = {(r["episode_id"], r["frame_id"]): r for r in trace["camera"]}
    for row in trace["control"]:
        image = timing[row["episode_id"], row["frame_id"]]
        assert image["captured"] <= image["rendered"] <= image["available"] <= row["observed"]
        assert image["tick"] == row["frame_tick"] <= row["state_tick"] == row["step"]
    if mode == "step":
        assert stats["accepted"] == 5 and stats["holds"] == 0 and not stats["dropped"]
    else:
        assert stats["holds"] >= 1


@pytest.mark.parametrize("result", [StepResult(False, True), StepResult(True, False, True)])
def test_success_termination_and_truncation_are_independent(result):
    from starVLA.simulation.evaluator import run_episode

    cfg = _camera_config("step", steps=10)
    env = _Scene(result)
    with closing(env), closing(Camera(_Replica, cfg)) as camera:
        stats, _, _ = run_episode(env, camera, cfg, lambda obs: np.ones((4, 2)), 42)
    assert stats["steps"] == 1
    assert (stats["success"], stats["terminated"], stats["truncated"]) == (
        result.success, result.terminated, result.truncated)


def test_async_failure_releases_callback_worker_and_thread():
    from threading import current_thread
    from starVLA.simulation.evaluator import run_episode

    workers = []

    def bad_policy(obs):
        workers.append(current_thread())
        raise ValueError("policy failed")

    cfg = _camera_config("realtime_async", steps=10)
    env = _Scene()
    with pytest.raises(ValueError, match="policy failed"):
        with closing(env), closing(Camera(_Replica, cfg)) as camera:
            run_episode(env, camera, cfg, bad_policy, 42)
    assert env.closed and not env.bound and not camera.worker.is_alive()
    assert workers and not any(thread.is_alive() for thread in workers)


def test_dead_renderer_and_stale_delivery_are_errors():
    env = _Scene()
    with closing(Camera(_Replica, _camera_config())) as camera:
        camera.reset(env, dict(seed=1))
        camera.capture(1)
        key, captured, state = camera.pending
        camera.pending = ((key[0]-1, *key[1:]), captured, state)
        with pytest.raises(RuntimeError, match="错序"):
            camera.receive(True)
        camera.worker.terminate()
        camera.worker.join(timeout=3)
        with pytest.raises(RuntimeError, match="意外退出"):
            camera.receive(True)


def test_yield_clock_uses_same_deadlines_and_bounds_poll_window(monkeypatch):
    from starVLA.simulation import runtime
    now = [0.]
    sleeps = []
    yields = []

    def sleep(dt):
        sleeps.append(dt)
        now[0] += dt

    def give_up_slice():
        yields.append(now[0])
        now[0] += .0001

    monkeypatch.setattr(runtime, "perf_counter", lambda: now[0])
    monkeypatch.setattr(runtime, "sleep", sleep)
    monkeypatch.setattr(runtime.os, "sched_yield", give_up_slice, raising=False)
    clock = Clock(dict(config(), clock_wait="yield", physics_hz=100), lambda tick: None)
    clock.wait()
    clock.finish()
    clock.wait()
    assert sleeps == pytest.approx([.008])
    assert yields and min(yields) >= .008 and .010 <= now[0] < .01011
    now[0] = .023
    clock.finish()
    clock.wait()
    assert clock.applied == .023 and clock.overruns == 1
    assert len(sleeps) == 1
    before = len(yields)
    offline = Clock(dict(config("step"), clock_wait="yield"), lambda tick: None)
    offline.finish()
    offline.wait()
    assert len(yields) == before


def test_renderer_options_and_unsupported_readback(monkeypatch):
    from starVLA.simulation import renderer, runtime
    from starVLA.simulation.maniskill import rendering
    from types import SimpleNamespace
    with pytest.raises(ValueError, match="rgb_readback"):
        renderer.Camera(None, dict(config(), rgb_readback="invalid"))
    assert rendering._host_cameras(SimpleNamespace(obs_mode="depth"), ["depth"]) is None
    assert rendering._host_cameras(SimpleNamespace(obs_mode="rgb", num_envs=8), ["front"]) is None
    monkeypatch.delattr(runtime.os, "sched_yield", raising=False)
    with pytest.raises(ValueError, match="sched_yield"):
        Clock(dict(config(), clock_wait="yield"), None)
    with pytest.raises(ValueError, match="clock_wait"):
        Clock(dict(config(), clock_wait="unknown"), None)


def test_rejected_arm_is_not_a_first_application():
    from starVLA.simulation.runtime import inference_stats

    events = [dict(step=i, start=s, end=s+.01, expired=0) for i, s in [(0, 1.), (2, 1.04)]]
    controls = [dict(source=0, applied=1.02, arm_rejected=True),
                dict(source=0, applied=1.04, arm_rejected=False),
                dict(source=2, applied=1.06, arm_rejected=True)]
    stats = inference_stats(events, controls)
    assert stats["applied_chunks"] == stats["unused_chunks"] == 1
    assert stats["dispatched_chunks"] == 2 and stats["dispatched_steps"] == 3
    assert stats["infer_to_apply_ms"]["p50"] == pytest.approx(40.)
    assert stats["ready_to_apply_ms"]["p50"] == pytest.approx(30.)
    rejected = inference_stats(events, controls[::2])
    assert rejected["applied_chunks"] == 0 and "infer_to_apply_ms" not in rejected
    assert "ready_to_apply_ms" not in rejected


def test_timeout_reset_and_episode_cache():
    gate = mp.get_context("spawn").Event()
    env = _Scene()
    with closing(Camera(_Replica, _camera_config(gate=gate))) as camera:
        camera.reset(env, dict(seed=1))
        env.value = 1
        camera.capture(25)
        camera.timeout = .02
        try:
            with pytest.raises(TimeoutError, match="超时"):
                camera.receive(True)
        finally:
            gate.set()
        camera._reply.result(timeout=10)
        with pytest.raises(TimeoutError, match="迟到"):
            camera.receive()
        camera.timeout = 10.
        env.value = 5
        frame = camera.reset(env, dict(seed=2))
        assert camera.episode == frame["episode_id"] == 1 and frame["tick"] == 0
        assert np.all(frame["image"][0] == 5) and frame["camera_state"][0] == 5
        assert len(camera.events) == 1 and camera.events[0]["episode_id"] == 1


def test_warmup_never_advances_a_script_and_does_not_reset_physics():
    from starVLA.simulation.evaluator import run_episode

    cfg = _camera_config("step", steps=3)
    ctrl = []

    def policy(obs):
        ctrl.append(obs["step"])
        return np.ones((4, 2))

    with closing(_Scene()) as env, closing(Camera(_Replica, cfg)) as camera:
        env.reset(42)
        env.steps = 5
        run_episode(env, camera, cfg, policy, 42, warmup=True)
        assert ctrl == [0, 2] and env.steps == 8


def test_physics_hook_restores_class_methods_after_failure():
    from starVLA.simulation.maniskill import clock_hooks

    class Env:
        def _before_simulation_step(self):
            raise RuntimeError("callback failed")

        def _after_simulation_step(self):
            pass

    env = Env()
    with pytest.raises(RuntimeError, match="callback failed"):
        with clock_hooks(env, Clock(config("step"), None)):
            env._before_simulation_step()
    assert not vars(env)


@pytest.mark.parametrize("alignment", ["aligned", "latest"])
def test_observations_own_backend_scratch_buffer(alignment):
    from starVLA.simulation.evaluator import run_episode

    class ReusingScene(_Scene):
        def __init__(self):
            super().__init__()
            self.scratch = np.empty(2, dtype=np.float32)

        def observe(self):
            self.scratch[:] = (self.value, self.steps)
            return self.scratch

    cfg = _camera_config("step", steps=3, alignment=alignment)
    cfg.update(physics_hz=50, control_hz=50, camera_hz=50)
    with closing(ReusingScene()) as env, closing(Camera(_Replica, cfg)) as camera:
        _, _, frames = run_episode(env, camera, cfg, lambda obs: np.ones((4, 2)), 42)
        env.scratch[:] = -1
    for key in ("current_state", "state", "camera_state"):
        assert [obs[key][1] for obs, _ in frames] == [0, 1, 2]


class _DelayedStartup(_Replica):
    def __init__(self, cfg):
        super().__init__(cfg)
        cfg["ready"].set()
        assert self.gate.wait(timeout=3)

    def render(self, packet, reset, views):
        return super().render(packet[0], reset, views)


def _pause_after_handshake(pipe, factory, cfg, buffer):
    # 就绪后仍可能停读。模拟正常握手后读端被抢占，确保 2 MiB 的 send 本身也受限。
    pipe.send(None)
    cfg["ready"].set()
    cfg["gate"].wait(timeout=3)
    pipe.close()


@pytest.mark.parametrize("mode", ["step", "realtime_async"])
@pytest.mark.parametrize("handshake", [False, True])
def test_large_snapshot_timeout_includes_startup_and_send(mode, handshake, monkeypatch):
    """在真实双工管道的握手前、后分别停读，控制线程都应在期限内退出。"""
    from starVLA.simulation import renderer
    from time import perf_counter
    from threading import enumerate as threads

    ctx = mp.get_context("spawn")
    ready, gate = ctx.Event(), ctx.Event()
    cfg = _camera_config(mode, gate=gate, ready=ready, render_timeout_s=.05)
    env = _Scene()
    env.capture_render_state = lambda tick: bytearray(2 * 1024 * 1024)
    if handshake:
        monkeypatch.setattr(renderer, "_render", _pause_after_handshake)
    with closing(Camera(_DelayedStartup, cfg)) as camera:
        assert ready.wait(15)
        start = perf_counter()
        try:
            with pytest.raises(TimeoutError, match="超时"):
                camera.reset(env, dict(seed=1))
            assert perf_counter()-start < 1
            assert camera.pending is not None
        finally:
            gate.set()
    assert not camera.worker.is_alive()
    assert not any(t.name.startswith("simulation-render") for t in threads())


@pytest.mark.parametrize("mode", ["step", "realtime_sync", "realtime_async"])
def test_trace_recomputes_deadlines_and_effective_rates(mode):
    from starVLA.simulation.evaluator import run_episode
    cfg = _camera_config(mode, steps=19, delay_ms=3, inference_hz=7)
    del cfg["refresh"]
    cfg.update(physics_hz=100, control_hz=50, camera_hz=25)
    env = _Scene()

    def two_substeps(action):
        env.steps += 1
        for _ in range(2):
            env.clock.wait()
            env.clock.finish()
        return env.result

    env.step = two_substeps
    with closing(env), closing(Camera(_Replica, cfg)) as camera:
        stats, trace, frames = run_episode(env, camera, cfg, lambda obs: np.ones((4, 2)), 16)
    assert len(frames) == 19
    assert stats["request_slots"] == stats["requests"]+stats["missed_requests"] == 3
    assert stats["requests"] == stats["completed_requests"] + stats["inflight_at_end"]
    assert len(trace["requests"]) == stats["requests"]
    assert len(trace["inference"]) == stats["accepted"] <= stats["completed_requests"]
    assert stats["requested_hz"] == pytest.approx(stats["requests"]/stats["sim_seconds"])
    assert stats["applied_hz"] == pytest.approx(stats["applied_chunks"]/stats["sim_seconds"])
    for event in trace["inference"]:
        assert event["submitted"] <= event["start"] <= event["policy_start"] <= event["policy_end"] <= event["end"]
    for row in trace["control"]:
        if row["source"] == -1:
            assert row["action_index"] is None
        else:
            source = next(event for event in trace["inference"] if event["step"] == row["source"])
            assert 0 <= row["action_index"] == row["step"]-source["origin"] < 4
    if mode == "step":
        assert not trace["physics"]["started"] and stats["control_overruns"] is None
    else:
        assert stats["cpu_process_s"] >= stats["cpu_control_s"] >= 0.
        assert stats["control_late_ms"]["max"] >= 0.
        starts, ends = (np.array(trace["physics"][k]) for k in ("started", "ended"))
        assert len(starts) == len(ends) == 38
        assert np.all(ends >= starts)
        assert np.allclose(starts[::2], [r["applied"] for r in trace["control"]], rtol=0, atol=1e-9)
        late = ends - (trace["start"]+np.arange(1, 39)/100)
        assert (late > 0).sum() == stats["physics_overruns"]
        assert stats["physics_late_ms"]["p95"] == pytest.approx(np.percentile(late.clip(0.)*1000, 95))
        assert stats["control_overruns"] == sum(
            r["end"] > trace["start"]+(r["step"]+1)/50 for r in trace["control"])
        assert stats["camera_interval_ms"]["p50"] > 0 and stats["queue_ms"]["p50"] >= 0


def test_stop_with_inflight_and_reset_cannot_leak():
    from starVLA.simulation.evaluator import run_episode
    cfg = _camera_config("realtime_async", steps=2, delay_ms=10000)
    cfg.update(physics_hz=50, control_hz=50, camera_hz=25)
    with closing(_Scene()) as env, closing(Camera(_Replica, cfg)) as camera:
        def predict(obs):
            return np.full((4, 2), .6)

        stats, trace, _ = run_episode(env, camera, cfg, predict, 1)
        assert stats["holds"] == 2 and stats["inflight_at_end"] == stats["requests"] == 1
        assert stats["completed_requests"] == stats["accepted"] == 0
        assert trace["requests"][0]["status"] == "cancelled"
        env.reset(2)
        stats, trace, _ = run_episode(env, camera, dict(cfg, mode="step", delay_ms=0), predict, 2)
        assert stats["accepted"] == 1 and stats["holds"] == 0
        assert [r["action_index"] for r in trace["control"]] == [0, 1]


def test_hybrid_wait_targets_second_half_without_advancing_physics(monkeypatch):
    from starVLA.simulation import runtime
    now = [0.]
    sleeps = []

    def wait(dt):
        sleeps.append(dt)
        now[0] += dt

    monkeypatch.setattr(runtime, "perf_counter", lambda: now[0])
    monkeypatch.setattr(runtime, "sleep", wait)
    monkeypatch.setattr(runtime.os, "sched_yield", lambda: now.__setitem__(0, now[0]+.00005), raising=False)
    clock = Clock(dict(config(), clock_wait="hybrid"), None)
    for k in range(10):
        clock.wait()
        assert k/500 <= now[0] < k/500+.000051
        clock.finish()
    assert len(sleeps) == 4
    np.testing.assert_allclose(sleeps, [.002]*4, rtol=0, atol=1e-12)
    assert len(clock.started) == len(clock.ended) == 10


def test_episode_seed_resets_after_model_warmup():
    from starVLA.simulation.evaluator import run_episode

    cfg = _camera_config("step", steps=3)
    events = []

    def policy(obs):
        events.append(("predict", obs["step"]))
        return np.ones((4, 2))

    policy.supports_warmup = True
    policy.reset = lambda: events.append(("reset", None))
    policy.set_episode_seed = lambda seed: events.append(("seed", seed))
    with closing(_Scene()) as env, closing(Camera(_Replica, cfg)) as camera:
        env.reset(17)
        run_episode(env, camera, cfg, policy, 17, warmup=True)
    assert events == [("predict", 0), ("reset", None), ("seed", 17), ("predict", 0), ("predict", 2)]
