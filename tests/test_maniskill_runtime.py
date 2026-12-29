"""验证仿真时序、数据划分与归一化，无需 GPU。"""
import numpy as np
import pytest

from starVLA.simulation.runtime import Actions, Clock


def config(mode="realtime_async"):
    return dict(mode=mode, horizon=4, refresh=2, delay_ms=0, physics_hz=500,
                control_hz=50, camera_hz=20, control="pd_ee_delta_pose")


def chunk():
    return np.repeat(np.arange(4, dtype=np.float32)[:, None] / 4, 7, axis=1)


def test_stale_prefix_is_skipped_and_future_replaced():
    policy = Actions(None, config())
    policy.accept((10, chunk(), 0., .04), 12)
    assert set(policy.queue) == {12, 13}
    np.testing.assert_equal(policy.queue[12][0], chunk()[2])
    assert policy.events[-1]["expired"] == 2
    policy.accept((13, chunk(), .04, .2), 18)
    assert not policy.queue
    policy.close()


def test_sync_keeps_first_action_and_holds_gripper():
    policy = Actions(None, config("realtime_sync"))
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
    policy = Actions(None, cfg)
    policy.next_request = 4
    q = np.arange(7, dtype=np.float32) * .4
    a, source = policy.get(dict(step=0, state=q))
    np.testing.assert_array_equal(a[:7], q)
    assert source == -1 and a[-1] == 1
    policy.close()


def test_blocking_replans_and_rejects_invalid_outputs():
    calls = []
    def predict(obs):
        calls.append(obs["step"])
        return chunk()
    policy = Actions(predict, config("step"))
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


class _FakeScene:
    def __init__(self, cfg, camera=False):
        self.gate = cfg["gate"]
        self.value = 0

    def reset(self, seed):
        self.value = 0

    def get_state(self):
        import torch
        return torch.tensor([self.value])

    def set_state(self, state):
        self.value = int(state.item())

    def _get_obs_sensor_data(self):
        import torch
        if self.value == 1:
            assert self.gate.wait(timeout=15)
        if self.value < 0:
            raise ValueError("bad snapshot")
        return {key: {"rgb": torch.full((1, 4, 4, 3), self.value+i, dtype=torch.uint8)}
                for i, key in enumerate(["base_camera", "hand_camera"])}

    def close(self):
        pass


def test_shared_camera_backpressure_history_and_worker_failure():
    import multiprocessing as mp
    from starVLA.simulation.renderer import Camera

    cfg = dict(config(), size=4, seed=1, gate=mp.get_context("spawn").Event())
    env = _FakeScene(cfg)
    camera = Camera(_FakeScene, cfg)
    try:
        first = camera.reset(env)
        assert first["readback"] == "native"
        env.value = 1
        camera.capture(25)
        camera.capture(50)
        assert camera.dropped == 1 and camera.receive() is first
        cfg["gate"].set()
        second = camera.receive(True)
        assert second["tick"] == 25
        assert second["captured"] <= second["rendered"] <= second["available"]
        for i in range(2):
            np.testing.assert_array_equal(first["image"][i], i)
            np.testing.assert_array_equal(second["image"][i], i+1)
        camera.blocking = True
        camera.reset(env)
        assert not camera.pending and len(camera.events) == 1 and camera.dropped == 0
        env.value = -1
        with pytest.raises(RuntimeError, match="bad snapshot"):
            camera.capture(25)
    finally:
        cfg["gate"].set()
        camera.close()
    assert not camera.worker.is_alive()


def test_camera_state_stays_aligned_during_delayed_delivery_and_drops():
    from starVLA.simulation.runtime import ObservationHistory

    class Camera:
        dropped = 0
        ready = 0
        pending = False

        def capture(self, tick):
            if self.pending:
                self.dropped += 1
            self.pending = True

        def receive(self):
            return dict(tick=self.ready)

    camera = Camera()
    now = [0]
    history = ObservationHistory(camera, lambda: now[0], 0, "aligned")
    now[0] = 25
    history.capture(25)
    now[0] = 50
    history.capture(50)
    assert history.observe(5, 50)["state"] == 0
    camera.ready = 25
    now[0] = 60
    obs = history.observe(6, 60)
    assert (obs["state_tick"], obs["state"], obs["current_state"]) == (25, 25, 60)
    history.alignment = "latest"
    obs = history.observe(6, 60)
    assert (obs["state_tick"], obs["state"], obs["camera_state"]) == (60, 60, 25)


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
    policy = Actions(lambda obs: chunk(), config())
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
    from starVLA.simulation import evaluator

    class Env:
        starvla_fixed_horizon = True
        _elapsed_steps = 0

        def _step_action(self, action):
            self.position += .01

        def evaluate(self):
            return {"success": np.array(True)}

    env = Env()
    env.position = 0.  # 原场景在最后一次控制后的关节参考
    monkeypatch.setattr(evaluator, "restore", lambda env, *_: setattr(env, "position", 0.))
    monkeypatch.setattr(evaluator.ms, "state", lambda env: np.full(16, env.position))
    frames = [(dict(current_state=np.zeros(16)), np.zeros(7)) for _ in range(3)]
    result = evaluator.verify(env, 0, None, frames, dict(config(), stop_on_done=False))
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

    actions = Actions(predict, dict(config("step"), delay_ms=40))
    try:
        _, source = actions.get(dict(step=0))
        stats = runtime.inference_stats(actions.events, [dict(source=source, applied=.045)])
        assert stats["inference_ms"]["p50"] == pytest.approx(43.)
        assert stats["policy_ms"]["p50"] == pytest.approx(3.)
        assert stats["ready_to_apply_ms"]["p50"] == pytest.approx(2.)
    finally:
        actions.close()


@pytest.mark.parametrize("mode", ["step", "realtime_sync", "realtime_async"])
def test_generic_episode_uses_robot_layout_and_accounts_for_every_request(monkeypatch, mode):
    from time import perf_counter
    from starVLA.simulation import evaluator

    class Env:
        starvla_fixed_horizon = True
        _elapsed_steps = 0
        position = np.zeros(2, dtype=np.float32)

        def _before_simulation_step(self):
            pass

        def _after_simulation_step(self):
            pass

        def _step_action(self, action):
            assert action.shape == (2,)
            self._before_simulation_step()
            self.position = action.copy()
            self._after_simulation_step()

        def evaluate(self):
            return {"success": np.array(True)}

    class Camera:
        dropped = 0

        def reset(self, env, seed):
            self.events = []
            self.capture(0)
            return self.receive()

        def capture(self, tick):
            t = perf_counter()
            self.events.append(dict(tick=tick, captured=t, rendered=t, available=t))

        def receive(self, wait=False):
            return self.events[-1]

    monkeypatch.setattr(evaluator.ms, "state", lambda env: env.position.copy())
    monkeypatch.setattr(evaluator.ms, "action_layout", lambda env, cfg: {
        "neutral": np.zeros(2), "keep": [False, True], "low": -1., "high": 1.})
    cfg = dict(config(mode), steps=10, physics_hz=100, control_hz=100, camera_hz=50, stop_on_done=False)
    env = Env()
    stats, trace, frames = evaluator.run_episode(
        env, Camera(), cfg, lambda obs: np.ones((4, 2), dtype=np.float32), 42)
    assert len(frames) == env._elapsed_steps == stats["step_budget"] == 10
    assert stats["requests"] == stats["accepted"]+stats["unaccepted"]
    assert stats["applied_chunks"] == len({r["source"] for r in trace["control"] if r["source"] >= 0})
    assert stats["accepted"] == stats["applied_chunks"]+stats["unused_chunks"]
    assert stats["frames"] == 6 and stats["success"]
    if mode == "step":
        assert stats["accepted"] == 5 and stats["holds"] == 0
    else:
        assert stats["holds"] >= 1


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
    from types import SimpleNamespace
    with pytest.raises(ValueError, match="rgb_readback"):
        renderer.Camera(None, dict(config(), rgb_readback="invalid"))
    assert renderer._host_cameras(SimpleNamespace(obs_mode="depth"), ["depth"]) is None
    assert renderer._host_cameras(SimpleNamespace(obs_mode="rgb", num_envs=8), ["front"]) is None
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
