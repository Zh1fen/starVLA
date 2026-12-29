"""确定性重放控制步，控制虚拟 Future 的就绪时刻，不依赖系统负载。"""
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing

import numpy as np
import pytest

from starVLA.simulation.runtime import Actions


def config(mode="step", **kwargs):
    return dict(dict(mode=mode, control_hz=50, horizon=6, delay_ms=0), **kwargs)


def layout(absolute=False):
    return dict(neutral=[.1 if absolute else 0., 1.], keep=[absolute, True], low=-1., high=1.)


def predict(obs):
    return np.array([[.1*(i+1), .7 if i < 3 else -.7] for i in range(6)], np.float32)


def delayed(monkeypatch, cfg, delays, steps, *, policy=predict, absolute=False):
    work, requested, rows = [], [], []

    def submit(self, fn, obs):
        assert not work  # 一个在途请求
        future = Future()
        work.append((obs["step"] + delays[len(requested) % len(delays)], future, fn, obs))
        requested.append(obs["step"])
        return future

    def complete():
        _, future, fn, obs = work.pop()
        future.set_result(fn(obs))

    monkeypatch.setattr(ThreadPoolExecutor, "submit", submit)
    with closing(Actions(policy, cfg, layout(absolute))) as actions:
        for k in range(steps):
            if work and work[0][0] <= k:
                complete()
            action, source = actions.get(dict(step=k))
            rows.append((source, *action))
        if work:
            complete()
    return np.array(rows), requested, actions


@pytest.mark.parametrize("mode,expected", [
    ("step", [0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8]),
    ("realtime_sync", [-1, -1, -1, 0, 0, 0, 0, -1, -1, -1, 7, 7]),
    ("realtime_async", [-1, -1, -1, 0, 0, 0, -1, 4, 4, 4, -1, 8]),
])
def test_existing_refresh_trace(monkeypatch, mode, expected):
    rows, _, actions = delayed(monkeypatch, config(mode, refresh=4), [3], 12)
    np.testing.assert_array_equal(rows[:, 0], expected)
    # 到达时同步从 A0 开始，异步从 A3 开始。没有可执行动作时增量归零、夹爪保持。
    for step, (source, arm, grip) in enumerate(rows):
        if source < 0:
            assert arm == 0 and grip == (rows[step-1, 2] if step else 1.)
        else:
            index = step-int(source)-(3 if mode == "realtime_sync" else 0)
            np.testing.assert_array_equal([arm, grip], predict({})[index])
    assert all(e["expired"] == (3 if mode == "realtime_async" else 0) for e in actions.events)


@pytest.mark.parametrize("rate", [5, 7, 2.5])
def test_request_deadlines(monkeypatch, rate):
    cfg = config(inference_hz=rate)
    calls = []

    def policy(obs):
        calls.append(obs["step"])
        return predict(obs)

    with closing(Actions(policy, cfg, layout())) as actions:
        for k in range(5000):
            actions.get({"step": k})
    assert calls == [int(np.ceil(i*50/rate)) for i in range(int(100*rate))]


def test_skipped_controls_never_catch_up_off_grid():
    from starVLA.simulation.scheduling import ActionSpec, Scheduler

    clock = Scheduler(config("realtime_async", inference_hz=7), ActionSpec(6, 50, 2))
    # 50/7 Hz 的前几个时刻依次为 0、8、15、22、29、36。
    assert clock.request(0, False)
    assert not clock.request(9, False)
    assert clock.next_request == 15
    assert not clock.request(23, True)
    assert not clock.request(29, True)
    assert clock.request(36, False)
    assert clock.missed == [
        dict(step=8, slot=1, reason="skipped_control"),
        dict(step=15, slot=2, reason="skipped_control"),
        dict(step=22, slot=3, reason="skipped_control"),
        dict(step=29, slot=4, reason="busy"),
    ]


def test_skipped_controls_evict_old_targets_without_losing_active_sample():
    from starVLA.simulation.scheduling import ActionBuffer, ActionSpec

    buf = ActionBuffer(ActionSpec(6, 10, 2), 50)
    buf.replace(predict({}), source=0, origin=0, k=0)
    assert buf.take(0)[2] == 0
    assert buf.take(13)[2] == 2
    assert list(buf.slots) == [10, 15, 20, 25]
    assert buf.take(32) is None and not buf.slots


def test_busy_inference_skips_without_backlog(monkeypatch):
    # 50 Hz 控制、5 Hz 请求，每次推理耗时 15 步（300 ms），过期块不能重放。
    rows, sent, actions = delayed(monkeypatch, config("realtime_async", inference_hz=5), [15], 60)
    assert sent == [0, 20, 40]
    assert [r["step"] for r in actions.missed] == [10, 30, 50]
    assert [e["expired"] for e in actions.events] == [6]*3
    np.testing.assert_array_equal(rows[:, 0], -1)


@pytest.mark.parametrize("horizon", [10, 24, 50])
def test_policy_declares_duration_and_dimension(horizon):
    from starVLA.simulation.scheduling import ActionSpec
    values = np.linspace(-.5, .5, horizon, dtype=np.float32)
    block = np.column_stack([values, np.where(values < 0, 1., -1.)])

    def policy(obs):
        return block

    policy.action_spec = ActionSpec(horizon, 10, 2)
    with closing(Actions(policy, config(inference_hz=.1), layout(True))) as actions:
        rows = [actions.get(dict(step=k)) for k in range(5*horizon+1)]
        assert len(actions.queue) <= horizon
    np.testing.assert_allclose([a for a, _ in rows[:-1]], np.repeat(block, 5, axis=0))
    assert rows[-2][1] == 0 and rows[-1][1] == -1
    np.testing.assert_array_equal(rows[-1][0], rows[-2][0])


@pytest.mark.parametrize("timing", [dict(refresh=1), dict(inference_hz=5)])
def test_unreachable_single_action_rejected_before_worker(timing, monkeypatch):
    from starVLA.simulation import runtime
    from starVLA.simulation.scheduling import ActionSpec, Scheduler, validate_rates

    cfg = config("realtime_async", horizon=1, physics_hz=500, camera_hz=20, **timing)
    error = "horizon=1.*realtime_sync"
    with pytest.raises(ValueError, match=error):
        validate_rates(cfg)

    class CustomRequests(Scheduler):
        def request(self, k, busy):
            return not busy

    def policy(obs):
        pytest.fail("无执行窗口时不能调用策略")

    # 配置默认值会被策略实际声明覆盖。只改请求时刻的插件也要遵守相同的过期规则。
    policy.action_spec = ActionSpec(1, 50, 2)
    cfg.update(horizon=24, timing_sources={"horizon": "default"})
    monkeypatch.setattr(runtime, "InferenceWorker", lambda: pytest.fail("不应创建推理线程"))
    for factory in (Scheduler, CustomRequests):
        with pytest.raises(ValueError, match=error):
            Actions(policy, cfg, layout(), scheduler_factory=factory)


@pytest.mark.parametrize("mode, horizon, hz, delay, expected", [
    ("step",           1, 50, 0, [0, -1, -1, -1]),
    ("realtime_sync",  1, 50, 2, [-1, -1, 0, -1]),
    ("realtime_async", 1, 25, 1, [-1, 0, -1, -1]),
    ("realtime_async", 1, 25, 2, [-1, -1, -1, -1]),
    ("realtime_async", 1, 20, 2, [-1, -1, 0, -1]),
    ("realtime_async", 2, 50, 1, [-1, 0, -1, -1]),
])
def test_single_action_window(monkeypatch, mode, horizon, hz, delay, expected):
    from starVLA.simulation.scheduling import ActionSpec

    def policy(obs):
        return predict(obs)[:horizon]

    policy.action_spec = ActionSpec(horizon, hz, 2)
    cfg = config(mode, inference_hz=5)
    rows, _, actions = delayed(monkeypatch, cfg, [delay], 4, policy=policy, absolute=hz < 50)
    np.testing.assert_array_equal(rows[:, 0], expected)
    event, = actions.events
    expired = delay*hz//50 if mode == "realtime_async" else 0
    assert event["expired"] == expired
    if 0 in expected:
        k = expected.index(0)
        np.testing.assert_allclose(rows[k, 1:], predict({})[expired])
        # 目标过期后只保持绝对量。单步增量在下一步必须归零。
        assert rows[k+1, 1] == (rows[k, 1] if hz < 50 else 0.)
        assert rows[k+1, 2] == rows[k, 2]


def test_single_action_scheduler_can_define_a_different_origin():
    from starVLA.simulation.scheduling import Scheduler

    class OnReceipt(Scheduler):
        @staticmethod
        def validate_window(cfg, horizon, action_hz):
            assert horizon == 1 and action_hz == cfg["control_hz"]

        def accept(self, source, chunk, k):
            expired = self.buffer.replace(chunk, source, k, k)
            return dict(origin=k, expired=expired)

    cfg = config("realtime_async", horizon=1, inference_hz=5)
    with closing(Actions(lambda obs: predict(obs)[:1], cfg, layout(), scheduler_factory=OnReceipt)) as actions:
        assert actions.get(dict(step=0))[1] == -1
        actions.pending.result(timeout=2)
        assert actions.get(dict(step=1))[1] == 0
        assert actions.events[0]["origin"] == 1 and actions.action_index == 0
        assert actions.get(dict(step=2))[1] == -1


def test_delta_is_never_repeated():
    with pytest.raises(ValueError, match="增量|跨频率"):
        with closing(Actions(predict, config(action_hz=10, refresh=6), layout())):
            pass


def test_timed_block_replacement_and_sync_collision(monkeypatch):
    # 请求第 0 步发出，第 3 步返回。第 4 步的新请求在第 5 步提前替换。
    rows, sent, actions = delayed(monkeypatch, config("realtime_async", inference_hz=12.5), [3, 1], 8)
    assert sent == [0, 4]
    np.testing.assert_array_equal(rows[:, 0], [-1, -1, -1, 0, 0, 4, 4, 4])
    np.testing.assert_allclose(rows[:, 1], [0, 0, 0, .4, .5, .2, .3, .4])
    assert [e["expired"] for e in actions.events] == [3, 1]
    rows, sent, actions = delayed(monkeypatch, config("realtime_sync", inference_hz=10), [5], 11)
    assert sent == [0, 10]
    assert actions.missed == [dict(step=5, slot=1, reason="first_action")]
    np.testing.assert_allclose(rows[5], [0, .1, .7])
    np.testing.assert_allclose(rows[10], [-1, 0, -.7])


def test_expiry_uses_action_time_and_continues_partially_consumed_target():
    cfg = config("realtime_async", action_hz=10, refresh=60)
    with closing(Actions(predict, cfg, layout(True))) as actions:
        actions.accept(actions.infer(dict(step=3)), 10)
        assert actions.events[-1]["expired"] == 1
        for k in range(10, 33):
            value, source = actions.get(dict(step=k))
            assert source == 3 and actions.action_index == (k-3)//5
            np.testing.assert_array_equal(value, predict({})[(k-3)//5])
        assert actions.get(dict(step=33))[1] == -1
        actions.accept(actions.infer(dict(step=34)), 64)
        assert actions.events[-1]["expired"] == 6 and not actions.queue


@pytest.mark.parametrize("shape", [(6,), (1, 6, 2), (5, 2), (6, 1), (6, 3)])
def test_wrong_chunk_shape_rejected(shape):
    with closing(Actions(lambda obs: np.zeros(shape), config(refresh=2), layout())) as actions:
        with pytest.raises(ValueError, match="动作"):
            actions.get(dict(step=0))


def test_scheduler_is_replaceable():
    from starVLA.simulation.scheduling import Scheduler

    class OddSteps(Scheduler):
        def request(self, k, busy):
            return k % 2 == 1 and not busy

    with closing(Actions(predict, config(refresh=5), layout(), scheduler_factory=OddSteps)) as actions:
        assert [actions.get(dict(step=k))[1] for k in range(7)] == [-1, 1, 1, 3, 3, 5, 5]


def test_worker_shutdown_discards_tail_and_cancels_injected_delay():
    from time import perf_counter
    from threading import Event

    called = Event()

    def policy(obs):
        called.set()
        return predict(obs)

    actions = Actions(policy, config("realtime_async", inference_hz=5, delay_ms=10000), layout())
    then = perf_counter()
    actions.get(dict(step=0))
    actions.close()
    assert not called.is_set() and perf_counter()-then < 1.
    assert not actions.queue and not actions.events and actions.pending is None
    with pytest.raises(RuntimeError, match="关闭"):
        actions.get(dict(step=1))
    with closing(Actions(policy, config("realtime_async", inference_hz=5), layout())) as fresh:
        assert fresh.get(dict(step=0))[1] == -1
        fresh.pending.result(timeout=2)
    assert not fresh.events and fresh.submissions[0]["end"] >= fresh.submissions[0]["submitted"]


@pytest.mark.parametrize("rate", [0, -5, 51, True, None, np.inf, np.nan, "7"])
def test_illegal_request_rate(rate):
    with pytest.raises(ValueError, match="inference_hz"):
        Actions(predict, config(inference_hz=rate), layout())


def test_resolve_policy_before_recording_and_reject_inconsistent_layout():
    from starVLA.simulation.scheduling import ActionSpec

    def plugin(obs):
        return np.ones((5, 2))

    cfg = config(refresh=2, timing_sources={"horizon": "default"})
    plugin.action_spec = ActionSpec(5, 10, 2)
    spec = ActionSpec.resolve(plugin, cfg, 2)
    spec.bind(cfg, "policy")
    assert cfg["horizon"] == 5 and cfg["action_hz"] == 10 and cfg["control_hz"] == 50
    assert cfg["action_spec"]["duration_s"] == .5
    plugin.action_spec = ActionSpec(6, 10, 2)
    with pytest.raises(ValueError, match="horizon"):
        ActionSpec.resolve(plugin, cfg, 2)
    plugin.action_spec = ActionSpec(5, 10, 3)
    with pytest.raises(ValueError, match="维度"):
        ActionSpec.resolve(plugin, cfg, 2)
