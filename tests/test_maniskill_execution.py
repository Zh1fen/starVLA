"""用可预知的目标序列验证执行协议，不依赖 GPU、主机速度或渲染进程。"""
from contextlib import closing

import numpy as np
import pytest

from starVLA.simulation.execution.latency import Latency
from starVLA.simulation.runtime import Actions, Clock
from starVLA.simulation.scheduling import ActionSpec, Scheduler, validate_rates


def cfg(**values):
    return dict(dict(mode="realtime_async", latency_ms=100, delay_ms=0, horizon=24, inference_hz=5,
                     control_hz=50, physics_hz=500, camera_hz=20, robot_spec=dict(
                         controller="pd_joint_pos", robot=dict(dof=1))), **values)


def drive(settings, steps, seed=9):
    def predict(obs):
        v = (obs["step"]+1)/100
        return np.tile([v, 1 if obs["step"] else -1], (settings["horizon"], 1))
    layout = dict(neutral=[0, 1], keep=[True, True], low=-100., high=100.)
    rows = []
    with closing(Actions(predict, settings, layout, seed=seed)) as actions:
        for k in range(steps):
            target, source = actions.get(dict(step=k))
            rows.append((source, actions.action_index, *target, actions.scheduler.parts))
    assert actions.pending is None
    return rows, actions


@pytest.mark.parametrize("latency,first", [(0, 0), (.1, 1), (20, 1), (20.01, 2), (101, 6), (460, 23)])
def test_virtual_delay_never_delivers_early(latency, first, monkeypatch):
    import starVLA.simulation.runtime as runtime
    monkeypatch.setattr(runtime, "sleep", lambda dt: pytest.fail("虚拟时钟不允许休眠"))
    monkeypatch.setattr(runtime.InferenceWorker, "begin", lambda *a: pytest.fail("不应交给实际线程"))
    options = cfg(latency_ms=latency)
    assert not Clock(options, None).realtime
    rows, a = drive(options, first+1)
    assert all(r[0] < 0 for r in rows[:-1]) and rows[-1][:2] == (0, first)
    assert a.events[0]["expired"] == first
    assert a.submissions[0]["ready_step"] == first


def test_no_window_and_permanent_overrun():
    rows, a = drive(cfg(latency_ms=520), 80)
    assert all(row[0] == -1 for row in rows)
    assert [q["expired"] for q in a.events] == [24, 24]
    assert a.submissions[-1]["ready_step"] == 86 and "accepted" not in a.submissions[-1]
    assert "end" in a.submissions[-1]  # 离线已算完，仿真时间尚未到


@pytest.mark.parametrize("delay,expected", [(180, 0), (200, 0), (220, 350), (240, 400), (280, 500), (480, 1000)])
def test_fixed_latency_coverage(delay, expected):
    rows, _ = drive(cfg(latency_ms=delay), 1100)
    assert sum(row[0] < 0 for row in rows[100:]) == expected


def test_adaptive_restarts_after_busy_and_reads_latest_observation():
    rows, a = drive(cfg(latency_ms=240, cadence="adaptive"), 120)
    assert [q["step"] for q in a.submissions] == list(range(0, 120, 12))
    assert [q["deferred_steps"] for q in a.submissions] == [0]+[2]*9
    assert all(r[0] >= 0 for r in rows[12:])
    assert rows[24][:2] == (12, 12) and rows[24][2] == pytest.approx(.13)
    _, a = drive(cfg(latency_ms=0, inference_hz=7, cadence="adaptive"), 100)
    assert all(x >= 50/7 for x in np.diff([q["step"] for q in a.submissions]))


def test_sync_holds_and_restarts_at_zero():
    rows, _ = drive(cfg(mode="realtime_sync", latency_ms=60), 16)
    assert [r[0] for r in rows] == [-1]*3+[0]*7+[-1]*3+[10]*3
    assert rows[10][2:4] == rows[9][2:4] and rows[13][1] == 0


@pytest.mark.parametrize("cadence", ["fixed", "adaptive"])
@pytest.mark.parametrize("hz", [50, 20, 7])
def test_fifo_consumes_every_sample_before_promoting(cadence, hz):
    options = cfg(horizon=4, inference_hz=50, strategy="fifo", latency_ms=40, action_hz=hz, cadence=cadence)
    span = (4*50+hz-1)//hz
    rows, a = drive(options, 2+span*3)
    assert rows[0][0] == rows[1][0] == -1
    for i in range(3):
        segment = rows[2+i*span:2+(i+1)*span]
        assert [r[1] for r in segment] == [j*hz//50 for j in range(span)]
        assert {r[0] for r in segment} == {a.submissions[i]["step"]}
    assert len(a.submissions) == 4
    assert all(q["expired"] == 0 for q in a.events)
    if cadence == "fixed":
        assert any(q["reason"] == "queued" for q in a.missed)


def test_fusion_preserves_gripper_and_physical_anchors():
    rows, _ = drive(cfg(strategy="blend", blend_steps=4), 27)
    assert [r[3] for r in rows[14:17]] == [-1, 1, 1]
    np.testing.assert_allclose([r[2] for r in rows[15:20]], [.03, .05, .07, .09, .11])
    assert rows[15][-1] == [[10, 5, .2], [0, 15, .8]]
    assert not rows[19][-1]
    rows, _ = drive(cfg(strategy="ensemble", latency_ms=0), 25)
    assert rows[20][2] == pytest.approx(.11) and rows[20][3] == 1
    assert [p[:2] for p in rows[20][-1]] == [[20, 0], [10, 10], [0, 20]]
    assert [p[:2] for p in rows[24][-1]] == [[20, 4], [10, 14]]


def test_rapid_overlaps_keep_normalized_weights_and_bounded_history():
    rows, a = drive(cfg(strategy="blend", latency_ms=0, inference_hz=50, horizon=6, blend_steps=20), 90)
    for row in rows[1:]:
        assert len(row[-1]) <= 6 and sum(p[2] for p in row[-1]) == pytest.approx(1.)
        assert all(0 < p[2] <= 1 for p in row[-1])
    assert len(a.scheduler.mix.history) < 6


def test_blend_eef_antipodes_and_reject_native_deltas():
    opts = cfg(strategy="blend", target_space="eef", latency_ms=0, blend_steps=1)
    scheduler = Scheduler(opts, ActionSpec(24, 50, 8))
    for k in range(2):
        target = [k, k, k, (-1)**k, 0, 0, 0, (-1)**k]
        scheduler.accept(k, np.tile(np.asarray(target, dtype=float), (24, 1)), k)
        action, source, idx = scheduler.take(k)
    np.testing.assert_allclose(action, [.5, .5, .5, -1, 0, 0, 0, -1])
    assert (source, idx) == (1, 0)
    with pytest.raises(ValueError, match="原生增量"):
        Actions(None, opts, dict(neutral=[0, 0], keep=[False, True]))


def test_jitter_paired_by_request_and_isolated_from_rng():
    opts = cfg(jitter_ms=55)
    def draw(seed):
        return [q["delay_sample_ms"] for q in drive(opts, 120, seed)[1].submissions]
    series = draw(71)
    assert series == draw(71) and series != draw(72)
    assert len(set(series)) > 5 and all(45 <= x <= 155 for x in series)
    p = Latency(dict(mode="realtime_sync", delay_ms=100, jitter_ms=55), 71)
    assert [p.sample(i)["delay_sample_ms"] for i in range(len(series))] == series


@pytest.mark.parametrize("bad", [
    dict(mode="step"), dict(mode="realtime_sync", strategy="blend"), dict(jitter_ms=101),
    dict(latency_ms=False), dict(latency_ms=float("nan")), dict(delay_ms=1), dict(jitter_ms=-1),
    dict(strategy="fifo", scheduler="a.b:C"), dict(cadence="unknown"), dict(blend_steps=3),
    dict(strategy="blend", blend_steps=0), dict(strategy="unknown"), dict(cadence="adaptive", mode="step"),
])
def test_invalid_execution_settings(bad):
    with pytest.raises(ValueError):
        validate_rates(cfg(**bad))
