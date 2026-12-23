"""使用模拟返回值检查时间语义，无需仿真器或 GPU。"""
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
