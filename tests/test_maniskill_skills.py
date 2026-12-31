"""桌面专家的几何假设、跨任务复用和失败恢复。"""
from types import SimpleNamespace

import numpy as np
import pytest

from examples.simBenchmarks.ManiSkill.experts import skills


def test_pick_lift_share_geometry_and_keep_piper_dwell():
    p = skills.PickProfile(.115, .019, .112, .026, .113, (38, 40, 15, 42, 72, 42, 22, 40),
                           opened=.6, closed=-.72, settle=(10, 14, 15))
    a, b = np.array([.01, -.08, .02]), np.array([0, .14, .02])
    full = skills.pick_path(a, b, p)
    lift = skills.pick_path(a, b, p, objective="lift")
    assert [s.name for s in lift] == ["approach", "lower", "settle_lower", "close", "settle_close", "lift"]
    assert [s.name for s in full[len(lift):]] == ["carry", "land", "open", "withdraw", "settle_withdraw"]
    place = skills.smooth_path([0., 0., .12, .6], full, 50)
    up = skills.smooth_path([0., 0., .12, .6], lift, 50)
    # 历史脚本生成 351 行，361 步预算末尾额外保持最后一个目标 10 步。
    assert place.shape == (351, 4)
    np.testing.assert_array_equal(place[:len(up)], up)
    np.testing.assert_allclose(place[78:89], np.broadcast_to([.01, -.08, .019, .6], (11, 4)))
    np.testing.assert_allclose(place[-1], [0., .14, .113, .6])
    a[:] = np.nan
    assert np.isfinite(full[0].target()).all()


@pytest.mark.parametrize("bad", [
    dict(half_size=[.01]*3), dict(half_size=[.018, .019, .019]), dict(shape="sphere"),
    dict(half_size=[.020]*3, offset=[0, .005, 0]), dict(half_size=[.02]*3, rotation=[0, 0, 1, 0]),
    dict(half_size=[float("nan")]*3),
])
def test_box_candidates_decline_unsupported_geometry(bad):
    with pytest.raises(ValueError, match="方块"):
        skills.box_contact(bad)


def test_push_is_relative_to_object_and_goal():
    a, b = np.array([0., .03, .02]), np.array([.2, .03, .001])
    t = np.arange(150)
    targets = skills.push_targets(a, b, t)
    actual = np.asarray([a[0]-.075 if k < 65 else min(b[0]-.035, a[0]-.075+.004*(k-65)) for k in t])
    np.testing.assert_allclose(targets[:, 0], actual)
    np.testing.assert_allclose(targets[:, 1], .03)
    rotated = skills.push_targets(a[[1, 0, 2]], b[[1, 0, 2]], t)
    np.testing.assert_allclose(targets[:, [1, 0, 2, 3]], rotated)
    with pytest.raises(ValueError):
        skills.push_targets(a, a, t)


def test_contact_and_reacquisition():
    pytest.importorskip("mani_skill")
    from examples.simBenchmarks.ManiSkill.experts.panda import FEEDBACK
    p = np.array([.01, 0, .02])
    assert not skills.stage_done("close", 8, p, .012, lambda: False)
    assert skills.stage_done("close", 8, p, .012, lambda: True)
    assert not skills.stage_done("open", 8, p, .012, lambda: False)
    assert skills.stage_done("open", 8, p, .04, lambda: False)
    plan = skills.retry_pick(p, np.array([-.02, .01, .02]), np.zeros(3), FEEDBACK)
    assert plan[0].name == "reopen" and plan[0].grip == FEEDBACK.opened
    np.testing.assert_array_equal(plan[0].position, p)
    assert plan[1].name == "retreat"
    np.testing.assert_array_equal(plan[1].position, [p[0], p[1], FEEDBACK.approach])
    np.testing.assert_array_equal(plan[2].position, [-.02, .01, FEEDBACK.approach])


@pytest.mark.parametrize("recover", [False, True])
def test_feedback_retries_once_and_obeys_budget(monkeypatch, recover):
    pytest.importorskip("mani_skill")
    from starVLA.simulation import maniskill as ms
    from examples.simBenchmarks.ManiSkill.experts.panda import solve_feedback

    pos = np.array([0., 0., .12])
    grip = .04
    tries = 0
    def step(action):
        nonlocal grip, tries
        pos[:] += action[:3]*.1
        if action[-1] < 0 and grip > .02:
            tries += 1
        grip = .02 if action[-1] < 0 else .04
        return (None, None, None, None, dict(success=np.array(recover and tries == 2)))
    def state(robot):
        return np.r_[np.zeros(7), grip, grip, pos, np.zeros(4)]
    def actor(xy):
        return SimpleNamespace(pose=SimpleNamespace(sp=SimpleNamespace(p=np.array([*xy, .02]))))
    raw = SimpleNamespace(cube=actor([0., -.1]), goal_site=actor([0., .14]),
                          agent=SimpleNamespace(is_grasping=lambda cube: np.array(recover and tries == 2)))
    env = SimpleNamespace(reset=lambda **kwargs: None, unwrapped=raw, step=step)
    monkeypatch.setattr(ms, "state", state)
    result = solve_feedback(env, 4, False)
    assert result["ok"] == recover and result["retries"] == 1 and tries == 2
    assert result["steps"] <= 300
    if not recover:
        assert result["stuck"] == "close"


def test_real_feedback_recovers_from_missed_descent(tmp_path, monkeypatch):
    import os
    if os.getenv("STARVLA_TEST_PHYSICS") != "1":
        pytest.skip("需要仿真机和 Vulkan")
    pytest.importorskip("mani_skill")
    from examples.simBenchmarks.ManiSkill import run
    from examples.simBenchmarks.ManiSkill.experts import panda
    from starVLA.simulation.maniskill.trajectory import Trajectories
    import json

    def displaced(cube, goal, profile):
        # 只改变第一次计划的横坐标，物体和判定逻辑始终由仿真环境控制。
        cube = cube.copy()
        cube[0] += .065
        return skills.pick_path(cube, goal, profile)

    monkeypatch.setattr(panda, "pick_path", displaced)
    out = tmp_path/"recovery"
    run.main(["--policy", "feedback", "--record", "--mode", "step", "--seed", "4100", "--size", "112",
              "--no-video", "--attempts", "1", "--output", str(out)])
    row = json.loads((out/"attempts.jsonl").read_text())
    assert row["ok"] and row["retries"] == 1 and row["steps"] <= 300
    assert row["recovery"]["stage"] in ("lower", "close")
    assert row["recovery"]["step"] < row["ends"]["retreat"] < row["ends"]["close"]
    assert len(Trajectories(out).rows) == 1
