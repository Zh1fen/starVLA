"""回合证据、配对、离线复算与异常归档。假场景只推进标准物理钩子。"""
from contextlib import contextmanager
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest
import yaml

from starVLA.simulation.environment import StepResult
from starVLA.simulation.evaluator import run_episode
from starVLA.simulation.evaluation.audit import audit_episode, audit_series
from starVLA.simulation.evaluation.benchmark import audit, prepare_plan, run_plan
from starVLA.simulation.evaluation.protocol import bind, read, run_identity, save


class Scene:
    def __init__(self):
        self.x = 0.

    def observe(self):
        return np.array([self.x])

    def action_layout(self):
        return dict(neutral=[0., 1.], keep=[True, True], low=-1., high=1.)

    @contextmanager
    def bind(self, clock, guard):
        self.clock = clock
        yield guard

    def step(self, action):
        for _ in range(2):
            self.clock.wait()
            self.x += .5*action[0]
            self.clock.finish()
        return StepResult(success=bool(self.x > 0))


class Imager:
    def reset(self, env, reset):
        self.env = env
        self.events, self.skipped, self.dropped = [], [], 0
        self.capture(0)
        return self.events[0]

    def capture(self, tick):
        t = perf_counter()
        self.events.append(dict(episode_id=3, frame_id=len(self.events), tick=tick, captured=t,
                                rendered=t, available=t))
        self.state = self.env.observe()

    def observe(self, step, tick, alignment):
        return dict(self.events[-1], step=step, state_tick=tick, state=self.env.observe(), current_state=self.env.observe())

    def receive(self, wait=False):
        return self.events[-1]


def episode(**overrides):
    cfg = dict(mode="realtime_async", physics_hz=100, control_hz=50, camera_hz=25, inference_hz=10,
               horizon=12, action_hz=50, delay_ms=0, latency_ms=60, alignment="latest", steps=24,
               action_spec=dict(horizon=12, dim=2, action_hz=50, interval_s=.02, duration_s=.24,
                                resampling="identity"), robot_spec=dict(controller="pd_joint_pos", robot=dict(dof=1)),
               action_names=["joint", "grip"], state_names=["joint"], env_id="test", robot_type="single",
               cameras={"front": "base"}, seed=37, episodes=1, timing_sources={}, stop_on_done=False)
    cfg.update(overrides)
    if cfg["mode"] == "step":
        cfg.pop("latency_ms", None)
    if cfg.get("latency_ms") is None:
        cfg.pop("latency_ms", None)
    policy = lambda obs: np.repeat([[.01*(1+obs["step"]), 1.]], cfg["horizon"], axis=0)
    stats, trace, _ = run_episode(Scene(), Imager(), cfg, policy, 37)
    return cfg, stats, trace


@pytest.mark.parametrize("kwargs", [
    {}, dict(mode="step"), dict(mode="realtime_sync"), dict(strategy="fifo"),
    dict(strategy="blend"), dict(strategy="ensemble"), dict(jitter_ms=40, cadence="adaptive"),
    dict(latency_ms=600), dict(latency_ms=0), dict(latency_ms=None, delay_ms=5, jitter_ms=3, steps=4),
])
def test_offline_recompute_does_not_use_summary(kwargs):
    cfg, stats, trace = episode(**kwargs)
    trace = json.loads(json.dumps(trace, allow_nan=False))
    trace["stats"] = {"success": not stats["success"], "holds": -99}
    assert audit_episode(trace, cfg, 37) == stats
    assert stats["requests"] == stats["accepted"]+stats["unaccepted"]
    assert stats["requests"] == stats["completed_requests"]+stats["inflight_at_end"]
    if stats["clock"] == "virtual":
        assert "physics_late_ms" not in stats and stats["control_overruns"] is None
    if stats["clock"] == "wall":
        assert stats["control_overrun_fraction"] == stats["control_overruns"]/cfg["steps"]


def test_virtual_ages_and_final_boundary_are_simulation_time():
    cfg, stats, trace = episode()
    assert stats["switches"] == 4
    assert stats["initial_holds"] == 3 and stats["later_holds"] == 0
    assert stats["submit_to_apply_ms"]["p50"] == pytest.approx(60)
    assert stats["first_action_image_age_ms"]["max"] == pytest.approx(80)
    assert stats["motion"]["switch_command_change_rad"]["max"] == pytest.approx(.05)
    assert stats["ready_to_apply_ms"]["max"] == 0
    _, stats, trace = episode(steps=23)
    assert stats["completed_unused"] == 1 and stats["inflight_at_end"] == 0
    assert trace["requests"][-1]["status"] == "unused"
    _, stats, trace = episode(steps=22)
    assert stats["completed_unused"] == 0 and stats["inflight_at_end"] == 1
    assert trace["requests"][-1]["status"] == "late"


@pytest.mark.parametrize("damage", [
    lambda t: t["requests"][1].update(delay_sample_ms=61),
    lambda t: t["requests"][0].update(ready_step=0),
    lambda t: t["control"][0].update(source=5),
    lambda t: t["control"][4].update(action_index=7),
    lambda t: t["camera"][1].update(episode_id=99),
    lambda t: t["camera"][1].update(tick=9),
    lambda t: t["control"][8].pop("mix"),
    lambda t: t["control"][5].update(state_tick=0),
    lambda t: t["control"][4].update(command=[float("inf"), 1]),
    lambda t: t["control"][5].pop("target"),
    lambda t: t.update(final_state=[float("nan")]),
    lambda t: t["control"].pop(),
    lambda t: t["inference"].pop(),
    lambda t: t["missed"].append(dict(step=0, slot=0, reason="busy")),
])
def test_reject_corrupt_event_graph(damage):
    cfg, _, trace = episode(strategy="blend")
    damage(trace)
    with pytest.raises(ValueError):
        audit_episode(trace, cfg, 37)


def _archive(path, seed=37):
    cfg, stats, trace = episode()
    cfg["seed"] = trace["episode"]["seed"] = seed
    save(path/"config.json", cfg)
    trace["protocol_id"] = bind(path, cfg, run_identity(cfg), None, None)
    trace["initial_state_sha256"] = "c"*64
    trace["outcome"] = dict(rule="tabletop", objective="place", position=[.01, 0., .02],
                            goal=[0., 0., .02], tolerance=.04, grasped=False, still=True, lifted=False)
    save(path/"episode_0000.json", trace)
    return cfg, trace


def test_recompute_raw_task_signal(tmp_path):
    cfg, trace = _archive(tmp_path)
    assert audit(tmp_path)["successes"] == 1
    trace["outcome"]["grasped"] = True
    save(tmp_path/"episode_0000.json", trace)
    with pytest.raises(ValueError, match="末帧"):
        audit_series(tmp_path)
    trace["control"][-1]["success"] = False
    save(tmp_path/"episode_0000.json", trace)
    assert audit(tmp_path)["successes"] == 0
    save(tmp_path/"config.json", dict(cfg, seed=38))
    with pytest.raises(ValueError, match="配置"):
        audit(tmp_path)


def test_selection_and_train_seed_overlap(tmp_path):
    cfg = dict(seed=37, episodes=2, benchmark=True)
    data = tmp_path/"data"
    (data/"meta").mkdir(parents=True)
    (data/"meta/replay.jsonl").write_text('{"seed": 33}\n{"seed": 34}\n')
    model = tmp_path/"model.pt"
    model.write_bytes(b"weights")
    dataset = dict(root=str(data), split=dict(validation_seeds=[34]))
    (tmp_path/"config.yaml").write_text(yaml.safe_dump(dict(datasets=dict(vla_data=dataset),
                                                           framework=dict(name="ACT"))))
    save(tmp_path/"config.json", dict(seed=35, episodes=2))
    save(tmp_path/"best_success.json", dict(step=100, checkpoint=str(model)))
    original = run_identity(cfg, model, tmp_path)
    assert original["model"]["training_seeds"] == [33]
    assert original["model"]["selection_seeds"] == [35, 36]
    for seed in (33, 34, 35, 36):
        with pytest.raises(ValueError, match="互斥"):
            run_identity(dict(cfg, seed=seed), model, tmp_path)
    model.write_bytes(b"updated")
    assert run_identity(cfg, model, tmp_path)["model"]["sha256"] != original["model"]["sha256"]


def test_matrix_rejects_unsafe_names_or_unknown_overrides(tmp_path):
    cfg, _, _ = episode(mode="step")
    path = tmp_path/"plan.yaml"
    for item in [dict(name="../escape"), dict(name="x", seed=37), dict(name="x", latency_ms=-1),
                 dict(name="x", refresh=2, inference_hz=3), dict(name="x", mode="step", latency_ms=1)]:
        path.write_text(yaml.safe_dump(dict(version=1, cases=[dict({"mode": "realtime_async"}, **item)])))
        with pytest.raises(ValueError):
            prepare_plan(path, cfg)
    path = Path(__file__).resolve().parents[1]/"examples/simBenchmarks/ManiSkill/configs/benchmark.yaml"
    plan = prepare_plan(path, cfg)
    assert {"zero", "latest240", "adaptive240", "blend100", "expired", "wall_sync"} <= set(plan["cases"])


def test_aborted_matrix_keeps_original_denominator(tmp_path):
    cfg, _, _ = episode(mode="step")
    spec = tmp_path/"cases.yaml"
    spec.write_text("version: 1\ncases:\n - {name: a, mode: step}\n - {name: b, mode: step}\n")
    plan = prepare_plan(spec, cfg)
    save(tmp_path/"config.json", cfg)

    @contextmanager
    def broken(*args):
        def run(*args):
            raise RuntimeError("GPU unavailable")
        yield run

    with pytest.raises(RuntimeError, match="GPU"):
        run_plan(plan, cfg, tmp_path, broken, None, None)
    report = read(tmp_path/"report.json")
    assert report["requested"] == 2 and report["completed"] == 0 and report["error"]["case"] == "a"
    with pytest.raises(FileNotFoundError):
        audit(tmp_path)


def test_raw_task_evidence_and_script_extension(tmp_path):
    cfg, trace = _archive(tmp_path)
    cfg.update(env_id="StarVLA-Tabletop-v1", env_kwargs=dict(objective="place", goal=[0., 0., .02], tolerance=.04))
    trace["episode"].update(plan_steps=14)
    cfg["steps"] = 10
    assert audit_episode(trace, cfg, 37)["success"]
    with pytest.raises(ValueError, match="固定步数"):
        audit_episode(trace, dict(cfg, fixed_steps=True), 37)
    trace["outcome"]["goal"][1] = .03
    with pytest.raises(ValueError, match="目标"):
        audit_episode(trace, cfg, 37)
    trace.pop("outcome")
    with pytest.raises(ValueError, match="证据"):
        audit_episode(trace, cfg, 37)


def test_meshes_track_visual_and_collision_changes(tmp_path):
    mesh = dict(shape="mesh", root=str(tmp_path), visual="v", collision=["x", "y"])
    cfg = dict(seed=1, episodes=1, env_kwargs=dict(item=mesh, props=[dict(mesh, collision="z")]))
    for key in "vxyz":
        (tmp_path/key).write_bytes(key.encode())
    original = run_identity(cfg)["meshes"]
    assert len(original) == 4
    (tmp_path/"x").write_bytes(b"updated")
    assert run_identity(cfg)["meshes"] != original


def test_replay_drops_live_execution_fields():
    from starVLA.simulation.maniskill.trajectory import Trajectories
    replay = object.__new__(Trajectories)
    replay.rows = [dict(episode_seed=8, elapsed_steps=10)]
    replay.env_info, replay.native = {"env_id": "test"}, False
    replay.recorded = dict(benchmark=True, strategy="blend", blend_steps=4, cadence="fixed", inference_hz=5,
                           latency_ms=300, jitter_ms=80)
    clean = replay.settings()
    assert not (clean.keys() & replay.recorded.keys()) and clean["mode"] == "step"


@pytest.mark.parametrize("extra", [
    ["--refresh", "10"], ["--inference-hz", "5"], ["--strategy", "blend"], ["--latency-ms", "30"],
    ["--mode", "step"], ["--delay-ms", "10"], ["--record"], ["--inspect"],
])
def test_no_ambiguous_benchmark_arguments(extra):
    from examples.simBenchmarks.ManiSkill.configs.cli import _overrides, build_parser
    parser = build_parser()
    with pytest.raises(SystemExit):
        _overrides(parser.parse_args(["--benchmark", "cases.yaml", *extra]), parser, {})


def test_benchmark_groups_and_identity_are_bound(tmp_path):
    cfg, _, _ = episode(mode="step")
    spec = tmp_path/"cases.yaml"
    spec.write_text("version: 1\ncases:\n - {name: a, mode: step}\n - {name: b, mode: step}\n")
    plan = prepare_plan(spec, cfg)
    save(tmp_path/"config.json", cfg)

    @contextmanager
    def session(*args):
        def evaluate(current, path, identity):
            _, _, trace = episode(mode="step", benchmark=True)
            save(path/"config.json", current)
            trace["protocol_id"] = bind(path, current, identity, None, None)
            trace["initial_state_sha256"] = "c"*64
            save(path/"episode_0000.json", trace)
        yield evaluate

    report = run_plan(plan, cfg, tmp_path, session, None, None)
    assert report == audit(tmp_path) and report["completed"] == 2
    plan["cases"].pop("b")
    save(tmp_path/"plan.json", plan)
    with pytest.raises(ValueError, match="条件"):
        audit(tmp_path)


@pytest.mark.parametrize("strategy", ["latest", "blend", "ensemble", "fifo"])
def test_recompute_actual_target_from_chunks_and_verify_holds(strategy):
    cfg, stats, trace = episode(benchmark=True, strategy=strategy)
    assert audit_episode(trace, cfg, 37) == stats
    trace["control"][1]["command"][0] = .2
    with pytest.raises(ValueError, match="保持"):
        audit_episode(trace, cfg, 37)
    trace["control"][1]["command"][0] = 0.
    trace["control"][8]["target"][0] += .01
    with pytest.raises(ValueError, match="目标"):
        audit_episode(trace, cfg, 37)
    trace["decoded_chunks"].pop("0")
    with pytest.raises(ValueError, match="已接收"):
        audit_episode(trace, cfg, 37)
