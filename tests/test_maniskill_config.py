"""不同运行模式、旧配方、归档覆盖与独立环境的 CPU 约束。"""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mani_skill")
from examples.simBenchmarks.ManiSkill import run
from examples.simBenchmarks.ManiSkill.experts import official
from starVLA.simulation.maniskill import registry
from starVLA.simulation.scheduling import ActionSpec
from starVLA.simulation.settings import runtime_versions


def prepare(argv, raw):
    parser = run.build_parser()
    return run.prepare(parser.parse_args(argv), parser, raw)[0]


def test_cli_and_checkpoint_sources_are_independent():
    data = {"policy": "feedback", "seed": 1, "size": 112, "checkpoint": "stale.pt"}
    cfg = prepare(["--checkpoint", "new.pt", "--inference-hz", "5", "--seed", "42"], data)
    assert "refresh" not in cfg
    assert cfg["config_sources"]["seed"] == "cli" and cfg["seed"] == 42
    assert cfg["config_overrides"]["seed"] == dict(value=1, source="yaml")
    assert cfg["config_overrides"]["checkpoint"]["value"] == "stale.pt"
    assert cfg["config_sources"]["size"] == "yaml"
    assert cfg["config_sources"]["control_hz"] == "default"
    assert cfg["config_sources"]["policy"] == "checkpoint"
    assert cfg["config_overrides"]["policy"] == dict(value="feedback", source="yaml")
    second = cfg.copy()
    ActionSpec(horizon=16, action_hz=25, dim=7).bind(second, "checkpoint")
    assert second["config_sources"]["horizon"] == second["config_sources"]["action_hz"] == "checkpoint"
    assert cfg["config_sources"]["horizon"] == "default"
    assert cfg["timing_sources"]["horizon"] == "default"


def test_replay_physics_precedes_yaml(tmp_path):
    raw = prepare(["--mode", "step"], {})
    path = tmp_path/"capture.npz"
    np.savez(path, actions=np.zeros((30, 7)), seed=64, settings=json.dumps(raw))
    args = ["--replay", str(path), "--size", "96"]
    cfg = prepare(args, dict(size=84, camera_hz=10))
    assert cfg["seed"] == 64 and cfg["steps"] == 30 and cfg["size"] == 96
    assert cfg["config_sources"]["size"] == "cli" and cfg["config_sources"]["seed"] == "trajectory"
    assert cfg["timing_sources"]["camera_hz"] == "yaml"
    assert cfg["timing_sources"]["control_hz"] == "trajectory"
    with pytest.raises(SystemExit):
        prepare(args, dict(control="pd_joint_pos"))


@pytest.mark.parametrize("args", [
    ["--list", "--inspect"], ["--export-gallery", "--record"], ["--asset-root", "."],
    ["--list", "--output", "."], ["--list", "--policy", "motionplanning", "--collect", "test"],
    ["--inspect", "--output", "unused"], ["--policy", "feedback", "--record", "--refresh", "2"],
])
def test_operations_do_not_ignore_other_options(args):
    with pytest.raises(SystemExit):
        run.main(args)


def test_groups_and_destination_guard(tmp_path):
    help_text = run.build_parser().format_help()
    for key in ("注册表与环境检查", "录制与采集", "合并、回放与转换", "模型评测与选择", "遥操作"):
        assert key in help_text
    with pytest.raises(FileExistsError):
        run.main(["--output", str(tmp_path)])
    with pytest.raises(FileNotFoundError):
        run.main(["--output", str(tmp_path/"out"), "--checkpoint", str(tmp_path/"missing.pt")])
    assert not list(tmp_path.iterdir())
    assert prepare(["--record"], {})["operation"] == "record"
    assert prepare(["--collect", str(tmp_path/"test")], {})["operation"] == "collect"
    with pytest.raises(SystemExit):
        prepare([], {"checkpoint": "stale.pt"})


def test_planner_optional_and_missing_dependencies(tmp_path, monkeypatch):
    modules = set(sys.modules)
    prepare(["--mode", "step"], {})
    versions = runtime_versions()
    assert versions["packages"]["mani_skill"] and versions["packages"]["sapien"]
    assert not any(k.split(".")[0] == "mplib" for k in set(sys.modules)-modules)
    monkeypatch.setenv("MANISKILL_PLANNER_PYTHON", str(tmp_path/"missing"))
    with pytest.raises(FileNotFoundError, match="maniskill-planner"):
        official.run_planner()
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    if sys.platform.startswith("linux"):
        with pytest.raises(RuntimeError, match="图形会话"):
            official.viewer_solver({})
    with pytest.raises(ImportError, match="missing_maniskill_plugin"):
        registry.load_registry(["missing_maniskill_plugin"])


def test_missing_assets_are_not_downloaded(monkeypatch):
    from mani_skill.utils import assets

    scene = SimpleNamespace(cls=object, uid="WithoutAssets-v1", SUPPORTED_ROBOTS=[],
                            asset_download_ids=["offline-item"])
    monkeypatch.setattr(registry, "load_registry", lambda modules: ({scene.uid: scene}, {}))
    monkeypatch.setattr(assets, "is_data_source_downloaded", lambda key: False)
    monkeypatch.setattr(registry, "_supported", lambda item: [])
    with pytest.raises(FileNotFoundError, match="offline-item"):
        registry.create(scene.uid)


def test_parallel_split_and_cli_boundaries(tmp_path):
    from starVLA.simulation.maniskill.parallel import partitions
    assert partitions(7, 5, 2) == [(7, 3), (10, 2)]
    with pytest.raises(ValueError):
        partitions(7, 1, 2)
    base = ["--mode", "step", "--record", "--episodes", "5", "--parallel", "2"]
    cfg = prepare(base, {})
    assert cfg["parallel"] == 2 and cfg["config_sources"]["parallel"] == "cli"
    assert cfg["reset_options"] == {"reconfigure": True}
    assert cfg["config_sources"]["reset_options"] == "partition"
    assert prepare(base + ["--parallel", "1"], {})["reset_options"] == cfg["reset_options"]
    assert "reset_options" not in prepare(["--record", "--mode", "step"], {})
    custom = prepare(base, {"reset_options": {"reconfigure": False}})
    assert custom["reset_options"] == {"reconfigure": False}
    assert custom["config_sources"]["reset_options"] == "yaml"
    with pytest.raises(SystemExit):
        prepare(base, {"reset_options": {"reconfigure": "0"}})
    for extra in (["--parallel", "0"], ["--parallel", "8"], ["--mode", "realtime_async"],
                  ["--collect", str(tmp_path/"data")], ["--delay-ms", "20"],
                  ["--checkpoint", "model.pt"], ["--policy", "feedback"]):
        with pytest.raises(SystemExit):
            prepare(base+extra, {})
    assert not list(tmp_path.iterdir())


def test_parallel_gather_keeps_failed_trials_and_checks_archive(tmp_path, monkeypatch):
    from starVLA.simulation.maniskill import parallel
    reports = [dict(seed=13, replay_success=False), dict(seed=14, replay_success=True, source_uid="abc")]
    (tmp_path/"results.json").write_text(json.dumps(dict(episodes=reports)))
    archive = SimpleNamespace(rows=[dict(episode_seed=14, episode_id=0)], origins={0: dict(source_uid="abc")})
    monkeypatch.setattr(parallel, "Trajectories", lambda d: archive)
    trials, count = parallel.gather([tmp_path], [(13, 2)])
    assert count == 1 and [t["merged_episode"] for t in trials] == [None, 0]
    with pytest.raises(ValueError, match="种子"):
        parallel.gather([tmp_path], [(14, 2)])
    archive.origins[0]["source_uid"] = "unrelated"
    with pytest.raises(ValueError, match="来源"):
        parallel.gather([tmp_path], [(13, 2)])


def test_parallel_empty_partition_is_not_a_worker_error(tmp_path, monkeypatch):
    from starVLA.simulation.maniskill import parallel

    dirs = [tmp_path/"empty", tmp_path/"ok"]
    for i, d in enumerate(dirs):
        d.mkdir()
        row = dict(seed=13+i, success=bool(i), replay_success=bool(i), source_uid="ok" if i else None)
        (d/"results.json").write_text(json.dumps(dict(episodes=[row], completed=1, requested=1, verified=i)))
    archive = SimpleNamespace(rows=[dict(episode_seed=14, episode_id=0)], origins={0: dict(source_uid="ok")})
    def read_archive(path):
        assert path == dirs[1], "零成功分区不应要求存在 HDF5"
        return archive
    monkeypatch.setattr(parallel, "Trajectories", read_archive)
    trials, saved = parallel.gather(dirs, [(13, 1), (14, 1)])
    assert saved == 1 and [t["merged_episode"] for t in trials] == [None, 0]
    assert parallel.gather(dirs[:1], [(13, 1)])[1] == 0
    (dirs[0]/"trajectory.h5").touch()
    with pytest.raises(ValueError, match="零成功"):
        parallel.gather(dirs[:1], [(13, 1)])


def test_checkpoint_reset_and_policy_sources():
    for arg in ["--select-from", "--checkpoint"]:
        cfg = prepare([arg, "model"], {"policy": "feedback", "reset_options": {"custom": 3}})
        assert cfg["policy"] == "checkpoint"
        assert cfg["reset_options"] == {"custom": 3, "reconfigure": True}
        assert cfg["config_sources"]["reset_options"] == "evaluation"
    with pytest.raises(SystemExit):
        prepare(["--select-from", "model"], {"reset_options": {"reconfigure": False}})
    assert prepare(["--checkpoint", "model"], {"reset_options": {"reconfigure": False}})["reset_options"] == {
        "reconfigure": False}


def test_solver_yaml_does_not_silently_replace_clock():
    for option in [dict(mode="realtime_async"), dict(delay_ms=70), dict(refresh=4)]:
        with pytest.raises(SystemExit):
            prepare(["--record", "--policy", "feedback"], option)
    cfg = prepare(["--record", "--policy", "feedback", "--mode", "step"], dict(mode="realtime_async"))
    assert cfg["config_overrides"]["mode"] == dict(value="realtime_async", source="yaml")


def test_solver_seed_budget_and_source_declaration():
    from starVLA.simulation.maniskill.collection import _source_type

    with pytest.raises(SystemExit):
        prepare(["--record", "--policy", "feedback", "--per-cell", "1", "--attempts", "15"], {})
    with pytest.raises(SystemExit):
        prepare(["--record", "--policy", "feedback", "--attempts", "2", "--seed", str(2**32-1)], {})
    plugin = {"policy": "external"}
    assert _source_type(SimpleNamespace(), plugin) == "plugin"
    assert _source_type(SimpleNamespace(source_type="policy"), plugin) == "policy"
    assert _source_type(SimpleNamespace(), dict(policy="push")) == "scripted"
    with pytest.raises(ValueError, match="source_type"):
        _source_type(SimpleNamespace(source_type=" "), plugin)


def test_select_binds_actual_policy_and_isolates_seeds(tmp_path, monkeypatch):
    from starVLA.simulation.maniskill import collection
    from starVLA.simulation.scheduling import ActionSpec

    root, out = tmp_path/"run", tmp_path/"select"
    root.mkdir()
    out.mkdir()
    cfg = prepare(["--select-from", str(root), "--seed", "51", "--episodes", "2",
                   "--mode", "step", "--no-video"], {})
    cfg["action_names"] = ["a", "b"]
    (root/"validation.jsonl").write_text('{"step":2,"val_l1":0.1,"model":"best_loss_step_2.pt"}')
    (root/"best_loss_step_2.pt").touch()
    seen = []

    def load(path, config):
        config.update(policy="diffusion_checkpoint", model_name="DiffusionPolicy")
        return SimpleNamespace(action_spec=ActionSpec(24, 50, 2))

    def remember(seed, options):
        seen.append((seed, options["reconfigure"]))

    monkeypatch.setattr(collection, "load_policy", load)
    monkeypatch.setattr(collection.ms, "configure", lambda *_: None)
    monkeypatch.setattr(collection.ms, "Environment", lambda *_: SimpleNamespace(reset=remember))
    monkeypatch.setattr(collection, "Camera", lambda *_: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(collection, "run_episode", lambda *a, **kw: ({"success": True}, {}, []))
    collection.select_checkpoint(root, out, cfg, lambda _: SimpleNamespace(close=lambda: None))
    top = json.loads((out/"config.json").read_text())
    child = json.loads((out/"step_2/config.json").read_text())
    assert top["policy"] == child["policy"] == "diffusion_checkpoint"
    assert top["model_name"] == "DiffusionPolicy" and top["config_sources"]["select_from"] == "cli"
    assert "checkpoint" not in top and child["checkpoint"].endswith("best_loss_step_2.pt")
    assert seen == [(51, True), (52, True)]
