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
