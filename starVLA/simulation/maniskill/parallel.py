"""多个独立的步进环境录制原生轨迹。每个进程单独建物理场景、渲染器和 HDF5。"""
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from time import monotonic

from ..settings import mark_sources
from .collection import run_series
from .trajectory import Trajectories, merge_native


def partitions(seed, episodes, workers):
    if type(workers) is not int or not 1 <= workers <= episodes:
        raise ValueError("并行数必须为正整数且不超过回合数")
    n, more = divmod(episodes, workers)
    groups = []
    for i in range(workers):
        count = n + (i < more)
        groups.append((seed, count))
        seed += count
    return groups


def _record(cfg, make, directory):
    # spawn 的新解释器没有父进程的 PhysX、CUDA、Vulkan 或 HDF5 状态。
    directory.mkdir(parents=True, exist_ok=False)
    run_series(cfg, make, directory, record=True, partition=True)


def gather(directories, groups):
    """按分配顺序合并。失败的尝试保留在分母中，只有通过验证的示范获得全局编号。"""
    trials = []
    saved = 0
    for worker, (directory, (first, count)) in enumerate(zip(directories, groups, strict=True)):
        report = json.loads((directory/"results.json").read_text())
        episodes = report["episodes"]
        if [r["seed"] for r in episodes] != list(range(first, first+count)):
            raise ValueError(f"并行录制进程 {worker} 的重置种子或数量与分配不符")
        if any(type(r.get("replay_success")) is not bool for r in episodes):
            raise ValueError(f"并行录制进程 {worker} 缺少回放结果")
        verified = sum(r["replay_success"] for r in episodes)
        if (report.get("completed", count) != count or report.get("requested", count) != count
                or report.get("verified", verified) != verified):
            raise ValueError(f"并行录制进程 {worker} 的结果统计不一致")
        if not verified and any((directory/k).exists() for k in (
                "trajectory.h5", "trajectory.json", "record.json", "sources.jsonl", ".recording")):
            raise ValueError(f"并行录制进程 {worker} 零成功却存在归档或未完成标记")
        archive = Trajectories(directory) if verified else None
        local = 0
        for index, row in enumerate(episodes):
            row.update(worker=worker, worker_episode=index, trial=len(trials), merged_episode=None)
            if row["replay_success"]:
                if (local >= len(archive.rows) or archive.rows[local]["episode_seed"] != row["seed"]
                        or archive.origins[archive.rows[local]["episode_id"]]["source_uid"] != row["source_uid"]):
                    raise ValueError(f"并行录制进程 {worker} 的轨迹编号、来源或种子不符")
                row["merged_episode"] = saved
                saved += 1
                local += 1
            trials.append(row)
        if archive is not None and local != len(archive.rows):
            raise ValueError(f"并行录制进程 {worker} 的保存数量不一致")
    return trials, saved


def parallel_record(cfg, make, out):
    start = monotonic()
    workers = cfg["parallel"]
    groups = partitions(cfg["seed"], cfg["episodes"], workers)
    directories = [out/"workers"/f"{i:03d}" for i in range(workers)]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        jobs = []
        for directory, (seed, episodes) in zip(directories, groups, strict=True):
            worker = dict(cfg, seed=seed, episodes=episodes, parallel=1)
            mark_sources(worker, "partition", "seed", "episodes", "parallel")
            jobs.append(pool.submit(_record, worker, make, directory))
        for job in jobs:
            job.result()
    trials, saved = gather(directories, groups)
    # 所有进程结束、编号和来源核对通过才发布可供 --replay 使用的合并归档。
    if saved:
        valid = sorted({row["worker"] for row in trials if row["replay_success"]})
        merge_native([directories[i] for i in valid], out/"merged", allow_single=True)
    elapsed = monotonic()-start
    result = dict(episodes=trials, requested=cfg["episodes"], completed=len(trials),
                  successes=sum(x["success"] is True for x in trials), verified=saved,
                  parallel=workers, wall_seconds=elapsed, verified_per_second=saved/elapsed)
    (out/"results.json").write_text(json.dumps(result, indent=2))
    if not saved:
        raise RuntimeError("没有成功且可复现的轨迹，详见 results.json")
    print(f"已合并 {saved}/{len(trials)} 条可重放示范到 {out/'merged'}，用时 {elapsed:.2f} 秒")
