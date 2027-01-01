"""在 Linux 上等待指定 GPU，显存连续达标后执行一次命令。只依赖 Python 标准库。"""

import argparse
import errno
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", required=True, type=int, help="nvidia-smi 显示的物理卡号")
    parser.add_argument("--min-free-gib", required=True, type=int, help="空闲显存下限，单位 GiB")
    parser.add_argument("--interval", type=int, default=30, help="轮询秒数，默认 30")
    parser.add_argument("--checks", type=int, default=3, help="连续达标次数，默认 3")
    parser.add_argument("--require", type=Path, action="append", default=[], help="必需文件或目录，可重复")
    parser.add_argument("--mount", nargs=2, metavar=("PATH", "SOURCE"), help="用 findmnt 核对挂载源")
    parser.add_argument("--cancel-file", type=Path, help="等待时发现此文件即取消，不影响已启动的任务")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="在 -- 后传入命令及参数")
    args = parser.parse_args(argv)
    if args.gpu < 0 or min(args.min_free_gib, args.interval, args.checks) < 1:
        parser.error("卡号必须非负，显存、间隔和次数必须为正整数")
    if args.command[:1] != ["--"] or len(args.command) < 2:
        parser.error("请在 -- 后指定要执行的命令")
    args.command = args.command[1:]
    return args


def check_paths(args):
    if args.mount:
        path, expected = args.mount
        source = subprocess.check_output(
            ["findmnt", "-n", "-o", "SOURCE", "-T", path], text=True, timeout=15
        ).strip()
        if source != expected:
            raise RuntimeError(f"{path} 挂载源为 {source}，要求 {expected}")
    for path in args.require:
        if not path.exists():
            raise FileNotFoundError(f"缺少必要路径 {path}")


def sample(gpu):
    output = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid,memory.total,memory.free",
         "--format=csv,noheader,nounits"],
        text=True, timeout=15,
    )
    uuid, total, free = (field.strip() for field in output.split(","))
    if not uuid.startswith("GPU-") or not 0 <= int(free) <= int(total):
        raise ValueError(f"无法识别显卡信息 {output!r}")
    return uuid, int(total), int(free)


def try_lock(lock, uuid):
    # Linux 抽象套接字在同一网络命名空间内互斥，进程退出后自动释放，不依赖 SSHFS 文件锁。
    try:
        lock.bind(f"\0starvla-wait-{uuid}")
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        return False
    return True


def wait_and_run(args):
    check_paths(args)
    threshold = args.min_free_gib * 1024
    target = None
    streak = 0
    while True:
        if args.cancel_file and args.cancel_file.exists():
            logging.info("已取消等待")
            return 130
        uuid, total, free = sample(args.gpu)
        if target is None:
            target = uuid
        if uuid != target or total < threshold:
            raise RuntimeError(f"显卡身份变化或总显存不足，GPU {args.gpu} {uuid} 共 {total} MiB")
        streak = streak + 1 if free >= threshold else 0
        logging.info("GPU %s 空闲 %d MiB，要求 %d MiB，连续达标 %d/%d",
                     args.gpu, free, threshold, streak, args.checks)
        if streak >= args.checks:
            with socket.socket(socket.AF_UNIX) as lock:
                if not try_lock(lock, uuid):
                    logging.info("同一张卡已有本工具启动的任务，继续等待")
                else:
                    check_paths(args)
                    current, _, free = sample(args.gpu)
                    if current != target:
                        raise RuntimeError("启动前显卡身份变化")
                    if args.cancel_file and args.cancel_file.exists():
                        logging.info("已取消等待")
                        return 130
                    if free >= threshold:
                        logging.info("复核通过，启动 %s，CUDA_VISIBLE_DEVICES=%s", args.command[0], uuid)
                        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
                        result = subprocess.run(args.command, env=env, pass_fds=(lock.fileno(),))
                        code = result.returncode
                        logging.info("任务已结束，返回码 %d", code)
                        return code if code >= 0 else 128 - code
                    logging.info("启动前空闲显存回落至 %d MiB，重新等待", free)
            streak = 0
        time.sleep(args.interval)


def main(argv):
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
    try:
        return wait_and_run(parse_args(argv))
    except KeyboardInterrupt:
        logging.warning("用户中断")
        return 130
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        logging.error("停止排队或启动失败，%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
