"""旧命令兼容层。新实验使用 examples.simBenchmarks.ManiSkill.run。"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.simBenchmarks.ManiSkill import run
from examples.simBenchmarks.ManiSkill.experts.panda import cell  # noqa: F401 兼容旧导入


def record(folder, seed, per_cell, attempts):
    return run.main(["--policy", "feedback", "--record", "--output", str(folder),
                     "--seed", str(seed), "--per-cell", str(per_cell), "--attempts", str(attempts),
                     "--no-video"])


def replay(source, dest):
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        return run.main(["--replay", str(source), "--collect", str(dest), "--no-video",
                         "--output", str(Path(temp) / "replay")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    make = modes.add_parser("record")
    make.add_argument("--output", type=Path, required=True)
    make.add_argument("--seed", type=int, default=4100)
    make.add_argument("--per-cell", type=int, default=4)
    make.add_argument("--attempts", type=int, default=1000)
    convert = modes.add_parser("replay")
    convert.add_argument("--source", type=Path, required=True)
    convert.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "record":
        record(args.output, args.seed, args.per_cell, args.attempts)
    else:
        replay(args.source, args.dataset)


if __name__ == "__main__":
    main()
