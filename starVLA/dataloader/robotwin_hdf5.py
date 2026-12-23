"""Read unmodified RoboTwin 2.0 ALOHA demonstration folders for StarVLA."""

import bisect
import json
from pathlib import Path


import cv2
import h5py
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset

from .embodiment import load_embodiment


class RoboTwinDataset(Dataset):
    def __init__(self, root, tasks, split, horizon, statistics, future=False, seed=0):
        self.future = future
        self.seed = seed
        self.epoch = 0
        self.horizon = horizon
        self.episodes = []
        self.ends = []
        self.lo = np.asarray(statistics["q01"], dtype=np.float64)
        self.span = np.asarray(statistics["q99"], dtype=np.float64) - self.lo + 1e-6
        for task in tasks:
            folder = Path(root) / task / split
            paths = sorted((folder / "data").glob("episode*.hdf5"))
            if not paths:
                raise FileNotFoundError(f"No episodes in {folder}/data")
            for path in paths:
                texts = json.loads((folder / "instructions" / f"{path.stem}.json").read_text())["seen"]
                with h5py.File(path, "r") as ep:
                    steps = len(ep["joint_action/vector"]) - 1
                if steps > 0 and texts:
                    self.episodes.append((path, texts))
                    self.ends.append(steps + (self.ends[-1] if self.ends else 0))
        if not self.episodes:
            raise ValueError("No usable episodes")

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        episode = bisect.bisect_right(self.ends, index)
        t = index - (self.ends[episode - 1] if episode else 0)
        path, texts = self.episodes[episode]
        with h5py.File(path, "r") as ep:
            images = []
            for camera in ("head", "left", "right"):
                jpeg = ep[f"observation/{camera}_camera/rgb"][t]
                # RoboTwin writes RGB arrays directly through cv2.imencode.
                images.append(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR))
            qpos = ep["joint_action/vector"][t : t + self.horizon + 1].astype(np.float32)
            if self.future:
                camera = ep["observation/head_camera/rgb"]
                encoded = camera[min(t + self.horizon - 1, len(camera) - 1)]
                future = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
        count = len(qpos) - 1
        actions = np.pad(qpos[1:], ((0, self.horizon - count), (0, 0)), mode="edge")
        # The trainer compares predict_action against example["action"] in normalized units.
        normalized = (actions - self.lo) / self.span * 2 - 1
        return {
            "image": images,
            "state": qpos[0],
            "action": normalized.astype(np.float32),
            "action_is_normalized": True,
            "action_is_pad": np.arange(self.horizon) >= count,
            "lang": texts[(self.seed + index + self.epoch) % len(texts)],
            **({"future_image": [future]} if self.future else {}),
        }


def collate(samples):
    return samples


def make_dataloader(cfg):
    data = cfg.datasets.vla_data
    spec = load_embodiment(cfg.framework.assets, cfg.framework.get("embodiment"))
    if spec["name"] != "robotwin" or spec["cameras"] != ["head", "left", "right"]:
        raise ValueError("The RoboTwin HDF5 reader requires the three ALOHA cameras")
    stats = {"robotwin": spec["statistics"]}
    if not dist.is_initialized() or dist.get_rank() == 0:
        if not cfg.trainer.get("is_resume", False):
            (Path(cfg.output_dir) / "dataset_statistics.json").write_text(json.dumps(stats, indent=2))
    dataset = RoboTwinDataset(
        data.data_root_dir,
        data.data_mix.split(","),
        data.split,
        cfg.framework.action_horizon,
        stats["robotwin"]["action"],
        future=cfg.framework.get("use_alignment", False),
        seed=cfg.seed,
    )
    return DataLoader(
        dataset,
        batch_size=data.per_device_batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(cfg.seed),
        drop_last=True,
        num_workers=data.num_workers,
        collate_fn=collate,
    )
