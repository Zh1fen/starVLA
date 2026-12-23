"""用官方 LeRobot v3 数据读取器向 StarVLA ACT 提供完整动作块。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, RandomSampler

from starVLA.model.framework.VM4A.ACT import ACT

VIEWS = ["front", "wrist"]


class Demonstrations:
    def __init__(self, root, horizon):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
        repo = f"local/{root.name}"
        meta = LeRobotDatasetMetadata(repo_id=repo, root=root)
        self.data = LeRobotDataset(repo_id=repo, root=root, video_backend="pyav",
                                   delta_timestamps={"action": [i/meta.fps for i in range(horizon)]})
        # 不把尾部填充或下一条轨迹的动作当作监督信号。
        self.valid = []
        for i in range(meta.total_episodes):
            ep = meta.episodes[i]
            self.valid.extend(range(ep["dataset_from_index"], ep["dataset_to_index"]-horizon+1))
        if not self.valid:
            raise ValueError("没有足够长的轨迹")
        self.size = int(meta.features["observation.images.front"]["shape"][0])
        self.fps = meta.fps
        self.action_dim = int(meta.features["action"]["shape"][0])

    def __len__(self):
        return len(self.valid)

    def __getitem__(self, index):
        item = self.data[self.valid[index]]
        if item["action_is_pad"].any():
            raise ValueError("动作块出现跨轨迹填充")
        images = [(item[f"observation.images.{key}"].permute(1, 2, 0) * 255)
                  .round().byte().numpy() for key in VIEWS]
        return dict(image=images, state=item["observation.state"].numpy(), action=item["action"].numpy())


def load_policy(checkpoint, cfg):
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    f = weights["framework"]
    if (f["chunk_size"], f["image_size"][0], weights["fps"]) != (
            cfg["horizon"], cfg["size"], cfg["control_hz"]):
        raise ValueError("权重与任务的动作长度、图像尺寸或控制频率不匹配")
    if f["action_dim"] != (8 if cfg["control"] == "pd_joint_pos" else 7):
        raise ValueError("权重与控制器动作维度不匹配")
    model = ACT(OmegaConf.create({"framework": f}))
    model.load_state_dict(weights["model"])
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    def predict(obs):
        result = model.predict_action(examples=[dict(image=obs["image"], state=obs["state"])])
        return result["normalized_actions"][0]
    return predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if min(args.batch_size, args.horizon, args.steps) < 1:
        parser.error("批量、动作长度和步数必须为正数")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = Demonstrations(args.dataset, args.horizon)
    args.output.mkdir(parents=True, exist_ok=False)
    sampler = RandomSampler(data, replacement=True, num_samples=args.steps * args.batch_size)
    loader = DataLoader(data, batch_size=args.batch_size, sampler=sampler, collate_fn=list)
    framework = dict(name="ACT", state_dim=16, action_dim=data.action_dim, chunk_size=args.horizon,
                     image_size=[data.size, data.size], image_keys=VIEWS,
                     pretrained_backbone_weights=None)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ACT(OmegaConf.create({"framework": framework})).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    print("device", device, "training windows", len(data), flush=True)
    with (args.output/"loss.jsonl").open("x") as log:
        for step, examples in enumerate(loader, 1):
            opt.zero_grad(set_to_none=True)
            loss = model(examples=examples)["action_loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError(step)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            line = json.dumps(dict(step=step, loss=loss.item(), grad_norm=norm.item()))
            print(line, file=log, flush=True)
            if step == 1 or step == args.steps or step % 20 == 0:
                print(line, flush=True)
    torch.save(dict(framework=framework, fps=data.fps, model=model.state_dict()),
               args.output/"act.pt")
    (args.output/"train.json").write_text(json.dumps(vars(args), default=str, indent=2))


if __name__ == "__main__":
    main()
