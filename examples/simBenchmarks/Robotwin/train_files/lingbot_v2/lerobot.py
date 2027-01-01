"""在 StarVLA 的 LeRobot 采样流程中保留 LingBot 的 ALOHA 动作和视觉监督。"""

import numpy as np

from starVLA.dataloader.embodiment import load_embodiment
from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset


class LingBotRoboTwinDataset(LeRobotSingleDataset):
    def __init__(self, **kwargs):
        cfg = kwargs["data_cfg"]
        if not cfg.get("embodiment"):
            raise ValueError("请指定与 LingBot 训练配置一致的本体描述文件")
        spec = load_embodiment(explicit=cfg.embodiment, assets=None)
        if spec["name"] != "robotwin" or spec["cameras"] != ["head", "left", "right"]:
            raise ValueError("LingBot RoboTwin 需要 ALOHA 三路相机描述")
        if cfg.get("action_mode", "abs") != "abs" or not cfg.get("include_state", False):
            raise ValueError("LingBot RoboTwin 需要绝对动作和原始关节状态")
        self.fixed_statistics = {"robotwin": spec["statistics"]}
        self.future = cfg.use_alignment
        self.horizon = int(cfg.action_horizon)
        if kwargs["modality_configs"]["action"].delta_indices != list(range(self.horizon)):
            raise ValueError("动作时间索引与 LingBot 的预测长度不一致")
        super().__init__(**kwargs)

    def _get_delta_indices(self):
        offsets = super()._get_delta_indices()
        if self.future:
            # 只多解码一张主视角。基类会将越界视频帧截到本回合末帧。
            offsets["video.cam_high"] = np.array([0, self.horizon - 1])
        return offsets

    def get_step_data(self, trajectory_id, base_index):
        data = super().get_step_data(trajectory_id, base_index)
        length = self.trajectory_lengths[self.get_trajectory_index(trajectory_id)]
        data["action_is_pad"] = base_index + np.arange(self.horizon) >= length
        return data

    def _pack_sample(self, data):
        # 公开 LeRobot 数据的 action[t] 已对应原始示范的 qpos[t+1]。
        # 保留连续夹爪与原始关节值，由 LingBotProcessor 按权重的分位数归一化一次。
        def joints(modality):
            return np.concatenate([data[key] for key in self.modality_keys[modality]], axis=1).astype(np.float32)

        pad = data["action_is_pad"]
        actions = joints("action")
        if pad.all():
            raise ValueError("当前回合没有可用的动作目标")
        if pad.any():
            actions[pad] = actions[(~pad).sum() - 1]
        sample = {
            "image": [data[key][0] for key in self.modality_keys["video"]],
            "lang": data[self.modality_keys["language"][0]][0],
            "state": joints("state")[0],
            "action": actions,
            "action_is_pad": pad,
        }
        if self.future:
            sample["future_image"] = [data["video.cam_high"][1]]
        return sample
