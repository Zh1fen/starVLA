"""在 RMBench 官方评测循环和 StarVLA WebSocket 服务之间转换数据。"""

import numpy as np


class RMBenchPolicy:
    # 官方评测器只给 ws 客户端发送 prepare_case 和 trial_end。
    _robotwin_protocol = "ws"

    def __init__(self, policy):
        self.policy = policy
        self.metadata = policy.get_server_metadata()
        if self.metadata.get("policy") != "lingbot-vla-v2-robotwin":
            raise ValueError(f"Unexpected model: {self.metadata}")
        if self.metadata.get("cameras") != ["head", "left", "right"]:
            raise ValueError("Expected head/left/right camera order")
        self.trials = []
        self.case = None
        self.reset()

    def reset(self):
        self.first = True
        self.obs = None

    def run_policy(self, obs, prompt):
        images = [np.asarray(obs["vision"][name]["color"]) for name in ("cam_head", "cam_left_wrist", "cam_right_wrist")]
        if any(x.ndim != 3 or x.shape[-1] != 3 or x.dtype != np.uint8 for x in images):
            raise ValueError("Expected three RGB uint8 frames")
        parts = []
        for side in ("left", "right"):
            for component, dim in (("arm", 6), ("ee", 1)):
                key = f"{side}_{component}_joint_state"
                v = np.asarray(obs["state"][key], dtype=np.float32).reshape(-1)
                if v.size != dim or not np.isfinite(v).all():
                    raise ValueError(f"Invalid {key}")
                parts.append(v)
        sample = dict(image=images, state=np.concatenate(parts), lang=prompt)
        reply = self.policy.predict_action(dict(examples=[sample], reset=self.first))
        if not reply.get("ok"):
            raise RuntimeError(reply)
        actions = np.asarray(reply["data"]["actions"], dtype=np.float32)
        if actions.shape != (self.metadata["chunk_size"], 14) or not np.isfinite(actions).all():
            raise ValueError(f"Invalid LingBot action chunk: {actions.shape}")
        self.first = False
        return actions

    def call(self, func_name, obs=None):
        if func_name == "prepare_case":
            self.case = dict(obs)
        elif func_name == "reset":
            self.reset()
        elif func_name == "update_obs":
            self.obs = obs
        elif func_name == "get_action":
            return self.run_policy(self.obs, self.obs["instruction"])
        elif func_name == "trial_end":
            self.trials.append({**self.case, **obs})
            self.case = None
        else:
            raise NotImplementedError(func_name)
