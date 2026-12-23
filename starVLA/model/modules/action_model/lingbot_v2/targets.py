"""Online frozen targets for the LingBot 6B alignment heads.
Adapted from Robbyant/lingbot-vla-v2 module_utils.py (951475ae, Apache 2.0).
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

TARGETS = ("depth_targets", "future_depth_targets", "future_video_targets", "future_video_current_patch")


def primary_rgb(sample, key, camera):
    """Use the same primary view as the policy, including named multi-view input."""
    views = sample[key]
    image = views[camera] if isinstance(views, dict) else views[0]
    return np.asarray(image)


class FrozenTeachers:
    """Keep frozen networks outside the trainable policy, optimizer and state_dict."""

    def __init__(self, paths, config, device):
        from starVLA.model.modules.vision_teacher.moge.model.v2 import MoGeModel
        from starVLA.model.modules.vision_teacher.lingbot_depth.model.v2 import MDMModel
        from starVLA.model.modules.vision_teacher.dino_video.teacher import build_dino_video_teacher

        self.device = device
        for key in ("moge", "depth", "video", "video_config"):
            if not Path(paths[key]).is_file():
                raise FileNotFoundError(paths[key])
        self.moge = MoGeModel.from_pretrained(paths["moge"]).eval().requires_grad_(False).to(device)
        self.depth = MDMModel.from_pretrained(paths["depth"]).eval().requires_grad_(False).to(device)
        video_cfg = dict(config["video"])
        if device.type == "cpu":
            video_cfg["attention_mode"] = "sdpa_block_causal"
        self.video = build_dino_video_teacher(
            dict(video_cfg, ckpt_path=paths["video"], config_path=paths["video_config"], device=device)
        )
        self.video_size = config["video"]["input_size"]

    def _depth(self, rgb):
        estimate = self.moge.infer(rgb, resolution_level=3, num_tokens=256, apply_mask=False, use_fp16=rgb.is_cuda)[
            "depth"
        ]
        estimate = torch.nan_to_num(estimate, nan=0.0, posinf=0.0, neginf=0.0)
        features, _ = self.depth.infer_feat(
            rgb, estimate, depth_down_scale=1, resolution_level=3, num_tokens=256, enable_depth_mask=False
        )
        return features.flatten(2).transpose(1, 2).contiguous().bfloat16()

    @torch.no_grad()
    def __call__(self, examples, primary_camera="head"):
        def images(key):
            views = np.stack([primary_rgb(x, key, primary_camera) for x in examples])
            if views.dtype != np.uint8 or views.shape[-1] != 3:
                raise ValueError("Expected uint8 RGB views for alignment")
            rgb = torch.from_numpy(views).to(device=self.device, dtype=torch.float32).permute(0, 3, 1, 2)
            return F.interpolate(rgb, size=(256, 256), mode="bilinear", align_corners=False, antialias=True) / 255.0

        current, future = images("image"), images("future_image")
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            depth = self._depth(current)
            future_depth = self._depth(future)
            frames = F.interpolate(
                torch.cat((current, future)), size=(self.video_size,) * 2, mode="bilinear", align_corners=False
            )
            mean = frames.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
            std = frames.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
            start, end = ((frames - mean) / std).chunk(2)
            # Released video teacher uses a warm-up frame, the current frame and one future frame.
            video = torch.stack([start, start, end], dim=2)
            future_patch, current_patch = self.video.get_future_feature(video, return_current=True, current_index=1)
        return dict(zip(TARGETS, (depth, future_depth, future_patch, current_patch)))
