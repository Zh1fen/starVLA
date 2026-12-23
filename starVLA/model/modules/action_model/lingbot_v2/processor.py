"""LingBot input packing. Robot-specific conventions belong in the embodiment spec."""

import numpy as np
import torch
from torchvision.transforms.v2 import Resize


class LingBotProcessor:
    def __init__(self, processor, cfg, spec, statistics):
        self.processor = processor
        self.cfg = cfg
        self.resize = Resize((256, 256))
        self.cameras = tuple(spec["cameras"])
        self.slots = tuple(spec["action_slots"])
        self.state_slots = tuple(spec["state_slots"])
        if not self.cameras or len(set(self.cameras)) != len(self.cameras):
            raise ValueError("Expected unique camera names")
        self.bounds = {}
        for kind, indices, width in (
            ("action", self.slots, cfg.max_action_dim),
            ("observation.state", self.state_slots, getattr(cfg, "max_state_dim", cfg.max_action_dim)),
        ):
            if (
                not indices
                or len(indices) != len(set(indices))
                or any(type(i) != int or i < 0 or i >= width for i in indices)
            ):
                raise ValueError(f"Invalid {kind} slots: {indices}")
            stats = statistics["state" if kind == "observation.state" else "action"]
            lo, hi = (torch.tensor(stats[k], dtype=torch.float64) for k in ("q01", "q99"))
            if (
                lo.shape != (len(indices),)
                or hi.shape != lo.shape
                or not torch.isfinite(hi - lo).all()
                or (hi < lo).any()
            ):
                raise ValueError(f"Invalid {kind} normalization bounds")
            self.bounds[kind] = (lo, hi - lo + 1e-6)

    def pack(self, value, kind):
        x = torch.as_tensor(value, dtype=torch.float32)
        slots = self.slots if kind == "action" else self.state_slots
        width = (
            self.cfg.max_action_dim if kind == "action" else getattr(self.cfg, "max_state_dim", self.cfg.max_action_dim)
        )
        if not x.ndim or x.shape[-1] != len(slots) or not torch.isfinite(x).all():
            raise ValueError(f"Invalid {kind} with shape {x.shape}")
        lo, span = self.bounds[kind]
        packed = x.new_zeros(*x.shape[:-1], width)
        packed[..., slots] = ((x - lo) / span * 2 - 1).float()
        return packed

    def unpack(self, actions):
        return actions[..., self.slots]

    def unnormalize(self, actions):
        lo, span = self.bounds["action"]
        return ((torch.as_tensor(actions) + 1) / 2 * span + lo).float().numpy()

    def encode(self, example, training):
        views = example["image"]
        if isinstance(views, dict):
            views = [views[key] for key in self.cameras]
        if len(views) != len(self.cameras):
            raise ValueError(f"Expected RGB cameras {self.cameras}")
        images, grids = [], []
        for image in views:
            rgb = torch.from_numpy(np.array(image, copy=True))
            if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != torch.uint8:
                raise ValueError("Expected HWC uint8 RGB input")
            resized = self.resize(rgb.permute(2, 0, 1).contiguous().float())
            out = self.processor.image_processor(resized)
            images.append(torch.as_tensor(out["pixel_values"]))
            grids.append(torch.as_tensor(out["image_grid_thw"]).reshape(3))
        tokenizer = self.processor.tokenizer
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": str(example["lang"])}], tokenize=False, add_generation_prompt=False
        )
        lang = tokenizer(
            [text],
            padding="max_length",
            padding_side="right",
            truncation=True,
            max_length=self.cfg.tokenizer_max_length,
            return_tensors="pt",
        )
        state = torch.as_tensor(np.array(example["state"], copy=True), dtype=torch.float32).reshape(
            -1, len(self.state_slots)
        )[-1]
        batch = dict(
            images=torch.stack(images),
            img_masks=torch.ones(len(self.cameras), dtype=torch.bool),
            state=self.pack(state, "observation.state"),
            image_grid_thw=torch.stack(grids),
            lang_tokens=lang.input_ids[0],
            lang_masks=lang.attention_mask[0].bool(),
        )
        if training:
            target = torch.as_tensor(example["action"], dtype=torch.float32)
            if target.shape != (self.cfg.chunk_size, len(self.slots)) or not torch.isfinite(target).all():
                raise ValueError(f"Invalid targets {target.shape} for {len(self.slots)} axes")
            if example.get("action_is_normalized", False):
                batch["actions"] = target.new_zeros(self.cfg.chunk_size, self.cfg.max_action_dim)
                batch["actions"][:, self.slots] = target
            else:
                batch["actions"] = self.pack(target, "action")
            mask = torch.zeros_like(batch["actions"], dtype=torch.bool)
            mask[:, self.slots] = True
            if "action_is_pad" in example:
                padding = torch.as_tensor(example["action_is_pad"], dtype=torch.bool)
                if padding.shape != (self.cfg.chunk_size,):
                    raise ValueError("Invalid temporal mask")
                mask[padding] = False
            if not mask.any():
                raise ValueError("No valid action targets")
            batch["joint_mask"] = mask
        return batch
