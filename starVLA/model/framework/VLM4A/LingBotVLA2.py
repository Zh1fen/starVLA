"""LingBot-VLA v2 with an explicit embodiment and offline processor assets."""

from dataclasses import dataclass
import json
from pathlib import Path

import torch
from starVLA.model.framework.base_framework import baseframework
from starVLA.model.tools import FRAMEWORK_REGISTRY


@dataclass
class LingBotVLA2DefaultConfig:
    name: str = "LingBotVLA2"
    assets: str = "playground/Checkpoints/lingbot_v2_robotwin_starvla"
    action_horizon: int = 50
    action_dim: int | None = None
    precision: str = "bfloat16"
    train_expert_only: bool = False
    # Auxiliary teacher features are optional for action-only finetuning.
    use_alignment: bool = False


@FRAMEWORK_REGISTRY.register("LingBotVLA2")
class LingBotVLA2(baseframework):
    def __init__(self, config):
        super().__init__()
        # Do not import CUDA kernels when the registry discovers unrelated models.
        from transformers import AutoConfig, AutoProcessor
        from starVLA.dataloader.embodiment import load_embodiment
        from starVLA.model.modules.action_model.lingbot_v2.configuration_lingbot_vla import LingbotVLAV2Config
        from starVLA.model.modules.action_model.lingbot_v2.flow_matching import LingBotFlowMatching
        from starVLA.model.modules.action_model.lingbot_v2.processor import LingBotProcessor

        defaults = LingBotVLA2DefaultConfig()
        fw = config.framework
        assets = Path(fw.get("assets", defaults.assets))
        processor = assets / "processor"
        settings = json.loads((assets / "architecture.json").read_text())
        settings.update(
            tokenizer_path=str(processor),
            attention_implementation="eager",
            use_cache=True,
            freeze_vision_encoder=fw.get("freeze_vision_encoder", False),
            train_expert_only=fw.get("train_expert_only", defaults.train_expert_only),
        )
        cfg = LingbotVLAV2Config(**settings)
        cfg.use_cache = True
        qwen = AutoConfig.from_pretrained(processor, local_files_only=True)
        for key in (
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "rms_norm_eps",
            "rope_theta",
            "vocab_size",
            "max_position_embeddings",
            "hidden_act",
            "tie_word_embeddings",
        ):
            setattr(cfg, key, getattr(qwen.text_config, key))
        cfg.vision_config = qwen.vision_config
        spec = load_embodiment(assets, fw.get("embodiment"))
        if fw.get("action_horizon", defaults.action_horizon) != cfg.chunk_size or fw.get(
            "action_dim", len(spec["action_slots"])
        ) != len(spec["action_slots"]):
            raise ValueError("Action width or horizon disagrees with the embodiment or model")
        self.use_alignment = fw.get("use_alignment", defaults.use_alignment)
        self.teacher_paths = fw.get("teachers", None)
        self.teacher_cpu = fw.get("teacher_cpu", False)
        self._teachers = None
        self.processor = LingBotProcessor(
            AutoProcessor.from_pretrained(processor, padding_side="right", local_files_only=True),
            cfg,
            spec,
            spec["statistics"],
        )
        self.policy = LingBotFlowMatching(cfg, eval=False)
        self.policy.joint_model.gradient_checkpointing = fw.get("gradient_checkpointing", False)
        self.policy.joint_model.vlm.model.visual.gradient_checkpointing = (
            self.policy.joint_model.gradient_checkpointing
        )
        del self.policy.joint_model.action_expert.lm_head
        if not cfg.use_lm_head:
            del self.policy.joint_model.vlm.lm_head
        if not self.use_alignment:
            # Query tokens and shared projections participate in action prediction.
            for name, param in self.policy.named_parameters():
                if "_align_head." in name:
                    param.requires_grad_(False)
        precision = fw.get("precision", defaults.precision)
        self.policy.to(dtype={"float32": torch.float32, "bfloat16": torch.bfloat16}[precision])

    def _batch(self, examples, training):
        ref = self.policy.action_in_proj.weight
        items = [self.processor.encode(sample, training) for sample in examples]
        result = {}
        for key in items[0]:
            value = torch.stack([item[key] for item in items])
            result[key] = value.to(device=ref.device, dtype=ref.dtype if value.is_floating_point() else value.dtype)
        return result

    def fsdp_layer_types(self):
        joint = self.policy.joint_model
        return {
            type(joint.vlm.model.visual.blocks[0]),
            type(joint.vlm.model.language_model.layers[0]),
            type(joint.action_expert.model.layers[0]),
        }

    def forward(self, examples, noise=None, time=None, predict=False, **kwargs):
        if predict:
            return self.predict_action(examples, noise=noise)
        batch = self._batch(examples, training=True)
        mask = batch.pop("joint_mask")
        if self.use_alignment:
            from starVLA.model.modules.action_model.lingbot_v2.targets import TARGETS, FrozenTeachers

            if any(k in x for k in TARGETS for x in examples):
                if not all(k in x for k in TARGETS for x in examples):
                    raise ValueError(f"Each sample needs all cached targets {TARGETS}, or none")
                for name in TARGETS:
                    batch[name] = torch.stack([torch.as_tensor(x[name]) for x in examples]).to(batch["state"].device)
            else:
                if not self.teacher_paths:
                    raise ValueError("Alignment requires teacher paths or cached targets")
                if self._teachers is None:
                    # Lazy initialization must not advance the policy's diffusion RNG.
                    device = torch.device("cpu") if self.teacher_cpu else batch["state"].device
                    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                        self._teachers = FrozenTeachers(self.teacher_paths, self.policy.config.align_params, device)
                batch.update(
                    {
                        k: v.to(batch["state"].device)
                        for k, v in self._teachers(examples, self.processor.cameras[0]).items()
                    }
                )
        outputs = self.policy(**batch, noise=noise, time=time, loss_type=self.policy.config.loss_type)
        losses, depth, future_depth, video, _, balance, router_z, metrics = outputs[:8]
        fm = (losses * mask).sum() / mask.sum().clamp_min(1)
        total = fm + depth + future_depth + video + balance + router_z
        scalars = {
            "flow_loss": fm,
            "depth_loss": depth,
            "future_depth_loss": future_depth,
            "video_loss": video,
            "balance_loss": balance,
            "router_z_loss": router_z,
        }
        scalars.update(
            {
                key: value
                for key, value in metrics.items()
                if key.startswith("align/") and torch.is_tensor(value) and value.numel() == 1
            }
        )
        return {"action_loss": total, **{k: torch.as_tensor(v, device=fm.device).detach() for k, v in scalars.items()}}

    @torch.no_grad()
    def predict_action(self, examples, noise=None, **kwargs):
        if isinstance(examples, dict):
            examples = [examples]
        batch = self._batch(examples, training=False)
        if noise is not None:
            noise = noise.to(batch["state"]).clone()
        actions = self.policy.sample_actions(**batch, noise=noise)
        return {"normalized_actions": self.processor.unpack(actions.float().cpu()).numpy()}
