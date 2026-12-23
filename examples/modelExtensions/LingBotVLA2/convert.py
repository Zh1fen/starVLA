"""Convert the released LingBot-VLA v2 6B Base or RoboTwin HF shards to StarVLA."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

import torch
import yaml
from safetensors import safe_open
from safetensors.torch import save_file


def native_key(key):
    if not key.startswith("model."):
        raise ValueError(f"Unexpected weight {key}")
    path = key.removeprefix("model.")
    if path.startswith("qwenvl_with_expert.qwenvl."):
        return "policy.joint_model.vlm." + path.removeprefix("qwenvl_with_expert.qwenvl.")
    if path.startswith("qwenvl_with_expert.qwen_expert."):
        return "policy.joint_model.action_expert." + path.removeprefix("qwenvl_with_expert.qwen_expert.")
    if path.startswith("qwenvl_with_expert."):
        raise ValueError(key)
    return "policy." + path


def convert(args, out):
    root = args.checkpoint
    base = args.release == "base"
    if base:
        if json.loads((root / "config.json").read_text()).get("vlm_family") != "qwen3_vl":
            raise ValueError("Expected the Qwen3-VL 6B Base release")
        architecture = json.loads(Path(__file__).with_name("architecture_6b.json").read_text())
    else:
        raw = yaml.safe_load((root.parents[2] / "lingbotvla_cli.yaml").read_text())
        cfg = {**raw["model"], **raw["train"]}
        if (cfg["chunk_size"], cfg["max_action_dim"], cfg["expert_hidden_size"]) != (50, 55, 768):
            raise ValueError("Expected the 6B RoboTwin release")
        if cfg.get("vlm_causal") is not True:
            raise ValueError("Expected causal prefix attention for the RoboTwin 50K checkpoint")
        # Drop training infrastructure, paths to teachers and unrelated optimizer options.
        keep = """vlm_causal post_training qwen3vl_use_vision_boundaries action_dim action_fp32 adanorm_time align_params attention_implementation
        bias_update_speed chunk_size enable_expert_vision expert_hidden_size expert_intermediate_size
        final_norm_adanorm freeze_vision_encoder loss_type max_action_dim max_state_dim
        moe_implementation n_action_steps num_steps precompute_grid_thw routed_scaling_factor
        router_activation router_z_loss_coeff sequence_wise_loss_coeff sequence_wise_mode
        token_moe_intermediate_size token_moe_layers token_num_experts token_shared_intermediate_size
        token_top_k tokenizer_max_length train_expert_only train_state_proj use_lm_head use_moe
        use_shared_expert_gate vit_attn_implementation vocab_size""".split()
        architecture = {k: cfg[k] for k in keep if k in cfg}
        for section in architecture["align_params"].values():
            if isinstance(section, dict):
                for key in list(section):
                    if key.endswith("_path"):
                        del section[key]
    (out / "architecture.json").write_text(json.dumps(architecture, indent=2))
    proc = out / "processor"
    proc.mkdir()
    for name in (
        "config.json",
        "preprocessor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.json",
        "vocab.json",
        "merges.txt",
        "video_preprocessor_config.json",
    ):
        shutil.copyfile(args.processor / name, proc / name)

    norm = {}
    if not base:
        from starVLA.dataloader.embodiment import robotwin_embodiment

        stats = json.loads(args.stats.read_text())["norm_stats"]
        (out / "norm_stats.json").write_text(json.dumps(stats, indent=2))
        spec = robotwin_embodiment(stats)
        (out / "embodiment.json").write_text(json.dumps(spec, indent=2))
        norm = {spec["name"]: spec["statistics"]}
    (out / "dataset_statistics.json").write_text(json.dumps(norm, indent=2))
    config = {
        "framework": {
            "name": "LingBotVLA2",
            "assets": str(args.output_dir),
            "action_horizon": 50,
            "precision": "bfloat16",
        },
        "trainer": {"pretrained_checkpoint": None},
    }
    if base:
        config["framework"]["embodiment"] = None
    else:
        config["framework"]["action_dim"] = len(spec["action_slots"])
    (out / "config.yaml").write_text(yaml.safe_dump(config))

    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    if base and len(index) != 1708:
        raise ValueError("Expected the 1708 tensors of the released 6B Base")
    mapping = {k: native_key(k) for k in index}
    if len(set(mapping.values())) != len(index):
        raise ValueError("Non-unique parameter mapping")
    tensors = {}
    for shard in sorted(set(index.values())):
        if Path(shard).name != shard:
            raise ValueError(shard)
        with safe_open(root / shard, framework="pt", device="cpu") as src:
            if set(src.keys()) != {key for key in index if index[key] == shard}:
                raise ValueError(f"Index mismatch in {shard}")
            for key in src.keys():
                tensors[mapping[key]] = src.get_tensor(key)
    dest = out / "checkpoints/model.safetensors"
    dest.parent.mkdir()
    print(f"Saving {len(tensors)} tensors, preserving source precision")
    save_file(tensors, dest)
    with safe_open(dest, framework="pt") as exported:
        if set(exported.keys()) != set(tensors):
            raise RuntimeError("Missing keys after conversion")
        for key, source in tensors.items():
            target = exported.get_tensor(key)
            if source.dtype != target.dtype or not torch.equal(target, source):
                raise RuntimeError(f"Conversion mismatch in {key}")
    (out / "weight_map.json").write_text(json.dumps(mapping, indent=2))
    print(f"Verified {len(tensors)} tensors")


def main():
    parser = argparse.ArgumentParser()
    for flag in ("checkpoint", "processor", "output-dir"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--release", choices=["base", "robotwin"], required=True)
    parser.add_argument(
        "--stats",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "simBenchmarks/Robotwin/train_files/lingbot_v2/robotwin_stats.json",
    )
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a new output directory")
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir.parent) as tmp:
        stage = Path(tmp) / "converted"
        stage.mkdir()
        convert(args, stage)
        stage.rename(args.output_dir)


if __name__ == "__main__":
    main()
