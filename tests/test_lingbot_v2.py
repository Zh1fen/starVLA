"""Offline tests for the LingBot RoboTwin release. No pretrained model required."""

import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from examples.modelExtensions.LingBotVLA2.convert import native_key
from starVLA.dataloader.embodiment import load_embodiment, robotwin_embodiment
from starVLA.model.modules.action_model.lingbot_v2.processor import LingBotProcessor


class TestLingBotV2(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "examples/simBenchmarks/Robotwin/train_files/lingbot_v2"
        stats = json.loads((path / "robotwin_stats.json").read_text())["norm_stats"]
        self.spec = robotwin_embodiment(stats)
        self.proc = LingBotProcessor(None, SimpleNamespace(max_action_dim=55), self.spec, self.spec["statistics"])

    def test_embodiment_priority_and_precision(self):
        from tempfile import TemporaryDirectory

        recipe = Path(__file__).resolve().parents[1] / "examples/simBenchmarks/Robotwin/train_files/lingbot_v2"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "framework.embodiment"):
                load_embodiment(root)
            raw = json.loads((recipe / "robotwin_stats.json").read_text())["norm_stats"]
            raw["action.effector.position"]["q01"] = [0.012345678901, 0.023456789012]
            (root / "norm_stats.json").write_text(json.dumps(raw))
            bounds = load_embodiment(root)["statistics"]["action"]["q01"]
            self.assertEqual([bounds[6], bounds[13]], raw["action.effector.position"]["q01"])
            (root / "embodiment.json").write_text(json.dumps(self.spec))
            self.assertEqual(load_embodiment(root), self.spec)
            explicit = recipe / "robotwin.json"
            self.assertEqual(load_embodiment(root, explicit), json.loads(explicit.read_text()))

    def test_shared_dino_layers(self):
        from starVLA.model.modules.vision_teacher.dinov2.models import vision_transformer as rgb
        from starVLA.model.modules.vision_teacher.dinov2.models import vision_transformer_rgbd as rgbd
        from starVLA.model.modules.vision_teacher.moge.model import modules
        from starVLA.model.modules.vision_teacher.lingbot_depth.model import modules_rgbd_encoder

        self.assertIs(rgb.Block, rgbd.Block)
        self.assertIs(rgb.PatchEmbed, rgbd.PatchEmbed)
        self.assertIs(modules.DinoVisionTransformer, rgb.DinoVisionTransformer)
        self.assertIs(modules_rgbd_encoder.DinoVisionTransformer, rgbd.DinoVisionTransformer)
        self.assertIsNot(rgb.DinoVisionTransformer, rgbd.DinoVisionTransformer)

    def test_alignment_heads_and_gradients(self):
        from starVLA.model.modules.action_model.lingbot_v2.alignment import VisualAlignmentMixin

        class Policy(VisualAlignmentMixin, torch.nn.Module):
            pass

        recipe = Path(__file__).resolve().parents[1] / "examples/modelExtensions/LingBotVLA2/architecture_6b.json"
        params = json.loads(recipe.read_text())["align_params"]
        params["num_task_tokens"] = 2
        params["llm"].update(dim_out=8, image_token_size=2)
        for kind in ("depth", "video"):
            params[kind].update(num_backbone_tokens=4, dim_head=4, dim_out=8, num_heads=2)
        policy = Policy()
        policy.config = SimpleNamespace(align_params=params)
        policy.init_alignment()
        policy.float()
        self.assertIn("depth_align_embs", policy.state_dict())
        hidden = torch.randn(1, 22, 8, requires_grad=True)
        targets = [torch.randn(1, 4, 8, requires_grad=True) for _ in range(4)]
        depth, future, video, metrics, *preds = policy.alignment_losses(
            hidden, torch.ones(1, 3, dtype=torch.bool), targets[0], targets[1], targets[2], None, targets[3]
        )
        self.assertTrue(all(x.shape == targets[0].shape for x in preds))
        torch.testing.assert_close(video.detach(), metrics["align/video_loss_weighted"])
        torch.testing.assert_close(
            depth, torch.nn.functional.smooth_l1_loss(preds[0], targets[0]) * params["depth_loss_weight"]
        )
        (depth + future + video).backward()
        self.assertTrue(all(x.grad is None for x in targets))
        for grad in (hidden.grad, policy.depth_align_embs.grad, policy.future_depth_align_embs.grad):
            self.assertTrue(grad.isfinite().all() and grad.abs().sum() > 0)

    def test_adaptive_norm_replacement(self):
        from starVLA.model.modules.action_model.lingbot_v2.action_expert import (
            AdaRMSNorm,
            FixAdaRMSNorm,
            FixQwen2RMSNorm,
            Qwen2RMSNorm,
            replace_lnorm_with_adanorm,
        )

        for final in (False, True):
            module = torch.nn.Module()
            module.norm = Qwen2RMSNorm(8)
            module.q_layernorm = Qwen2RMSNorm(8)
            module.last = FixQwen2RMSNorm(8)
            replace_lnorm_with_adanorm(module, 8, 4, final)
            self.assertIsInstance(module.norm, AdaRMSNorm)
            self.assertIsInstance(module.q_layernorm, Qwen2RMSNorm)
            self.assertIsInstance(module.last, FixAdaRMSNorm if final else FixQwen2RMSNorm)
            if final:
                x = torch.randn(2, 5, 8)
                cond = torch.randn(2, 4, dtype=torch.bfloat16)
                torch.testing.assert_close(module.last(x, cond), module.norm(x, cond.float()))

    def test_map(self):
        for source, target in (("qwenvl", "vlm"), ("qwen_expert", "action_expert")):
            self.assertEqual(
                native_key(f"model.qwenvl_with_expert.{source}.layer"), f"policy.joint_model.{target}.layer"
            )
        self.assertEqual(native_key("model.depth_align_embs"), "policy.depth_align_embs")
        with self.assertRaises(ValueError):
            native_key("model.qwenvl_with_expert.unexpected.weight")

    def test_teacher_camera_order(self):
        import numpy as np
        from starVLA.model.modules.action_model.lingbot_v2.targets import primary_rgb

        rgb = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        sample = {"image": {"wrist": rgb + 1, "front": rgb}, "future_image": [rgb + 2]}
        np.testing.assert_array_equal(primary_rgb(sample, "image", "front"), rgb)
        np.testing.assert_array_equal(primary_rgb(sample, "future_image", "front"), rgb + 2)
        with self.assertRaises(KeyError):
            primary_rgb(sample, "image", "missing")

    def test_release_conversion(self):
        from tempfile import TemporaryDirectory
        from safetensors.torch import save_file, load_file
        import yaml
        from examples.modelExtensions.LingBotVLA2.convert import convert

        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            src = base / "checkpoints/global_step_50000/hf_ckpt"
            src.mkdir(parents=True)
            dest = base / "converted"
            dest.mkdir()
            for filename in (
                "config.json",
                "preprocessor_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.json",
                "vocab.json",
                "merges.txt",
                "video_preprocessor_config.json",
            ):
                (src / filename).write_text("{}")
            raw = {
                "model": {"post_training": True},
                "train": {
                    "vlm_causal": True,
                    "max_action_dim": 55,
                    "expert_hidden_size": 768,
                    "chunk_size": 50,
                    "align_params": {"depth": {"model_path": "/teacher", "num_heads": 4}},
                },
            }
            (base / "lingbotvla_cli.yaml").write_text(yaml.safe_dump(raw))
            names = ("model.qwenvl_with_expert.qwenvl.layer.weight", "model.action_in_proj.weight")
            index = {k: f"{j}.safetensors" for j, k in enumerate(names)}
            (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
            for j, (key, name) in enumerate(index.items()):
                save_file({key: torch.tensor([float(j)])}, src / name)
            convert(
                SimpleNamespace(
                    checkpoint=src,
                    release="robotwin",
                    processor=src,
                    output_dir=dest,
                    stats=Path("examples/simBenchmarks/Robotwin/train_files/lingbot_v2/robotwin_stats.json"),
                ),
                dest,
            )
            config = json.loads((dest / "architecture.json").read_text())
            self.assertIs(config["vlm_causal"], True)
            self.assertEqual(config["align_params"]["depth"], {"num_heads": 4})
            self.assertEqual(load_embodiment(dest), self.spec)
            self.assertEqual(
                json.loads((dest / "dataset_statistics.json").read_text()), {"robotwin": self.spec["statistics"]}
            )
            # 旧产物没有内置机器人描述，仍使用随权重提供的统计量。
            (dest / "embodiment.json").unlink()
            self.assertEqual(load_embodiment(dest), self.spec)
            weights = load_file(dest / "checkpoints/model.safetensors")
            for j, key in enumerate(names):
                self.assertEqual(weights[native_key(key)].item(), j)

    def test_demonstration_boundaries(self):
        from tempfile import TemporaryDirectory
        import cv2
        import h5py
        from starVLA.dataloader.robotwin_hdf5 import RoboTwinDataset

        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "bell" / "clean"
            (folder / "data").mkdir(parents=True)
            (folder / "instructions").mkdir()
            # A different solid colour per camera detects wrist swaps and channel reversal.
            for ep, count in enumerate((3, 2)):
                with h5py.File(folder / f"data/episode{ep}.hdf5", "w") as file:
                    file["joint_action/vector"] = np.repeat(np.arange(count)[:, None], 14, axis=1) + 10 * ep
                    for i, cam in enumerate(("head", "left", "right")):
                        rgb = np.zeros((8, 8, 3), dtype=np.uint8)
                        rgb[:, :, i] = 255
                        ok, jpeg = cv2.imencode(".jpg", rgb)
                        self.assertTrue(ok)
                        file[f"observation/{cam}_camera/rgb"] = np.array([jpeg.tobytes()] * count)
                (folder / f"instructions/episode{ep}.json").write_text(json.dumps({"seen": [f"task {ep}"]}))
            ds = RoboTwinDataset(tmp, ["bell"], "clean", 50, {"q01": [0] * 14, "q99": [2] * 14})
            self.assertEqual(len(ds), 3)
            self.assertEqual([x[0, 0].argmax() for x in ds[0]["image"]], [0, 1, 2])
            self.assertEqual(ds[1]["lang"], "task 0")
            self.assertEqual(ds[2]["lang"], "task 1")
            np.testing.assert_array_equal(ds[1]["state"], np.ones(14))
            np.testing.assert_array_equal(ds[2]["state"], np.full(14, 10))
            np.testing.assert_allclose(ds[0]["action"][0], 0, atol=1e-6)
            np.testing.assert_allclose(ds[1]["action"], 1, atol=2e-6)
            np.testing.assert_array_equal(ds[0]["action_is_pad"], np.arange(50) >= 2)
            np.testing.assert_array_equal(ds[1]["action_is_pad"], np.arange(50) >= 1)

    def test_lerobot_registry_and_recipe(self):
        from omegaconf import OmegaConf
        from starVLA.dataloader.lerobot_datasets import DATASET_NAMED_MIXTURES, ROBOT_TYPE_CONFIG_MAP

        recipe = OmegaConf.load("examples/simBenchmarks/Robotwin/train_files/lingbot_v2/lingbot_v2_robotwin.yaml")
        data = recipe.datasets.vla_data
        self.assertEqual(data.dataset_py, "lerobot_datasets")
        self.assertEqual(DATASET_NAMED_MIXTURES[data.data_mix], [("Clean/click_bell", 1.0, "lingbot_robotwin")])
        clean = DATASET_NAMED_MIXTURES["lingbot_robotwin_clean"]
        self.assertEqual(len({x[0] for x in clean}), 50)
        self.assertTrue(all(x[0].startswith("Clean/") for x in clean))
        self.assertEqual(len(DATASET_NAMED_MIXTURES["lingbot_robotwin_all"]), 100)
        self.assertEqual(data.action_horizon, 50)
        recipe.framework.use_alignment = False
        self.assertFalse(data.use_alignment)
        config = ROBOT_TYPE_CONFIG_MAP["lingbot_robotwin"]
        self.assertEqual(config.action_keys[1], "action.left_gripper")
        self.assertEqual(config.state_keys[1], "state.left_gripper")
        self.assertEqual(config.transform().transforms, [])

    def test_lerobot_fixed_statistics(self):
        from tempfile import TemporaryDirectory
        from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotMixtureDataset

        stats = {"robotwin": self.spec["statistics"]}
        ds = SimpleNamespace(fixed_statistics=stats)
        mixture = object.__new__(LeRobotMixtureDataset)
        mixture.datasets = [ds, ds]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset_statistics.json"
            mixture.save_dataset_statistics(path)
            self.assertEqual(json.loads(path.read_text()), stats)
            mixture.datasets.append(SimpleNamespace())
            with self.assertRaises(ValueError):
                mixture.save_dataset_statistics(path)
            mixture.datasets = [ds]
            path.write_text("{}")
            with self.assertRaises(ValueError):
                mixture.save_dataset_statistics(path)
            self.assertEqual(path.read_text(), "{}")

    def test_lerobot_alignment_and_padding(self):
        from unittest.mock import patch
        from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset
        from starVLA.dataloader.lerobot_datasets import ROBOT_TYPE_CONFIG_MAP
        from examples.simBenchmarks.Robotwin.train_files.lingbot_v2.lerobot import LingBotRoboTwinDataset

        ds = object.__new__(LingBotRoboTwinDataset)
        ds.modality_configs = ROBOT_TYPE_CONFIG_MAP["lingbot_robotwin"].modality_config()
        ds._modality_keys = ds._get_modality_keys()
        ds._trajectory_lengths = np.array([78])
        ds.horizon, ds.future = 50, True
        offsets = ds._get_delta_indices()
        np.testing.assert_array_equal(offsets["video.cam_high"], [0, 49])
        np.testing.assert_array_equal(offsets["video.cam_right_wrist"], [0])
        np.testing.assert_array_equal(offsets["action.left_joints"], np.arange(50))
        raw = {key: np.array([i, i + 9]) for i, key in enumerate(ds.modality_keys["video"])}
        raw[ds.modality_keys["language"][0]] = ["click"]
        joints = np.linspace(0.01, 0.99, 14, dtype=np.float32)
        for kind, length in (("state", 1), ("action", 50)):
            blocks = np.split(np.tile(joints, (length, 1)), (6, 7, 13), axis=1)
            raw.update(zip(ds.modality_keys[kind], blocks))
        raw["action.left_gripper"][1:] = -1
        with patch.object(LeRobotSingleDataset, "get_step_data", return_value=raw), patch.object(
            ds, "get_trajectory_index", return_value=0
        ):
            sample = ds._pack_sample(ds.get_step_data(0, 77))
        np.testing.assert_array_equal(sample["state"], joints)
        np.testing.assert_array_equal(sample["action"], np.tile(joints, (50, 1)))
        np.testing.assert_array_equal(sample["action_is_pad"], np.arange(50) >= 1)
        self.assertEqual(sample["future_image"], [9])
        self.assertEqual(sample["image"], [0, 1, 2])
        self.assertFalse(sample.get("action_is_normalized", False))
        ds.future = False
        np.testing.assert_array_equal(ds._get_delta_indices()["video.cam_high"], [0])
        self.assertNotIn("future_image", ds._pack_sample(raw))

    def test_layout_and_inverse(self):
        target = torch.linspace(-0.8, 0.9, 700).reshape(50, 14)
        padded = self.proc.pack(target, "action")
        self.assertEqual(tuple(padded.shape), (50, 55))
        self.assertTrue(torch.count_nonzero(padded[:, 12:28]) == 0)
        self.assertTrue(torch.count_nonzero(padded[:, 30:]) == 0)
        np.testing.assert_allclose(self.proc.unnormalize(self.proc.unpack(padded)), target.numpy(), atol=1e-6)
        self.assertEqual(self.proc.slots[6], 28)
        self.assertEqual(self.proc.slots[13], 29)

    def test_reject_invalid_joints(self):
        for state in (torch.zeros(7), torch.full((14,), float("nan"))):
            with self.assertRaises(ValueError):
                self.proc.pack(state, "observation.state")

    def test_other_embodiment(self):
        # Synthetic two-camera robot with unequal state and command widths.
        spec = dict(
            cameras=["top", "wrist"],
            state_slots=[14, 15, 16, 17, 18, 19, 28, 29],
            action_slots=[14, 15, 16, 17, 18, 19, 28],
        )
        bounds = {name: {"q01": [-1.0] * n, "q99": [1.0] * n} for name, n in [("state", 8), ("action", 7)]}

        def tokens(*args, **kwargs):
            return SimpleNamespace(
                input_ids=torch.zeros(1, 72, dtype=torch.long), attention_mask=torch.ones(1, 72, dtype=torch.bool)
            )

        tokens.apply_chat_template = lambda *args, **kwargs: "pick"

        def image_processor(image):
            return {"pixel_values": image[:, :1, :1], "image_grid_thw": [1, 16, 16]}

        proc = LingBotProcessor(
            SimpleNamespace(image_processor=image_processor, tokenizer=tokens),
            SimpleNamespace(max_state_dim=55, max_action_dim=55, chunk_size=50, tokenizer_max_length=72),
            spec,
            bounds,
        )
        black = np.zeros((12, 12, 3), dtype=np.uint8)
        sample = {
            "state": np.arange(8) / 8,
            "action": np.full((50, 7), 0.25),
            "lang": "pick",
            "image": {"wrist": black + 90, "top": black},
            "action_is_pad": np.arange(50) > 2,
        }
        encoded = proc.encode(sample, True)
        self.assertEqual(encoded["joint_mask"].sum().item(), 21)
        self.assertEqual(encoded["images"][0].sum().item(), 0)
        self.assertTrue(encoded["state"][29] > 0)
        self.assertEqual(encoded["actions"][:, 29].count_nonzero().item(), 0)
        np.testing.assert_allclose(proc.unnormalize(proc.unpack(encoded["actions"])), sample["action"], atol=1e-6)
        with self.assertRaises(ValueError):
            proc.encode(dict(sample, action_is_pad=np.ones(50)), True)
        with self.assertRaises(ValueError):
            LingBotProcessor(None, proc.cfg, dict(spec, action_slots=[1] * 7), bounds)

    def test_muon(self):
        from starVLA.training.trainer_utils.muon import muon_groups, MuonAdamW, orthogonalize

        m = torch.nn.Sequential(torch.nn.Embedding(10, 4), torch.nn.Linear(4, 3))
        groups = muon_groups(m, [dict(params=list(m.parameters()), lr=0.01, name="all")], False)
        selected = [p for g in groups if g["muon"] for p in g["params"]]
        self.assertEqual(len(selected), 1)
        self.assertIs(selected[0], m[1].weight)
        opt = MuonAdamW(groups)
        m(torch.arange(3)).sum().backward()
        opt.step()
        self.assertIn("exp_avg", opt.state[m[0].weight])
        self.assertIn("momentum_buffer", opt.state[m[1].weight])
        stacked = torch.randn(3, 4, 8)
        torch.testing.assert_close(
            orthogonalize(stacked), torch.stack([orthogonalize(x) for x in stacked]), atol=0.02, rtol=0.03
        )

    def test_packed_expert_gradients(self):
        from starVLA.model.modules.action_model.lingbot_v2.action_expert import Qwen2FusedExperts

        block = Qwen2FusedExperts(3, 4, 8)
        inputs = torch.randn(5, 4, requires_grad=True)
        indices = torch.tensor([[0, 1], [1, 0], [0, 1], [0, 1], [1, 0]])
        scores = torch.full((5, 2), 0.5, requires_grad=True)
        actual = block(None, 3, scores, indices, inputs)
        outputs = []
        for i in range(2):
            gate = torch.nn.functional.silu(inputs @ block.gate_proj[i].T)
            outputs.append((gate * (inputs @ block.up_proj[i].T)) @ block.down_proj[i].T)
        torch.testing.assert_close(actual, 0.5 * (outputs[0] + outputs[1]))
        actual.sum().backward()
        self.assertTrue(torch.count_nonzero(block.gate_proj.grad[:2]) > 0)
        self.assertTrue(torch.count_nonzero(block.gate_proj.grad[2]) == 0)
        self.assertTrue(torch.isfinite(scores.grad).all())


if __name__ == "__main__":
    unittest.main()
