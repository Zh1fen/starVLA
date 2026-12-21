# LIBERO · QwenGR00T 2B 全量微调

[研究导航](../README.md) · [训练与续训](../workflows/training.md) · [评测流程](../workflows/evaluation.md)

目标是建立只用 LIBERO 轨迹的对照基线，用于后续冻结策略或混合训练实验。2026-12-21 核对 SYSU 共享目录时，最新完整保存的 checkpoint 为 **30,000 步**。完整四套成功率待测。

## 如何定位

- A100 历史训练目录为 `playground/Checkpoints/qwen3vl_2b_libero_full_20261215_142900/`。下文路径相对该目录。
- `config.before-resume.yaml` 和 `config.full.yaml` 记录续训前后配置。加载 `checkpoints/steps_30000_pytorch_model.pt` 时保留同一 run 的 `config.yaml` 和 `dataset_statistics.json`。
- `train.log` 显示从 20,000 步续训，末尾进度为 30,824 / 100,000。以实际保存文件作为恢复点。`checkpoints/` 中每 5,000 步一份，共六份。未找到该 run 的独立 commit 记录，当前复核版本 `9a976af` 不代表全部历史训练版本。

## 实际训练条件

| 项目 | 记录 |
| --- | --- |
| 模型 | QwenGR00T，Qwen3-VL-2B-Instruct，SDPA，`freeze_modules` 为空 |
| 数据 | `libero_all`，`delta_qpos`，VLA 训练入口，无 COCO 混训 |
| 批量 | 单卡 4，累积 4，有效 batch 16 |
| 优化 | AdamW，VLM 学习率 1e-5，动作头 1e-4，预热 5,000 步，训练 seed 42 |
| 续训 | 恢复权重和步数，按步数调整学习率，优化器状态及数据位置重新初始化 |

## 评测证据

`logs/libero_10/` 下的 30K 日志截至最后一条完整计数为 **23 次成功 / 329 次完成**，计划 500 次。日志没有最终 `Total success rate`。任务按顺序执行，部分记录无法代表整套表现。其余三套未见该次完整日志。

重测时保留原日志。按相同协议分别记录每套的成功数、完成数、评测 seed 和日志位置。四套均达到 500 次后再报告平均值。单步 WebSocket 联调只验证了推理和仿真链路。
