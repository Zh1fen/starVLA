# 当前进展

2026-12-22 核对 · [研究导航](README.md)

**目标**是建立可复现的 QwenGR00T + Qwen3-VL-2B 在 LIBERO 上的对照基线。已有可加载的 30K 权重，四套仿真成绩尚未齐全。

## 下一步

1. 在 SYSU 选择可用 GPU，按[仿真流程](workflows/evaluation.md)核对 30K 的配置、统计文件和服务端口。保留已有的未完成日志。
2. 使用相同权重、种子和每任务次数完成四套评测。检查每套的最终计数，再把分套成绩和平均值写入[实验页](experiments/libero-2b.md)。
3. 有基线后再选择对照变量。例如比较冻结与全量微调，或单独验证 COCO 混合训练的影响。

## 已验证的范围

- [LingBot-VLA v2 6B / RoboTwin](experiments/lingbot-v2-robotwin.md) 已完成模块重构。CPU 对照确认转换权重、单样本训练损失、教师特征和 50K 推理动作与重构前相同。此前已在 CPU 验证全参数更新和中断恢复，在 A100 单卡验证前向与反向。重构后尚未做 GPU 训练，双卡更新与恢复待验证。50K 的 A100 评测沿用重构前启动的模型服务。
- [OpenPI π₀.₅ 快测](experiments/pi05-libero.md)已完成，四套等权平均 97.0%。该实验独立于 QwenGR00T 2B 基线，每任务次数也不同。
- A100 有训练与续训记录。H200 和 A100 各有独立的训练、仿真环境，共享实验文件。5880 的代码和资源独立，见[机器与资源](infrastructure.md)。
- H200 的验证版本为 StarVLA `9a976af`、LIBERO `8f1084e`、Python 3.10.22、训练 PyTorch 2.6.0+cu124、仿真 PyTorch 2.5.1+cpu。CPU 已验证四套数据读取、单样本前后向、双相机渲染与 MP4、30K WebSocket 推理和仿真动作执行。
- H200 验证日志位于 `$STARVLA_WORK/cache/h200/` 下的 `train-pass.log`、`eval-local.log`、`pair-30k.log`。GPU 仅确认设备识别，整轮训练和仿真成功率仍待实测。

阶段变化时更新本页。旧实验的过程和数字保留在对应实验页。
