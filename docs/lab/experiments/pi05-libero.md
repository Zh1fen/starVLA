# π₀.₅ · OpenPI 转换权重的 LIBERO 快测

2026-12-21 · [导航](../README.md) · [评测与录像](../workflows/evaluation.md)

## 结果

| 套件 | 每任务次数 | 成功 / 完成 | 成功率 | 视频 |
| --- | ---: | ---: | ---: | ---: |
| Spatial | 10 | 98 / 100 | 98% | 0 |
| Object | 2 | 20 / 20 | 100% | 20 |
| Goal | 2 | 18 / 20 | 90% | 20 |
| LIBERO-10 | 2 | 20 / 20 | 100% | 20 |

四套等权平均为 **97.0%**。逐回合合计 **156/160（97.5%）**，其中 Spatial 占 100 次。后三套每个任务只用了两个初始状态，适合检查链路。和其他方法比较前需要统一每任务次数及初始状态。

## 复核依据

- SYSU A100 物理卡 2，StarVLA `1b4739f`，使用转换版 `pi05_libero_starvla/fp32/model.safetensors`，SHA-256 为 `3602da18207c1b22aad139aa08460f9d808dce9eb7e9aee3342c754825d2a25e`。使用 PI05、openpi、FP32、分位数归一化，仿真 seed 7，动作重规划间隔 5，未固定推理噪声。
- 产物在 `playground/Checkpoints/pi05_libero_starvla/eval_a100_gpu2_10x_20261221/`。目录名保留启动时的计划，实际次数以 `summary.json` 和分套 JSON 为准。Spatial 已启动后，后三套按新要求减少为每任务两次并开启录像。
- 录像改动见运行目录里的 `video-client.patch`。60 段 MP4 已解码，并与日志逐回合核对。Spatial 的失败发生在第 4、6 项，均无录像。Goal 失败录像位于 `videos/libero_goal/`，分别是 `task_01_episode_02_failure.mp4` 和 `task_10_episode_02_failure.mp4`。
- 复测使用新的输出目录，区分同名模型和多个试验。请勿在原目录重跑覆盖已有记录。
