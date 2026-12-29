# 当前进展

2026-12-22 核对 · [研究导航](README.md)

**目标**是建立可复现的 QwenGR00T + Qwen3-VL-2B 在 LIBERO 上的对照基线。已有可加载的 30K 权重，四套仿真成绩尚未齐全。

## 下一步

1. 在 SYSU 选择可用 GPU，按[仿真流程](workflows/evaluation.md)核对 30K 的配置、统计文件和服务端口。保留已有的未完成日志。
2. 使用相同权重、种子和每任务次数完成四套评测。检查每套的最终计数，再把分套成绩和平均值写入[实验页](experiments/libero-2b.md)。
3. 有基线后再选择对照变量。例如比较冻结与全量微调，或单独验证 COCO 混合训练的影响。

## 已验证的范围

- [ManiSkill 单步与 ACT 切换复核](experiments/maniskill-simulation.md#phase-31-单步策略执行窗口) 2026-12-30，标签 `maniskill-phase3.1`。默认异步拦截同频单步，支持低频绝对目标。修复同进程重复建场后首次加载 ACT 触发的 PyArrow 崩溃，原失败脚本已跑通，A100 卡 2 最终回归 276 项全部通过。属于 D03.1、D03.4 的补验，验收总数不变。
- [ManiSkill 整改路线](maniskill-design.md#六阶段整改路线) 2026-12-29 [Phase 3 实时时钟与异步执行](experiments/maniskill-simulation.md#phase-3-实时时钟与异步执行)已验收，标签 `maniskill-phase3`。42 个子项中 22 个通过、19 个待验收、1 个持续执行。A100 卡 2 通过 260 项，双本体跨频率物理对照 4/4、固定预算回放 4/4。Panda ACT 交替对照使用 5 Hz 请求、额外 60 ms 延迟，两个种子各重复两次。同步和异步都成功 4/4，保持步数为 609/1,200 和 20/1,200。异步所用图像更旧，来源图像年龄 p95 从 235 ms 增至 339 ms。另一次分进程测试出现接近 1 秒的渲染停顿。下一步按 Phase 4 核对数据、专家、配置和训练，PiPER X 的学习策略仍需训练后验收。
- [ManiSkill 示范与回放](experiments/maniskill-simulation.md#原生示范整理与回放) 2026-12-27 核对。统一入口已支持官方运动规划、网页与设备遥操作、脚本和 ACT 采集、原生轨迹合并与回放、控制器转换、两种 LeRobot v3 配方。共核对 15 份数据集，桌面 Viewer 的真实拖拽尚未验证。见[使用说明](../../examples/simBenchmarks/ManiSkill/README.md#示范采集与回放)。
- [ManiSkill Panda 与 ACT](experiments/maniskill-panda-act.md#maniskill-原生录制与无时间编码-act) 使用原生录制器取得 64 条反馈示范并验证回放。只用双 RGB 与 16 维本体状态，按动作块起点预测相对平移。20 个独立场景步进从 0/20 提高到 20/20，同一权重实时异步 20/20。这批 20 个种子没有额外延迟，尚未测试动态目标。另见[时间编码对照](experiments/maniskill-panda-act.md#相对动作的闭环纠偏)和[官方 PickCube 对照](experiments/maniskill-panda-act.md#官方-pickcube-对照)。

- [LingBot-VLA v2 6B / RoboTwin](experiments/lingbot-v2-robotwin.md) 已完成模块重构。CPU 对照确认转换权重、单样本训练损失、教师特征和 50K 推理动作与重构前相同。此前已在 CPU 验证全参数更新和中断恢复，在 A100 单卡验证前向与反向。重构后尚未做 GPU 训练，双卡更新与恢复待验证。50K 的 A100 评测沿用重构前启动的模型服务。
- [OpenPI π₀.₅ 快测](experiments/pi05-libero.md)已完成，四套等权平均 97.0%。该实验独立于 QwenGR00T 2B 基线，每任务次数也不同。
- A100 有训练与续训记录。H200 和 A100 各有独立的训练、仿真环境，共享实验文件。5880 的代码和资源独立，见[机器与资源](infrastructure.md)。
- H200 的验证版本为 StarVLA `9a976af`、LIBERO `8f1084e`、Python 3.10.22、训练 PyTorch 2.6.0+cu124、仿真 PyTorch 2.5.1+cpu。CPU 已验证四套数据读取、单样本前后向、双相机渲染与 MP4、30K WebSocket 推理和仿真动作执行。
- H200 验证日志位于 `$STARVLA_WORK/cache/h200/` 下的 `train-pass.log`、`eval-local.log`、`pair-30k.log`。GPU 仅确认设备识别，整轮训练和仿真成功率仍待实测。

阶段变化时更新本页。旧实验的过程和数字保留在对应实验页。
