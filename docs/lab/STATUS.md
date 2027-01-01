# 当前进展

2027-01-01 更新 · [研究导航](README.md)

**目标**是建立可复现的 QwenGR00T + Qwen3-VL-2B 在 LIBERO 上的对照基线。已有可加载的 30K 权重，四套仿真成绩尚未齐全。

## 下一步

1. [ManiSkill D08.2](maniskill-design.md#d08) 留待真人遥操作时记录完成率与用时，原生桌面 Viewer 也待实测。
2. [ManiSkill 5.3](maniskill-design.md#phase-5-的推进顺序) 下一步先做 Franka 动态目标与专家、零速度对照和同刻渲染校验。D07.4 的示范质量、动态训练与 RTC 留待后续。
3. LIBERO 2B 评测仍按[仿真流程](workflows/evaluation.md)单独推进。

## 已验证的范围

- [ManiSkill 5.1 与 5.2](experiments/maniskill-execution.md) 2027-01-01，标签 `maniskill-phase5.2-static`。统一评测、离线复算、可控延迟、整块执行、自适应请求和轨迹融合已在 A100 卡 0 验证。PiPER X 静态放置 ACT 与 DiffusionPolicy 完成 420 回合主对照及 100 回合补验。100 ms 下 4 步渐进融合降低了切换跳变，240 ms 下自适应消除了中段空档。真实墙钟仍有局部超时。清单 36/42，D03.6 的 RTC 和动态验证待做。
- [ManiSkill Phase 4.1 复核](experiments/maniskill-data.md#phase-41-复核) 2027-01-01。标签 `maniskill-phase4.1-auto`。已修复 NPZ 回放、并行空分区、观测对齐、权重筛选和扩散策略 GPU 续训。A100 卡 2 全量回归 355 项通过、0 跳过。新示范 48/48，PiPER X 静态抓放 ACT 2,000 步与 DiffusionPolicy 8,000 步各 10/10。默认初态距最近示范不足 5 mm，右移后两模型均 6/10，专家 10/10。真人效率仍待测，[验收清单](maniskill-design.md#六阶段整改路线) 33/42，Phase 4 内 11/12。
- [ManiSkill 单步与 ACT 切换复核](experiments/maniskill-simulation.md#phase-31-单步策略执行窗口) 2026-12-30，标签 `maniskill-phase3.1`。默认异步拦截同频单步，支持低频绝对目标。修复同进程重复建场后首次加载 ACT 触发的 PyArrow 崩溃，原失败脚本已跑通，A100 卡 2 最终回归 276 项全部通过。属于 D03.1、D03.4 的补验，验收总数不变。
- [ManiSkill Phase 4 原始实验](maniskill-design.md#六阶段整改路线) 2026-12-31 已完成数据切分、按需视频读取、模型契约、训练与恢复、原生来源、配置分区、依赖隔离、技能复用和并行采集。PiPER X ACT 训练 2,000 步，默认静态抓放 10/10，右移分布外初态 6/10。DiffusionPolicy 2,000 步模型筛选为 0/4。独立 8,000 步长训的留出误差为 0.0229，10 个未见种子静态闭环 10/10，5 Hz、60 ms 延迟异步对照为 1/3，异步结果单独记录。自动验证 33/42，A100 卡 2 GPU 回归 330 passed、0 skipped，D08.2 真人遥操作留待后测，7 个 Phase 5 子项未开始。详见[Phase 4 数据页](experiments/maniskill-data.md)。
- [ManiSkill 示范与回放](experiments/maniskill-simulation.md#原生示范整理与回放) 2026-12-27 核对。统一入口已支持官方运动规划、网页与设备遥操作、脚本和 ACT 采集、原生轨迹合并与回放、控制器转换、两种 LeRobot v3 配方。共核对 15 份数据集，桌面 Viewer 的真实拖拽尚未验证。见[使用说明](../../examples/simBenchmarks/ManiSkill/README.md#示范采集与回放)。
- [ManiSkill Panda 与 ACT](experiments/maniskill-panda-act.md#maniskill-原生录制与无时间编码-act) 使用原生录制器取得 64 条反馈示范并验证回放。只用双 RGB 与 16 维本体状态，按动作块起点预测相对平移。20 个独立场景步进从 0/20 提高到 20/20，同一权重实时异步 20/20。这批 20 个种子没有额外延迟，尚未测试动态目标。另见[时间编码对照](experiments/maniskill-panda-act.md#相对动作的闭环纠偏)和[官方 PickCube 对照](experiments/maniskill-panda-act.md#官方-pickcube-对照)。

- [LingBot-VLA v2 6B / RoboTwin](experiments/lingbot-v2-robotwin.md) 已完成模块重构。CPU 对照确认转换权重、单样本训练损失、教师特征和 50K 推理动作与重构前相同。此前已在 CPU 验证全参数更新和中断恢复，在 A100 单卡验证前向与反向。重构后尚未做 GPU 训练，双卡更新与恢复待验证。50K 的 A100 评测沿用重构前启动的模型服务。
- [OpenPI π₀.₅ 快测](experiments/pi05-libero.md)已完成，四套等权平均 97.0%。该实验独立于 QwenGR00T 2B 基线，每任务次数也不同。
- A100 有训练与续训记录。H200 和 A100 各有独立的训练、仿真环境，共享实验文件。5880 的代码和资源独立，见[机器与资源](infrastructure.md)。
- H200 的验证版本为 StarVLA `9a976af`、LIBERO `8f1084e`、Python 3.10.22、训练 PyTorch 2.6.0+cu124、仿真 PyTorch 2.5.1+cpu。CPU 已验证四套数据读取、单样本前后向、双相机渲染与 MP4、30K WebSocket 推理和仿真动作执行。
- H200 验证日志位于 `$STARVLA_WORK/cache/h200/` 下的 `train-pass.log`、`eval-local.log`、`pair-30k.log`。GPU 仅确认设备识别，整轮训练和仿真成功率仍待实测。

阶段变化时更新本页。旧实验的过程和数字保留在对应实验页。
