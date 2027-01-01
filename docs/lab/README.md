# StarVLA 研究导航

[当前进展](STATUS.md) · [工作约定](../../AGENTS.md) · [官方快速上手](../starVLA_guideline.md)

首次接手先确认在哪台机器上运行，再选任务。复现实验时，从实验页找到 run_id 和实际参数，按对应流程启动。

| 现在要做什么 | 从哪里开始 |
| --- | --- |
| 选机器、挂载、激活环境、找模型和数据、同步 Git | [运行环境与协作](infrastructure.md) |
| 用 2B 训练 LIBERO、从已有权重继续训练 | [训练与续训](workflows/training.md) |
| 快速联调、评测四套任务、排查端口与输出 | [LIBERO 仿真](workflows/evaluation.md) |
| 核对已有权重和评测证据 | [2B 全量微调实验](experiments/libero-2b.md) |
| 查看转换版 π₀.₅ 的 LIBERO 结果和录像 | [π₀.₅ 快测](experiments/pi05-libero.md) |
| 从 Base 全参数微调、断点续训与双臂仿真评测 | [LingBot-VLA v2 · RoboTwin 2.0](experiments/lingbot-v2-robotwin.md) |
| 用 LingBot-VLA v2 评测 RMBench 记忆任务 | [环境、协议与运行入口](../../examples/simBenchmarks/RMBench/README.md) |
| 配置 ManiSkill、扩展本体、采集示范、检查实时调度 | [运行与扩展](../../examples/simBenchmarks/ManiSkill/README.md) · [仿真回归](experiments/maniskill-simulation.md) · [Panda ACT](experiments/maniskill-panda-act.md) · [Phase 4 数据页](experiments/maniskill-data.md) · [异步执行对照](experiments/maniskill-execution.md) |
| 规划两种机械臂的动作表示、实时调度和后续整改 | [ManiSkill 技术债与验收清单](maniskill-design.md) |
| 替换视觉语言模型、接入完整策略 | [MiniCPM](../../examples/modelExtensions/MiniCPM/README.md) · [MiniCPM-RobotManip](../../examples/modelExtensions/MiniCPM-RobotManip/README.md) |

## 研究思路

选用 StarVLA 的原因是它支持独立替换视觉语言模型或动作模块，也能接入完整策略。LeRobot 用作策略接口参考和已有实现来源。复现已有方法时，先保留其关键实现建立基线。验证新方法时，尽量固定数据、训练条件和评测协议，并明确记录改变的变量。

## 怎么维护

**按内容决定结构。** 例如，当前只有一个 2B 实验，直接从这里链接。以后有多组可比较的实验，再建立汇总表。排障经验先放在相关操作旁，多个流程都遇到同一问题时再提取成独立页面。任何子目录都可以照此增删、改名、拆分或合并。

- 进展页回答下一步做什么，操作页保留可复用的命令，实验页记录某次运行实际做了什么。相同的说明维护一份，其他页面链接过去。
- 合并或移动内容时，检查导航、相对链接和旧入口。修改命令时，注明对应代码版本和实际测试范围。
- 新实验按需记录研究问题、对照组、代码版本、参数差异、run_id、产物位置、评测条件和结论。原始日志与模型保留在 `playground/`，只将可分享的摘要写入 Git。
