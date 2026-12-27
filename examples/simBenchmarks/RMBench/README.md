# RMBench 仿真评测

运行入口沿用 [StarVLA 评测流程](../../../docs/starVLA_guideline.md) 的模型服务与仿真客户端分离方式，复用 [LingBot-VLA v2 服务](../Robotwin/eval_files/lingbot_v2/server.py) 和转换后的 RoboTwin 权重。这里测的是该策略在 RMBench 上的迁移表现。未加入记忆模块，也没有使用 RMBench 示范微调模型。

## 在 SYSU 启动

在新终端按所在机器选择一组命令。模型服务和仿真由同一个脚本启动，端口默认 18362。选择 GPU 前先检查可用显存。

A100 上每次登录先执行 `~/.local/bin/h200-shell`，进入挂载会话后执行

```bash
source "$H200_ROOT/zhanyifeng/.venvs/activate-rmbench.sh"
nvidia-smi
GPU=2 bash examples/simBenchmarks/RMBench/eval_files/run_eval.sh --task put_back_block --episodes 1
```

H200 本机执行

```bash
source /opt/data/caoguangzhi/zhanyifeng/a100/training/zhanyifeng/.venvs/h200/activate-rmbench.sh
nvidia-smi
GPU=0 bash examples/simBenchmarks/RMBench/eval_files/run_eval.sh --task observe_and_pickup --episodes 1
```

- `--task all` 按官方 [all_tasks.yml](https://github.com/RoboTwin-Platform/RMBench/blob/25b56cfeddc1880ed1b69448afef62a34a78d083/env_cfg/eval/all_tasks.yml) 运行 10 项任务。`--episodes` 是每项的有效回合数，默认 1。正式对照需显式指定样本数。
- `--seed 0` 从候选种子 100000 开始。默认使用 `demo_clean.yml` 中的 `seen` 指令，可通过 `--instruction-type unseen` 改变。默认保存视频，`--no-video` 关闭。
- `GPU` 指定单张物理卡，`PORT` 修改端口。默认模型也使用该卡。显存仅够仿真时，可在命令前加 `MODEL_DEVICE=cpu`，此时仍需 NVIDIA GPU 运行 SAPIEN 与 cuRobo。
- 默认读取 `playground/Checkpoints/lingbot_v2_robotwin_starvla/checkpoints/model.safetensors`。可用 `CHECKPOINT` 指定兼容的 StarVLA LingBot 权重。
- 输出在 `playground/Checkpoints/lingbot_v2_robotwin_starvla/eval_rmbench_<时间>_<PID>/`。根目录有 `server.log` 和 `eval.log`，每个任务下有 `result.json` 及 `episode0.mp4` 等。也可指定一个尚不存在的 `OUTPUT_DIR`。核对结果时检查实际种子、指令、模型元数据和评测日志。

## 协议和接口

[官方串行评测器](https://github.com/RoboTwin-Platform/RMBench/blob/25b56cfeddc1880ed1b69448afef62a34a78d083/scripts/eval_policy_xpolicylab.py) 负责加载任务、专家筛选、生成指令、终止判定与录像。启用专家筛选，执行策略前用同一种子重置环境。每轮只把评测时可见的 RGB、关节状态与任务指令传给模型。专家轨迹、任务种子和成功标志不作为模型输入。保留 RMBench 原生物理设置。

[策略适配器](eval_files/model2rmbench_interface.py) 读取 XPolicyLab 格式观测，将头部、左腕、右腕 RGB 依次传入 StarVLA。状态与动作均按左臂 6 维、左夹爪 1 维、右臂 6 维、右夹爪 1 维排列。服务端负责归一化与动作还原，客户端检查动作块的形状及有限性，按官方 joint 接口执行。第三视角用于录像。

## 环境与复查

- 共享目录为 `$STARVLA_WORK/projects/RMBench`，使用[上游源码及安装说明](https://github.com/RoboTwin-Platform/RMBench/tree/25b56cfeddc1880ed1b69448afef62a34a78d083)，XPolicyLab 固定在子模块版本 `e17e8b0`。客户端必须从 RMBench 根目录运行，启动器自动切换。
- [官方数据仓库](https://huggingface.co/datasets/TianxingChen/RMBench) 的 `embodiments/` 与 `objects/` 保存在 `$STARVLA_WORK/datasets/RMBench`。仅下载仿真所需资产。机器人配置从上游模板生成，路径前缀使用 Linux 的 `/proc/self/cwd`，两台机器共享同一套配置。直接执行上游路径更新脚本会将配置改成当前机器的绝对路径。
- 两套 uv 环境分别为 `.venvs/rmbench` 和 `.venvs/h200/rmbench`。沿用已验证的 RoboTwin Python 3.10、PyTorch 2.6.0+cu124、NumPy 1.26.4、SAPIEN 3.0.0b1、mplib 0.2.1，保留上游安装脚本的 UTF-8 和规划器调整。PyTorch 版本与上游 requirements 中的 2.4.1 有差异。cuRobo 0.7.8 和 PyTorch3D 0.7.9 分别使用 SM80 和 SM90 构建。H200 的 Vulkan ICD 文件仅在该激活脚本中指定。
- 激活后从 StarVLA 根目录运行 `uv pip check --python "$SIM_PYTHON"` 和 `python tests/test_rmbench_policy.py` 可检查依赖、相机及关节顺序、回合重置和异常输入。真实任务还需要检查日志、视频及结果文件。
