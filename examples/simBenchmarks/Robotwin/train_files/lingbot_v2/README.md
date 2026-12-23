# LingBot-VLA v2 6B 在 RoboTwin 2.0 上的训练与评测

[权重转换与架构](../../../../modelExtensions/LingBotVLA2/README.md) · [训练配方](lingbot_v2_robotwin.yaml) · [评测入口](../../eval_files/lingbot_v2/run_eval.sh)

从 StarVLA 仓库根目录运行命令。训练与模型服务使用 StarVLA 环境，仿真使用独立的 RoboTwin 2.0 环境。下文的 GPU 编号是物理卡号，启动前请确认分配和显存。

## 从通用 Base 微调

[训练脚本](run_train.sh) 调用 StarVLA 的 [train_starvla.py](../../../../../starVLA/training/train_starvla.py)。单卡直接运行，多卡使用 `torch.distributed.run` 启动多个进程。两种模式都使用 `VLATrainer`。默认从通用 6B Base 初始化，在 `click_bell` 上微调全部策略参数，使用 BF16、激活重算、AdamW 和视觉对齐，共 1,000 步。官方 50 任务训练的优化器、批大小、数据组合和调度不同。

[官方示范](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) 放在 `playground/Datasets/RoboTwin/<任务名>/aloha-agilex_clean_50/`，其中 `data/episodeN.hdf5` 对应 `instructions/episodeN.json` 的 seen 指令。输入为 t 时刻的三路 RGB 和 14 维关节状态，目标为 t+1 至 t+50 的绝对关节位置，忽略结尾填充。未来主视角取同一回合的 t+49 帧，越界时取最后一帧。每臂有六个关节和一个连续夹爪，夹爪槽位为 28 和 29。槽位和分位数边界见 [robotwin.json](robotwin.json)。

```bash
script=examples/simBenchmarks/Robotwin/train_files/lingbot_v2/run_train.sh

# 按需选择其中一种。单卡需要足够显存容纳完整模型、梯度和优化器状态。
GPU=2 bash "$script"

# 两张卡各保留一份模型，使用 Muon 和 AdamW 混合更新
GPU=0,2 bash "$script" --trainer.strategy ddp --trainer.optimizer.name muon

# 通过 Accelerate 的 FSDP 插件进行分片，参数卸载至 CPU，教师也在 CPU 运行
GPU=0,2 bash "$script" --trainer.strategy fsdp_cpu --framework.teacher_cpu true
```

- `--framework.train_expert_only true` 冻结 VLM。只冻结视觉编码器用 `--framework.freeze_vision_encoder true`。关闭教师与辅助头用 `--framework.use_alignment false`。
- 多任务可传 `--datasets.vla_data.data_mix click_bell,another_task`，任务数据须提前准备。每个进程累积的微批次数由 `--trainer.gradient_accumulation_steps N` 决定。
- `ddp` 支持单卡与多卡。Muon 对矩阵和打包专家执行 Newton–Schulz 更新，嵌入层、偏置等使用 AdamW。路由专家的 Muon 学习率按 √(32/4) 缩放。`fsdp_cpu` 需要至少两张 CUDA 卡且使用 AdamW。梯度累积期间可能保留未分片的梯度，需预留显存。多卡 GPU 更新和恢复仍待实测。
- 完整监督需要原始 Base 目录下的 `depth/model.pt`、`dino_video/teacher_step_10000.pth`、`dino_video/config.yaml` 和 `playground/Pretrained_models/moge-2-vitb-normal/model.pt`。教师被冻结，按需加载，策略权重中不含教师参数。

## 训练日志与续训

`metrics.jsonl` 记录优化器更新步数、每个进程已消费的批次数、梯度范数和本步实际学习率。总损失是 `flow_loss`、`depth_loss`、`future_depth_loss`、`video_loss`、`balance_loss`、`router_z_loss` 之和。视频损失已包含当前和未来两部分，`align/*` 用于诊断。训练时的动作 MSE 复用最近一个批次并掩掉填充，任务成功率由仿真评测给出。

默认 `trainer.stateful: true`。新运行会自动生成唯一的 `RUN_ID`。下例演示固定两步调度，在第 1 步保存退出，再恢复到第 2 步。单卡示例可根据显存情况改成相同数量的多卡，恢复时保持卡数、训练配置和数据顺序一致。

```bash
export RUN_ID=lingbot_v2_restart_$(date +%Y%m%d_%H%M%S)
script=examples/simBenchmarks/Robotwin/train_files/lingbot_v2/run_train.sh
args=(--run_root_dir playground/Checkpoints/debug/lingbot_v2 --trainer.strategy ddp --framework.teacher_cpu true --trainer.max_train_steps 2 --trainer.num_warmup_steps 0)
GPU=2 bash "$script" "${args[@]}" --trainer.stop_after_steps 1 &&
GPU=2 bash "$script" "${args[@]}" --trainer.is_resume true
```

新终端需设置原来的 `RUN_ID`，不要重复执行生成名称的那一行。不能同时向同一运行目录写入。此例输出在 `playground/Checkpoints/debug/lingbot_v2/<run_id>/`。正式训练省略 `--run_root_dir` 时，输出在 `playground/Checkpoints/<run_id>/`。

| 文件 | 用途 |
| --- | --- |
| `checkpoints/steps_N_pytorch_model.pt` | 可单独加载的 StarVLA 模型权重 |
| `checkpoints/steps_N_state/` | 配套的 Accelerate 状态、各进程随机状态和带采样进度的 `complete.json`。续训时保留完整目录和配套权重 |
| `final_model/pytorch_model.pt` | 达到总步数后导出的策略。评测时保留运行配置、机器人描述和转换目录下的处理器等资源 |

从同一运行目录最近一次带完整标记的断点恢复。此前 LingBot 的 `optimizer_*.pt`、`rank_*.pt` 格式仍有读取路径。只有权重的旧实验无法还原未保存的优化器和随机状态。

## 仿真评测

启动脚本管理本地服务、端口和客户端。可通过 `MODEL_PYTHON`、`SIM_PYTHON` 和 `ROBOTWIN_PATH` 覆盖环境路径。默认读取官方 **RoboTwin 50K** 转换权重。测新模型时设置 `CHECKPOINT=playground/Checkpoints/<run_id>/final_model/pytorch_model.pt`。

```bash
GPU=2 PORT=18352 bash examples/simBenchmarks/Robotwin/eval_files/lingbot_v2/run_eval.sh \
  --task click_bell --config demo_clean --episodes 1
```

`--task all` 覆盖 50 个任务，`--episodes` 是每个任务的有效回合数。随机场景用 `--config demo_randomized`。默认保存视频，可用 `--no-video` 关闭。结果保存在 `playground/Checkpoints/lingbot_v2_robotwin_starvla/eval_*/`，含服务日志、仿真日志、每任务的 JSON 和视频。通过结果中的 `server.checkpoint` 核对实际权重。
