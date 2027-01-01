# 训练与续训

## 训练入口和断点类型

[官方 VLA 入口](../../../starVLA/training/train_starvla.py) 统一使用 `VLATrainer` 和 Accelerate。启动方式决定进程数，训练配方决定是否保存完整状态。已有 LIBERO 脚本和默认 DeepSpeed 配置可以继续使用。

| 场景 | 保存和恢复方式 |
| --- | --- |
| 未设置 `trainer.stateful` 或设为 `false` | 保持原有模型导出和按步数恢复学习率的流程。只有模型权重时无法还原优化器和数据位置 |
| [LingBot 训练配方](../../../examples/simBenchmarks/Robotwin/train_files/lingbot_v2/README.md) 开启 `trainer.stateful` | 在更新边界调用 Accelerate 的 `save_state` 和 `load_state`，配套保存模型、优化器、调度器、随机状态和每个进程的数据进度。保留同一步的独立权重和整个状态目录 |

完整续训使用相同的 `run_id`、进程数、配方和数据集，设置 `--trainer.is_resume true`。临时停训用 `--trainer.stop_after_steps N` 指定绝对步数，恢复时去掉该选项。不要为短测修改计划中的总步数。完整续训目前用于支持索引读取的 RoboTwin 数据和 PT 权重。其他数据集需先核实采样方式与评估接口。

在 StarVLA 环境中可运行以下小模型检查。它使用临时目录和两个 CPU 进程，对比连续运行与中断恢复的结果，并验证普通模式的模型导出。

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python -m torch.distributed.run --standalone \
  --nproc_per_node=2 tests/check_training_restart.py
```

## 按空闲显存自动启动单卡任务

[wait_for_gpu.py](../../../tools/wait_for_gpu.py) 适用于 Linux，使用 Python 标准库和 `nvidia-smi`。每次提交一条命令。工具只在显存达标后启动一次，训练或评测参数由后面的原始命令决定。多份提交共用一张卡时，同一网络命名空间内通过本工具启动的任务互斥，不保证先来先运行。其他进程仍可能抢占显存。

在计算节点先开独立的 `tmux new -s starvla_wait`。按[环境页](../infrastructure.md)在该窗格挂载、核对并激活环境。下面的例子仅打印卡号，验证后把 `--` 后的命令换成训练或评测命令。这里假设已经进入仓库根目录。

```bash
python tools/wait_for_gpu.py --gpu 0 --min-free-gib 60 --interval 30 --checks 3 \
  --require starVLA/training/train_starvla.py -- \
  python -c 'import os; print(os.environ["CUDA_VISIBLE_DEVICES"])'
```

- `--gpu` 使用 `nvidia-smi` 的物理卡号。工具按 UUID 设置子进程的 `CUDA_VISIBLE_DEVICES`，单卡任务内部使用 `cuda:0`。子命令不要重新指定可见卡，也不要放到后台。
- 每 30 秒查询一次，连续 3 次空闲显存至少 60 GiB 后加锁并立即复查。显存回落则重新计数。阈值要根据具体任务的峰值显存和余量设置。
- 可以重复传入 `--require 路径`。A100 还应在 `--` 前加 `--mount "$H200_ROOT" h200-storage:/data`。开始等待和即将执行时都会检查。路径、挂载或查询异常时退出。子命令失败或被杀后不会自动重试。
- 正式训练先按下节创建唯一的 `$run`。排队参数加 `--cancel-file "$run/CANCEL"`，在整个命令末尾加 `2>&1 | tee "$run/train.log"`，并打开 `set -o pipefail`。用 `Ctrl+B` 后按 `D` 离开，重新连接用 `tmux attach -t starvla_wait`。等待中执行 `touch "$run/CANCEL"` 可取消，已经启动的训练不受该文件影响。
- 维护工具时在仓库根目录运行 `python -m unittest discover -s tests -p test_wait_for_gpu.py -v`，无需 GPU 或模型权重。

## 新训练 · QwenGR00T + Qwen3-VL-2B + LIBERO

按[环境页](../infrastructure.md)激活训练环境，使用[官方示例 YAML](../../../examples/simBenchmarks/LIBERO/train_files/starvla_cotrain_libero.yaml)。下例为单卡全量微调，SDPA，单卡 batch 4，梯度累积 4，有效 batch 16。`--trainer.freeze_modules '""'` 传入空字符串，取消示例默认的 VLM 冻结。`train_starvla.py` 读取四套 LIBERO 轨迹。混合 COCO 需要 `train_starvla_cotrain.py` 和对应的数据，可用资源见[环境页](../infrastructure.md)。训练里的 `eval_interval` 记录动作误差，仿真成功率见[评测页](evaluation.md)。

先把 `GPU_ID` 改成已分配的物理卡号。命令创建唯一的运行目录，若重名会停止。用 `train.log` 和 `config.full.yaml` 追溯实际参数。

```bash
(
  set -eo pipefail
  GPU_ID=0
  export CUDA_VISIBLE_DEVICES="$GPU_ID"
  export STARVLA_DISABLE_DEEPSPEED=1 ACCELERATE_GRADIENT_ACCUMULATION_STEPS=4 WANDB_MODE=disabled
  run_id="qwen3vl_2b_libero_full_$(hostname -s)_$(date +%Y%m%d_%H%M%S)"
  run="./playground/Checkpoints/$run_id"
  mkdir -p ./playground/Checkpoints
  mkdir "$run"
  git rev-parse HEAD > "$run/commit.txt"
  python -u starVLA/training/train_starvla.py \
    --config_yaml examples/simBenchmarks/LIBERO/train_files/starvla_cotrain_libero.yaml \
    --framework.name QwenGR00T \
    --framework.qwenvl.base_vlm ./playground/Pretrained_models/Qwen3-VL-2B-Instruct \
    --framework.qwenvl.attn_implementation sdpa \
    --datasets.vla_data.data_root_dir playground/Datasets/LEROBOT_LIBERO_DATA \
    --datasets.vla_data.data_mix libero_all \
    --datasets.vla_data.per_device_batch_size 4 \
    --trainer.freeze_modules '""' \
    --trainer.gradient_accumulation_steps 4 \
    --run_root_dir ./playground/Checkpoints --run_id "$run_id" \
    2>&1 | tee "$run/train.log"
)
```

- 数据、预训练权重分别从 `playground/Datasets/`、`playground/Pretrained_models/` 读取。
- `playground/Checkpoints/<run_id>/` 保存日志、配置、数据统计和 `checkpoints/steps_<步数>_pytorch_model.pt`。训练结束后看 `final_model/`。移动权重时保留父目录的配置和数据统计。
- H200 和 A100 共享输出目录。同一个 run 同时只允许一个训练进程写入。换机续训时先确认旧进程已结束、checkpoint 已写完。

## 续训已有的 SYSU 2B 实验

这条历史实验使用 `qwen3vl_2b_libero_full_20261215_142900`。续训从该目录的最新 checkpoint 恢复模型和步数，按步数重建学习率，AdamW 内部状态和数据迭代位置重新初始化。下例只针对该 run，使用保存的 `config.before-resume.yaml`。A100 的 `playground/sysu/resume_full.sh` 固定卡 2，可用 `bash playground/sysu/resume_full.sh --check` 检查。

核对 GPU、配置中的 run_id 及目标目录后执行。这里检查 30K 文件存在，实际恢复的是目录内最新一步，详见[实验记录](../experiments/libero-2b.md)。

```bash
(
  set -eo pipefail
  GPU_ID=0
  run=./playground/Checkpoints/qwen3vl_2b_libero_full_20261215_142900
  test -s "$run/config.before-resume.yaml"
  test -s "$run/checkpoints/steps_30000_pytorch_model.pt"
  export CUDA_VISIBLE_DEVICES="$GPU_ID" STARVLA_DISABLE_DEEPSPEED=1
  export ACCELERATE_GRADIENT_ACCUMULATION_STEPS=4 WANDB_MODE=disabled
  python -u starVLA/training/train_starvla.py \
    --config_yaml "$run/config.before-resume.yaml" --trainer.is_resume true \
    2>&1 | tee -a "$run/train.log"
)
```

## 如何核对

- 启动后检查 `config.full.yaml`、`train.log` 中的模型路径、冻结设置、数据集、实际 batch 和续训起点。脚本用 `tee` 写日志，请确认进程结束状态和完整保存的权重。
- `9a976af` 修复了梯度累积期间同一步反复保存的问题。旧 run 的 `summary.jsonl` 可能重复记录同一步，按文件和步数确认进度。
- 以上两条命令在 `9a976af` 按训练入口解析过配置。A100 的历史运行见实验页，H200 的验证范围见[当前进展](../STATUS.md)。
