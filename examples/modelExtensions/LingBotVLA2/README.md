# LingBot-VLA v2 6B 接入说明

[模型入口](../../../starVLA/model/framework/VLM4A/LingBotVLA2.py) · [训练与评测命令](../../simBenchmarks/Robotwin/train_files/lingbot_v2/README.md) · [验证记录](../../../docs/lab/experiments/lingbot-v2-robotwin.md)

用通用 Base 开始新任务的微调。复现 RoboTwin 时使用官方 50K。转换、训练和推理均在 StarVLA 内完成，无需安装 LingBot 官方仓库。仿真另需 RoboTwin 环境。

## 从哪里改模型

| 研究内容 | 代码位置 |
| --- | --- |
| 联合 Transformer、流匹配训练和动作采样 | [flow_matching.py](../../../starVLA/model/modules/action_model/lingbot_v2/flow_matching.py) |
| 动作专家、MoE 和条件归一化 | [action_expert.py](../../../starVLA/model/modules/action_model/lingbot_v2/action_expert.py) |
| 当前和未来帧的深度、视频对齐头及损失 | [alignment.py](../../../starVLA/model/modules/action_model/lingbot_v2/alignment.py) |
| 生成 LingBot 专用的监督目标 | [targets.py](../../../starVLA/model/modules/action_model/lingbot_v2/targets.py) |
| 可独立复用的教师网络 | [vision_teacher/](../../../starVLA/model/modules/vision_teacher/) |
| 机器人描述、关节归一化和槽位打包 | [embodiment.py](../../../starVLA/dataloader/embodiment.py) 和 [processor.py](../../../starVLA/model/modules/action_model/lingbot_v2/processor.py) |

MoGe-2 从 RGB 估计深度，LingBot-Depth（类名 `MDMModel`）用 RGB 和估计深度提取几何特征。两者共享 `dinov2/` 的基础层，分别使用 RGB 和 RGB-D 编码器。DINO-Video 生成时序特征。训练开启对齐且样本没有缓存目标时才加载教师。对齐头直接注册在策略上，保留既有 `policy.*` 权重键名。

## 权重转换

在仓库根目录激活 StarVLA 环境。需要支持 Qwen3-VL 的 Transformers、PyTorch、torchvision、Triton、OpenCV、SciPy、h5py 和相应的 CUDA 依赖。转换器 [convert.py](convert.py) 通过 `--release` 区分两种发布格式，检查分片索引、参数映射、数据类型和数值。已有转换产物可直接使用。再次转换时请选不存在的输出目录。

两个示例都从 [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17) 读取配置和分词器。视觉语言模型的参数已包含在 LingBot 权重中。

### 通用 Base

[官方 Base](https://huggingface.co/robbyant/lingbot-vla-v2-6b/tree/11c703bf6a5c1f45b3b69168482da11fdbba53d7) 的六个分片、索引和配置位于同一目录。发布配置只给出骨干类型，[architecture_6b.json](architecture_6b.json) 补充了 36 层、32 个专家、Top-4 路由及下游因果注意力设置。Base 不绑定机器人，训练时需显式指定 `framework.embodiment`。

```bash
PYTHONPATH=. python examples/modelExtensions/LingBotVLA2/convert.py --release base \
  --checkpoint playground/Pretrained_models/lingbot-vla-v2-6b \
  --processor "$STARVLA_WORK/weights/Qwen3-VL-4B-Instruct-processor" \
  --output-dir playground/Checkpoints/lingbot_v2_6b_base_starvla
```

### RoboTwin 50K

保留[官方 50K](https://huggingface.co/robbyant/lingbot-vla-v2-6b-robotwin/tree/0451855729ec904f970600e0aec8b84661423afe) 顶层 `lingbotvla_cli.yaml` 与分片目录的相对位置。默认采用 [ALOHA 原始统计量](../../simBenchmarks/Robotwin/train_files/lingbot_v2/robotwin_stats.json)。

```bash
PYTHONPATH=. python examples/modelExtensions/LingBotVLA2/convert.py --release robotwin \
  --checkpoint playground/Pretrained_models/lingbot-vla-v2-6b-robotwin/checkpoints/global_step_50000/hf_ckpt \
  --processor "$STARVLA_WORK/weights/Qwen3-VL-4B-Instruct-processor" \
  --output-dir playground/Checkpoints/lingbot_v2_robotwin_starvla
```

机器人描述的读取顺序为显式指定的 `framework.embodiment`、转换目录的 `embodiment.json`、旧版 50K 的 `norm_stats.json`。旧版使用仓库的相机和槽位映射，保留权重自带的统计精度。加载微调权重时也要保留处理器、架构、统计文件和训练时使用的机器人描述。

## 接入其他机器人

1. 参照 [robotwin.json](../../simBenchmarks/Robotwin/train_files/lingbot_v2/robotwin.json) 配置相机顺序、状态和动作各自映射到 55 维空间的槽位、训练集每个轴的 `q01` 和 `q99`。在读取器与仿真客户端统一单位、坐标系和绝对或增量控制方式。
2. 读取器返回 `image`（有序 RGB 列表或相机名字典）、物理单位的 `state`、`lang`、`action`（50 × 动作维度）及布尔向量 `action_is_pad`。已经按同一边界归一化时才设置 `action_is_normalized=true`。填充时间步和未启用的轴不计入流匹配损失。
3. 视觉对齐需提供当前和未来主视角 RGB，也可提供 `targets.py` 中 `TARGETS` 定义的全部四组缓存特征，官方配方每组为 256 × 1024。只训练动作时可关闭 `framework.use_alignment`。
4. 在训练配方中选择 `datasets.vla_data.dataset_py`，设置 `framework.embodiment`、`action_dim` 和 `action_horizon`，保留 Base 的资源和初始化路径。新任务还要单独对接相应的仿真客户端。

## 验证

```bash
PYTHONPATH=. python tests/test_lingbot_v2.py
PYTHONPATH=. torchrun --standalone --nproc_per_node=2 tests/check_training_restart.py
```

第一条命令执行离线单元测试。第二条用 CPU 小模型检查梯度累积、跨轮采样及两种优化器的双进程续训。

单样本 CUDA 检查需要真实示范和教师权重。下例选择物理卡 2，限制 PyTorch 使用该卡 36.8% 显存。确认有足够可用显存后再执行。该检查验证六项损失和五组梯度，不更新或写入模型。

```bash
CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)" \
  PYTHONPATH=. python tests/check_lingbot_batch.py --memory-fraction 0.368
```

默认读取转换后的 Base，可追加 `--checkpoint playground/Checkpoints/<run_id>/final_model/pytorch_model.pt` 检查同架构微调结果。用 `PYTHONPATH=. python tests/check_lingbot_run.py playground/Checkpoints/<run_id>` 在 CPU 上核对训练记录和参数更新。

## 来源与许可

模型、路由算子、教师和配方移植自 [Robbyant/lingbot-vla-v2 的 951475ae 版本](https://github.com/Robbyant/lingbot-vla-v2/tree/951475ae1b1d87553e7dc47c97b53a3d695c0d13)。保留 [Apache 许可](../../../starVLA/model/modules/action_model/lingbot_v2/LICENSE) 和教师源码各自的声明。MoGe 采用 [MIT 许可](../../../starVLA/model/modules/vision_teacher/moge/LICENSE)，仅使用深度推理路径，权重按 [MoGe 模型卡](https://huggingface.co/microsoft/moge-2-vitb-normal) 单独获取。LingBot-Depth 加载时将发布版的 `depth_mask_patch_embed.proj` 映射到 `depth_patch_embed.proj`，并检查编码器缺失参数。
