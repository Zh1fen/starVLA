# ManiSkill 单臂实时抓放

从 StarVLA 仓库根目录运行。默认任务使用 Panda 腕部相机版，将红色方块放入带挡边的绿色托盘。成功要求方块中心位于托盘内侧、落到盘底、速度低且已松爪。场景使用 CPU PhysX 和独立进程中的 Vulkan 双相机。训练和推理复用 StarVLA ACT。

## 准备环境

仿真机需要可用的 NVIDIA Vulkan 驱动和 CUDA。无需桌面显示服务。以下命令用于新机器，已有环境直接使用其 Python。环境根目录由使用者指定。

```bash
export ENV_ROOT="$HOME/.venvs"
uv venv --python 3.10 "$ENV_ROOT/maniskill"
uv pip install --python "$ENV_ROOT/maniskill/bin/python" -r examples/simBenchmarks/ManiSkill/requirements.txt
export PY="$ENV_ROOT/maniskill/bin/python"
```

仅在使用关节规划时创建以下独立环境。MPLib 0.1.1 的规划器在 NumPy 2 下会崩溃，LeRobot 0.4.3 的依赖需要 NumPy 2。规划进程使用相邻的 `maniskill-planner`，也可用 `MANISKILL_PLANNER_PYTHON` 指向其他兼容解释器。

```bash
uv venv --python 3.10 "$ENV_ROOT/maniskill-planner"
uv pip install --python "$ENV_ROOT/maniskill-planner/bin/python" numpy==1.26.4 mplib==0.1.1
```

## 运行一次

先选择允许使用的显卡。示例用首张可见卡，单环境的默认配置见 [panda.yaml](panda.yaml)。

```bash
"$PY" -m examples.simBenchmarks.ManiSkill.run --mode realtime_async --episodes 1
"$PY" -m examples.simBenchmarks.ManiSkill.run --mode realtime_sync --delay-ms 40
"$PY" -m examples.simBenchmarks.ManiSkill.run --mode step --control pd_joint_pos
```

| 模式 | 物理时钟 | 策略请求与动作 |
|---|---|---|
| `step` | 等待策略与相机，按仿真步推进 | 每隔 refresh 个控制步请求新动作块 |
| `realtime_sync` | 按真实时间推进 | 发请求后保持控制目标，结果到达从第一项开始执行 |
| `realtime_async` | 按真实时间推进 | 发请求后继续消费旧动作块，按发起步丢弃过期前缀，再替换剩余动作 |

- `--delay-ms` 是每次请求附加的固定等待。控制频率 50 Hz 时，24 步动作覆盖 480 ms。异步模式中超出覆盖范围的动作块会被全部丢弃。
- 每次最多一个在途推理。动作耗尽时末端增量归零或保持关节位置，维持最近夹爪目标。实时模式可能发生时钟抖动。平均实时倍率接近 1 仍要检查超时次数。
- `pd_ee_delta_pose` 使用按初始位置生成的脚本专家，7 维归一化末端位姿增量和夹爪指令。建议保留默认 refresh=6。改变刷新间隔或加入高延迟会改变开环轨迹。
- `pd_joint_pos` 用 MPLib 预先生成 7 维绝对关节目标加夹爪指令。规划发生在计时前。未指定 --steps 时，专家回合会按需延长以执行完整轨迹。两种控制格式应分别建数据集和训练。
- 目前只有单环境。策略只能看到双视角和 16 维机器人状态，包括 7 个关节位置、两个指关节位置、末端 xyz 和 wxyz。脚本和规划专家单独使用物体初始真值。

## 采集、训练和回测

```bash
RUN_ID="maniskill_$(date +%Y%m%d_%H%M%S)"
DATA="playground/Datasets/$RUN_ID"
EXP="playground/Checkpoints/experiments/$RUN_ID"
ACT="$EXP/act"
"$PY" -m examples.simBenchmarks.ManiSkill.run --mode step --episodes 3 --collect "$DATA" --no-video --output "$EXP/collect"
"$PY" -m examples.simBenchmarks.ManiSkill.train --dataset "$DATA" --steps 3 --batch-size 2 --output "$ACT"
"$PY" -m examples.simBenchmarks.ManiSkill.run --checkpoint "$ACT/act.pt" --seed 117 --mode realtime_async --output "$EXP/eval"
```

这是跑通接口的小实验。正式实验要扩大采集量、训练步数和独立评测种子。--episodes 是尝试数，只有成功回合写入数据集。路径已存在时拒绝覆盖。--no-video 关闭预览，保留数据集双路视频。

数据由官方 LeRobotDataset 写成 v3.0，每行对应一次控制，保存实际动作。20 Hz 相机按最新可用帧对齐到 50 Hz，因此视频会重复帧。`observation.camera_tick` 保存原始拍摄物理步，`timing` 保存相对本轮计时起点的采集、可用、观测、执行时间（秒）。第一帧在计时开始前准备，相对时间可为负值。

训练入口用官方数据读取器生成不跨回合的完整动作块，送给 StarVLA 的 ACT 封装。小规模训练直接用原始控制值，RGB 转为 [0,1]，ResNet18 从随机初始化开始。保存推理权重、训练参数和损失日志。当前入口不提供优化器断点恢复。评测在计时前进行一次模型预热。按模型训练时的图像尺寸、控制频率和控制器配置回测，关节策略需指定 --control pd_joint_pos 和足够的 --steps。

## 产物与复核

单次运行默认写入 `playground/Checkpoints/experiments/maniskill_*`。上面的示例用 `--output` 将采集日志、ACT 权重和回测结果分别写入同一实验下的 `collect/`、`act/` 和 `eval/`。config.json 记录运行参数，results.json 按完成的回合更新。每回合的 MP4 左边为外部视角，右边为腕部视角。对应 JSON 中 camera、inference 和 control 使用同一单调时钟，source=-1 表示该步没有可用策略动作。physics_overruns 统计物理步晚于 2 ms 预算的次数，control_overruns 统计超过 20 ms 控制截止时间的次数（按默认频率）。首帧也计入 frames，dropped 统计渲染进程繁忙时主动跳过的快照。

```bash
"$PY" -m pytest -q tests/test_maniskill_runtime.py
```
