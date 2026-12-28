# ManiSkill 仿真回归与时序对照

[使用说明](../../../examples/simBenchmarks/ManiSkill/README.md) · [Panda ACT 实验](maniskill-panda-act.md)

各节按验证时的代码和共享负载分别记录。脚本专家可读取初始场景信息，其抓放结果不能代表学习策略的表现。

## Phase 0 恢复验证

2026-12-28 在 SYSU 固化[整改前版本](../maniskill-design.md#六阶段整改路线)。以下相对路径以 StarVLA 根目录为准。恢复包在 H200 共享存储的 `playground/Checkpoints/experiments/maniskill_phase0_261228_2037/`，下文记为 `B`。A100 通过挂载访问同一份数据。

### 版本和范围

代码基线使用 Git 标签 `maniskill-phase0`。查看变更可执行 `git show --stat maniskill-phase0`，对比后续版本用 `git diff maniskill-phase0 HEAD -- starVLA/simulation examples/simBenchmarks/ManiSkill`。以下记录保留当时独立恢复的过程。标签与恢复包使用相同的程序、测试和配置，标签另含验收后的文档。仅回查代码时无需解包。

- `baseline.tar` 的 SHA-256 为 `3cc7e5ca817450f5a00b5d7178085f54bf9596fc3dd93f299f6ed82e5f29d5a0`。基于 `zhanyifeng/dev` 的 `cb1d85939eb99fee02b9e46027271e5c8ec4030b`，从 Git 导出后叠加 309 个新增、13 个修改和 3 个删除。包括仿真模块、示例、展厅、测试、文档、ACT 封装和两处训练入口依赖。三处 RoboTwin 工作树变更未混入。文件范围见 `provenance/git.json`。快照保留整改前的文档，本轮更新另存于 `provenance/docs/`。
- 恢复包共 1,141 个文件，其中 1,083 个来自代码树。没有指回原树的软硬链接。已验证已有目录和损坏归档均拒绝恢复。训练产物、缓存和调试目录留在 Git 之外。保留 `tools/native_demos.py` 兼容旧命令，首帧颜色参照与时间编码留给 D05 对照，暂未删改。独立恢复时，5880 仍在原提交，未参与本次运行验证。
- 两台机器各用 Python 3.10.22 主环境和独立规划环境。主环境为 ManiSkill 3.0.1、SAPIEN 3.0.3、PyTorch 2.6.0、NumPy 2.2.6、LeRobot 0.4.3。规划使用 MPLib 0.1.1 与 NumPy 1.26.4。版本、54 个 Panda 资产文件与 ResNet-18 缓存摘要见 `provenance/environments.json`。Panda 来自主环境，两端摘要相同。PiPER X 资产、夹爪和许可证已入包，源版本为 `680fa925cd00db7e2628563d2edc5540963045de`。见[环境安装](../../../examples/simBenchmarks/ManiSkill/README.md#准备环境)与[资产转换](../../../examples/simBenchmarks/ManiSkill/README.md#piper-x-桌面抓放)。这次验证复用已安装的依赖、缓存和驱动，未做空机重装。
- 保留 `panda_native_261227_1530` 的原生示范、LeRobot 数据、训练配置和 `plain/checkpoints/steps_2000_pytorch_model.pt`，权重 SHA-256 为 `45ebb561d8083f601dda29b95bf844e78fbdbb1aabc301175c5529390e9157dc`。另取 `maniskill_io_261227_1634` 的双本体轨迹、历史配置和汇总结果。旧 21 项摘要一致。未打包其他实验的全部衍生数据、外部场景源网格或虚拟环境。

### 这次从恢复目录运行的结果

| 检查 | 结果 | 证据，相对 B |
| --- | --- | --- |
| H200 CPU 与 A100 卡 2 | CPU 通过 74 项、跳过 8 项。A100 无头渲染、物理和规划一起通过 82 项 | `logs/h200b/run.log`、`logs/a100b/run.log` |
| 数据与展厅 | 64 条原生示范的 9,256 行动作与 LeRobot 逐项相等，控制前关节位置误差不超过 1e-6，前视和腕部各解码 9,256 帧。276 张展厅图均可解码 | `check_data.py`、`data.json` |
| Panda 末端增量回放 | 种子 4100、4101，156 和 145 步。2/2，逐步关节与末帧物体位置最大误差均为 0 | `logs/a100b/feedback/` |
| PiPER X 关节位置回放 | 种子 23、24，各 361 步。2/2，关节最大绝对误差 0.000147，末帧物体位置最大误差约 0.023 mm | `logs/a100b/piper_x/` |
| Panda ACT | 1501、1502，每回合 300 步。步进与实时异步各 2/2 | `logs/a100b/step/`、`logs/a100b/realtime_async/`、`verification.json` |

本次托盘任务沿用双 RGB、16 维状态、块长 24、每 6 步刷新，物理 500 Hz、控制 50 Hz、相机 20 Hz，无额外时延。实时异步 RTF 中位数 1.00009，控制超时 16/600，物理超时 1805/6000，相机跳过 0/242，保持 5 步。卡 2 与其他作业共享。仅验证恢复后的静态闭环，时钟整改和动态对照仍待做。

历史种子 1501–1520 的两组 20/20 已核对 40 份逐回合记录、命令和日志，见 `provenance/history/`。历史配置的 `policy` 为 `pick`，命令显式指定了同一 ACT 权重。当前[策略加载](../../../starVLA/simulation/collection.py)优先用显式权重，[入口](../../../examples/simBenchmarks/ManiSkill/run.py)将其标成 `act_checkpoint`。除该字段和回合数，解析后的配置值一致。首轮恢复脚本误查命名空间包的文件路径，在进入测试前退出。改查实际模块 `runtime.py` 后重跑，原始失败日志在 `logs/h200/`、`logs/a100/`。

### 后续怎么回归

- 每批先在候选代码上跑[三组回归测试](../maniskill-design.md#已有测试入口与验收记录)，另加能暴露当批问题的正常和异常用例。CPU 结果单列。改本体、动作、录制或渲染时，在仿真机重放两条 Panda 和两条 PiPER X 轨迹，按现有 [轨迹检查](../../../starVLA/simulation/trajectory.py) 逐步核对动作和关节、末帧物体、任务结果和丢帧。
- 改模型、数据接口、控制或时钟时，用同一权重和输入复跑步进、实时异步各两回合。需要复核完整静态成绩时，在两种模式各跑 1501–1520 全部 20 回合。成功率、保持、跳帧和局部超时分别报告。新增异步算法和动态任务按 D07、D08 另设对照。
- `B/regress.sh` 校验的是冻结版。测试后续代码时，从候选仓库根目录复用相同参数和输入，另开输出目录，保留差异和失败日志。不要把新代码覆盖进基线。历史恢复命令如下。

```bash
# 在 SYSU 的 StarVLA 根目录执行。每次新建目录，重复使用时换一个名称。
B="$PWD/playground/Checkpoints/experiments/maniskill_phase0_261228_2037"
W=$(cd ../.. && pwd)
T=$(mktemp -d "$PWD/playground/Checkpoints/debug/p0-XXXXXXXX")
bash "$B/restore.sh" "$T/source"
(cd "$T/source" && "$W/.venvs/h200/maniskill/bin/python" -B "$B/check_data.py") > "$T/data.json"
cmp "$T/data.json" "$B/data.json"
bash "$B/regress.sh" h200 "$W" "$T/source" "$T/cpu"
echo "${T##*/}"
```

```bash
# 在 A100 的 h200-shell 内，从 StarVLA 根目录执行。将上一步打印的目录名传给函数。
p0_gpu() {
  local B T
  B="$PWD/playground/Checkpoints/experiments/maniskill_phase0_261228_2037"
  T="$PWD/playground/Checkpoints/debug/$1"
  bash "$B/regress.sh" a100 "$H200_ROOT/zhanyifeng" "$T/source" "$T/gpu" 2 &&
    (cd "$T/source" && "$H200_ROOT/zhanyifeng/.venvs/maniskill/bin/python" -B "$B/verify.py" "$T/cpu" "$T/gpu" 2)
}
p0_gpu p0-XXXXXXXX
```

A100 入口先查挂载和卡 2 余量。脚本固定使用这次的环境布局和卡号，重跑前确认机器可用。若改回完整对照，同时把最后两条命令末尾的回合数改为 20。两台机器测试范围重叠，不能相加。结果目录存在时拒绝覆盖。

## 原生示范、整理与回放

2026-12-27 在 SYSU 共享工作区验证，基于 `zhanyifeng/dev` 的 `cb1d859` 和当前工作树，仿真机为 A100 卡 2，物理使用单环境 CPU PhysX，图像由 Vulkan 渲染。命令和扩展方式见[示范采集与回放](../../../examples/simBenchmarks/ManiSkill/README.md#示范采集与回放)。

```bash
ID=maniskill_io_261227_1634
EXP=playground/Checkpoints/experiments/$ID
DATA=playground/Datasets/$ID
DEBUG=playground/Checkpoints/debug/$ID
```

### 数据通路

| 验证内容 | 结果 | 证据，路径相对 `EXP` |
| --- | --- | --- |
| 官方规划解法 | `PickCube-v1` 用 `pd_joint_pos` 采集 3 条，全部重放通过，共 233 步 | `native_pick/` |
| 外部官方数据 | 原始清单中取第 2 至 13 号，共 12 条 890 步。官方回放渲染 RGB，官方转换器导出 qpos。另用原生 `ManiSkillTrajectoryDataset` 读回前两条 136 步 | `native_rgb/replayed/` |
| 转换控制器 | 第 12、13 号从关节位置转换为 `pd_ee_delta_pos`，2 条共 151 步，转换后重新执行通过 | `delta_pos/replayed/`、`delta_pos/results.json` |
| Panda 与 PiPER X | 托盘反馈专家 2 条 301 步、推块 2 条 280 步、PiPER X 桌面抓放 2 条 722 步，全部通过。PiPER X 另在新进程重放导入 | `feedback/`、`push/`、`piper_x/`、`piper_import/` |
| 分区域录制 | 4 × 4 每区 1 条，共 16 条原生轨迹。旧版 64 条归档也能读入 | `per_cell/record.json` |
| 自定义任务和专家 | 通过外部模块注册桌面子类，额外要求方块末帧 y 大于 0.10 m。整回合专家 2 条 600 步均成功，单独重放第 2 条通过 | `custom/`、`custom_replay/`、`evidence/check_plugin.py` |
| 遥操作 | 标准输入 2 条 143 步。网页接口 156 步，检查令牌、过期画面、越界输入、提前保存与重录。另用无头浏览器经临时隧道操作双视角网页，145 步后成功保存 | `teleop/`、`web/`、`web_import/`、`evidence/browser/` |
| 在线与旧格式 | 实时策略采集 2 条 600 步，按实际控制时刻写数据。旧 NPZ 重放导入 1 条 140 步 | `live/`、`legacy_npz/` |
| 多批合并 | 反馈和在线两批按来源合并，共 4 条 901 步。改用 128 像素、25 Hz 相机、50 Hz 控制并按拍摄时刻对齐，全部通过。另取 1 条由官方 CPU 回放通过 | `merged/sources.jsonl`、`merged_review/`、`native_verify/` |
| 双 Panda 字典动作 | `TwoRobotStackCube-v1` 录制 6 步，关节最大偏差与末帧物体位置偏差均为 0。只测动作与状态对应关系，未完成堆叠 | `evidence/dual/` |
| 已训练 ACT 采集 | 同一权重在 101、102 两个初始种子各执行 300 步，均成功且通过重放。每条使用 50 个模型动作块。与相同初始场景的脚本示范相比，原生指令的平均绝对差分别为 0.2034、0.2043 | `act_record/`、`live/` |

单独用 h5py、PyArrow 和 PyAV 核对 `EXP/dataset_checks.json` 中的 15 份数据集。按回合核对 40 条记录、6595 行控制指令和 11353 帧相机图像。动作与对应源文件逐元素一致，有参考值的关节最大偏差为 0.000147。视频逐帧解码，检查画幅、帧率、行号、时间戳和拍摄步。另用 `LeRobotDataset` 逐回合抽取首尾行，80 个样本、116 张图像均可读，状态和动作与 Parquet 一致，见 `EXP/lerobot_reader_checks.json`。计数包含原始示范的重导入与合并，不能当作 40 个独立场景。`official`、`target` 为早期局部编号的调试输出，复核原始回合编号时请用 `native_rgb` 和 `delta_pos`。

### 学习策略与验证边界

- 在 `native_rgb` 上用 96 × 96 单路 RGB、9 维关节位置和 8 维原生动作做了 2 次 ACT 优化，批量 4，验证 L1 为 1.8607。重新加载权重后执行 8 步，未成功抓取。此项只验证数据、梯度更新、保存、加载和推理接口。见 `DEBUG/act_native_rgb/`、`EXP/qpos_inference/`。
- 另用[已训练的 Panda 托盘 ACT](maniskill-panda-act.md#maniskill-原生录制与无时间编码-act) 的 `plain/checkpoints/steps_2000_pytorch_model.pt` 回归。相同种子 1501–1520，每回合 300 步，动作块 24 步，每 6 步请求一次，未注入额外时延。步进与实时异步均为 20/20。实时异步的实时因子中位数为 1.00015，跳过 1/2420 次相机请求，150/6000 个控制周期和 15910/60000 个物理步超过截止时刻。见 `EXP/regression_step/` 和 `EXP/regression_realtime_async/`。静态任务成功与实时调度是否准时应分别判断。
- 网页和设备流测试重用了已知动作并实际推进仿真。未组织人工采集。A100 的原生 Viewer 在虚拟显示下无法呈现画面。模拟按键调用官方 Panda 交互解法可完成 6 个夹爪控制步，真实桌面拖拽未验证。无头机器使用网页即可。
- 本机注册表列出 76 个任务、44 种本体和 8 种场景构建器。内置规划表中 Panda、SO100 和 xArm6 系列分别有 12、1、4 个条目。上表只覆盖列明的任务与本体，未逐一验证所有组合。

H200 CPU 回归 74 项通过、8 项跳过。在 A100 同时启用 `STARVLA_TEST_PHYSICS=1` 与 `STARVLA_TEST_PLANNER=1` 后，82 项全部通过。全套测试记录 3168 条警告。另将 `RuntimeWarning` 设为错误重跑物理与相机读回的 4 项，全部通过。这 4 项的 2349 条警告来自 ManiSkill 的 `base_agent.py` 在 NumPy 2 下检查动作时触发的弃用提示。运行命令、测试输出、代码快照与 SHA-256 见 `EXP/evidence/`，完成状态与策略指标见 `EXP/verification.json`。

## 目录调整后的验证

本次验证目录为 `playground/Checkpoints/debug/ms_layout_261226_1625/`。A100 卡 0 的 `mslayoutcheck26.log` 记录了 39 项通过的测试和 4 条来自 ManiSkill 的 NumPy 弃用警告。另用原有外部模块 `ms_offset_plugin` 注册带基座偏移的 PiPER X，执行专家动作后放置成功。Panda 的独立 MPLib 规划器生成了 404 步、8 维的关节控制轨迹，此项只核对规划输出。

使用前视与腕部相机，运行异步脚本专家并额外注入 40 ms 延迟。Panda 通过新配置路径完成 300 步抓放，PiPER X 通过旧配置和旧策略路径完成 361 步抓放，详见 `panda_new/`、`piper_old/` 和 `mslayout26.log`。

H200 上用 CPU 分别加载已有 Panda 和 PiPER X 的 `best_loss.pt`。每份权重使用相同的随机双视角输入和状态，调整目录前后输出的 24 × 7 动作块逐元素相同，见 `act_check.log`。

另用种子 101、102 采集两条新的 Panda 示范，均通过独立动作回放。LeRobot v3 中 600 行动作与对应 NPZ 逐元素一致。用 `--replay` 在新进程重放第一条示范，抓放成功，双视角合成视频可解码出 300 帧，尺寸为 448×224。见 `check_collect/`、`check_data/` 和 `check_replay/`。

在 H200 的 CPU 上用原 `act.yaml` 路径启动，保存第 1 步断点后用 `configs/act.yaml` 和 `--resume` 续到第 2 步。使用新采的双视角图片及本体状态，`best_loss.pt` 与第 2 步权重的预测逐元素一致。见 `chain_cpu.log` 和 `cpu_roundtrip.json`。短测权重使用临时目录，退出时自动清理。这两步只检查训练、续训与推理接口，未测 ACT 抓放成功率。

## A100 共享负载下的短测

记录目录为 `playground/Checkpoints/debug/ms_timing_20261226_1549/`。Panda 种子 17，异步脚本抓放，注入 40 ms 等待，500 Hz 物理、50 Hz 控制、20 Hz 双相机，两个视角均为 224×224。每组两回合，首帧计入计划拍摄数。各回合开始时卡 0 利用率为 99% 至 100%。

| 读回与等待方式 | 跳过拍摄 / 计划 | 物理步超时 | 控制周期超时 | 各回合图像年龄中位数 |
|---|---|---|---|---|
| native + sleep | 61/242 | 1191/6000 | 14/600 | 80、80 ms |
| host + sleep | 4/242 | 1273/6000 | 25/600 | 52、53 ms |
| host + yield | 0/242 | 284/6000 | 16/600 | 51、51 ms |

上表来自 `ab_panda_*.json`，固定原脚本专家。两轮 `yield` 的主线程 CPU 时间分别为 5.95 和 5.94 秒，每回合仿真 6 秒。PiPER X 单轮对照见 `ab_piper_x_*.json`，保留 `sleep` 时跳过拍摄从 30/145 降到 2/145。

另用 `host + yield` 交替测试原版、优化版、优化版、原版脚本专家，见 `expert_panda_*.json`。将每回合固定的目标位置与夹爪指令提前展开，控制超时从 15/600 降到 1/600，优化版两回合仍跳过 3/242 次拍摄。此项仅影响笛卡尔脚本专家，不能推断 ACT 推理耗时或成功率。共享负载会波动，以上数字仅供复测对照。

## 统一控制器与本体扩展回归

本次在 A100 卡 0 上运行，证据位于 `playground/Checkpoints/debug/ms_review_20261226_153228/`。物理一致性测试用种子 17，对每台机械臂固定同一串动作再切换运行配置，对照控制器类名、本体状态和方块位置，逐步绝对误差容限为 0.0001。启用物理测试后 32 项全部通过，见 `msfinal26.log`。

另外用脚本专家测试双相机和真实时钟，见 `rollout.py` 和六份逐回合 JSON。Panda 用种子 17，PiPER X 用种子 23，每台在逐步、实时同步和实时异步下各完成一次放置。逐步模式无注入延迟，两条轨迹都通过重放。两个实时模式每次请求额外等待 40 ms，物理、控制和相机分别为 500、50 和 20 Hz。表中延迟为从推理开始到首次执行的中位数，跳帧分母含初始帧。

| 本体 | 实时模式 | 延迟 (ms) | 超时控制周期 | 超时物理步 | 跳过快照 |
| --- | --- | ---: | ---: | ---: | ---: |
| Panda | 同步 | 63.60 | 5/300 | 599/3000 | 43/121 |
| Panda | 异步 | 63.05 | 9/300 | 594/3000 | 40/121 |
| PiPER X | 同步 | 60.92 | 8/361 | 6/3610 | 38/145 |
| PiPER X | 异步 | 61.08 | 4/361 | 6/3610 | 41/145 |

实测时显卡处于共享高负载状态。实时倍率接近 1 仍有物理步超时和丢帧。这里每种组合只测一回合，用于检查执行路径，不能用于比较算法成功率。两种脚本专家都依赖初始场景真值。

旧版兼容性见 `mscompat26.log`。Panda 和 PiPER X 各自回放了旧实验的第一条示范，分别执行 300、361 步并通过成功判定。两份旧 ACT 权重各做一次双相机前向，动作块形状为 24 × 7，数值均有限。这里没有重新训练，也没有验证学习策略的闭环成功率。

扩展测试通过 `--module ms_offset_plugin` 注入独立模块，注册继承 PiPER X 的新 uid，将基座沿 X、Y 各平移 1 cm，沿用 `policy: table`。种子 17 的 361 步抓放成功，前视与腕部相机均启用。测试模块只放在上述调试目录，运行器无需增加分支。详见 `msext26.sh` 和 `offset/results.json`。

## 改造前的验证记录

在 A100 上检查了展厅对应的 15 个内置任务、自定义桌面任务的 Panda、Panda 腕部相机版、SO-100、Fetch 四种本体和原抓放任务的关节控制。20 组均通过创建、重置、执行一步和 RGB 出图检查。原生推块与网页导出的桌面放置配置完成了脚本示范和重放，单视角推块数据完成 ACT 前向、反向与预测。双 Panda 异步试运行 40 步，零物理步超时，13 个控制周期超时。以上用于检查接口，不代表任务成功率或实时性能保证。

PiPER X 在 A100 上完成了展厅导出配置的放置测试和目标高度 9 cm 的抬升测试。种子 17 至 19 的三条放置示范均通过动作重放，LeRobot v3 共记录 1,083 帧。脚本专家在种子 23、24 加入 40 ms 延迟时两次放置成功，分别有 12 和 9 个控制周期超时，每回合共 361 个周期。ACT 只训练了两步，在种子 31 的逐步和异步闭环中均未完成放置。异步回合未注入额外延迟，策略调用耗时中位数 29.9 ms，95 分位 36.2 ms，19 个控制周期超时。这组测试仅检查数据、训练和执行接口，不能用来比较策略表现。
