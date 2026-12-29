# ManiSkill 仿真回归与时序对照

[使用说明](../../../examples/simBenchmarks/ManiSkill/README.md) · [Panda ACT 实验](maniskill-panda-act.md)

各节按验证时的代码和共享负载分别记录。脚本专家可读取初始场景信息，其抓放结果不能代表学习策略的表现。

## Phase 2.1 复核

2026-12-29 复查 `maniskill-phase2` 时发现 9 个问题，重新打开 D01.1、D01.3、D01.4 和 D05.3。修复提交 `1761b37`，阶段标签 `maniskill-phase2.1`。本节证据均在 SYSU 共享目录 `playground/Checkpoints/experiments/phase2_1_261229_1605/`。原 Phase 2 的记录保留在下一节。

### 哪些结果要重新解释

- **原生时限和演示预算分开。** 真实 PickCube 将原生时限覆盖为 2 步，运行预算为 4 步。开启 `stop_on_done` 在第 2 步停下，关闭时执行 4 步。两者都从第 2 步起记录截断。原始 PiPER X 演示从第 150 步起截断，固定回放继续到第 361 步。它验证能复现该段动作，不能据此报告原生时限内的任务成功率。
- **画面必须在实际调度路径上取样。** 原测试在 `step` 返回后主动拍摄，漏掉控制周期最后一刻的任务更新。现用真实物理回调在第 10 个物理步结束时将方块从红色改为蓝色，直接取调度器交付的帧与主环境 RGB 对照。周期中间的曝光仍在对应物理步采样。
- **任务成功与实时性分开。** 原 Panda 相对平移 ACT 使用步进与实时异步两种模式，种子 1501、1502，每回合执行 300 步。第 300 步同时达到原生时限并满足末帧成功条件，步进和实时异步各 2/2。两种模式各交付 242 帧，均未跳帧。实时异步等待新动作时保持了 4 步，控制周期超时 26/600，物理步超时 1,815/6,000。实时倍率约 1.0001、1.0002。只做了旧权重回归，两个种子的结果不能外推到其他场景。时钟误差仍归 D03。

### 九个问题与复验依据

| 审查发现 | 修复与验证范围 | 证据 |
| --- | --- | --- |
| 原生截断丢失 | 取实际包装器时限并按环境步数判定。用原生包装器对照无时限、2 步和 4 步，再跑上述 PickCube 实景 | `test_build_preserves_native_time_limit`、`test_real_native_horizon_and_fixed_budget` |
| 控制边界曝光早于场景更新 | 物理步照常计时，控制边界等原生任务回调结束后再曝光。检查 500/50/20 Hz 的中间采样和 500/50/50 Hz 的逐周期采样。双视角实景共 7 组 | `test_exposure_includes_native_after_control_step`、`gpu02/sync/render.json` |
| 官方重放重建后丢失 IK 保护 | 每次重置后重查基座并绑定新求解器。真实 Panda 强制重建后注入 1 次 IK 失败，记录 1 次拒绝。另用种子 4100、4101 强制重建，带保护的官方回放 2/2，301 步动作和关节参考逐项相等 | `proof01/guard.json`、`positive01/guard_positive.json`、`test_official_same_control_is_guarded_and_atomic` |
| 无运动学描述的示范漏检 | 先校验本体、控制模式、频率、列顺序、维度与数据类型。双臂缺控制器、错编号、错列等拒绝训练。对外接本体的真实导出分别调换动作与三列状态的字段顺序，4/4 被拒绝。已知本体额外校验物理描述。两代数据 16 组配置可读，官方 qpos 的 890 帧旧示范和 159 帧新导出也能读取 | `test_act_validates_native_dataset_without_kinematic_spec`、`external.json`、`layouts02.json`、`logs/qpos0{1,2}.log` |
| 大快照发送不受超时限制 | 单线程负责握手和管道收发，只保留一个请求。握手前后停读、迟到与恢复均有覆盖。另用 2 MiB 快照、80 ms 期限，停读时约 80.17 ms 报错，关闭耗时约 3.67 ms | `test_large_snapshot_timeout_includes_startup_and_send`、`ipc.json` |
| 历史状态共用可写缓冲 | 保存控制时状态的独立副本。在三步复用缓冲测试中，两种对齐模式均保留 0、1、2 三次状态 | `test_observations_own_backend_scratch_buffer` |
| 多臂走单臂快速路径 | 对 Dict 动作先还原，执行正常 `step`。真实双 Panda 额外开启快速路径标记，仍正常推进。另录制并回放 6 步，两臂关节和末帧物体位置偏差为零。未完成堆叠任务 | `test_multiarm_opt_in_still_unflattens_dict`、`test_dual_arm_actions_roundtrip` |
| 原始动作回放锁死相机 | 允许重选视角，保留物理接口和频率检查。模型部署与轨迹合并仍检查传感器映射、顺序 | `sample01/verification.json`、`logs/audit01.log` |
| 权重入口继承专家参数 | 显式模型覆盖 YAML 的专家策略及其专用参数，命令行冲突仍拒绝。覆盖两种入口、四类参数，并在带采集设置的 YAML 上加载原 ACT | `test_checkpoint_drops_inherited_expert_options_but_rejects_explicit`、`sample01/act_from_expert.yaml` |

### 数据和时序交叉检查

从 `maniskill_io_261227_1634` 的两种本体各选前两个回合。Panda 只导出前视，PiPER X 将腕部移到前视之前。4/4 可复现，1,023 条指令与 HDF5 逐项一致。Panda 的关节和末帧物体误差均为零。PiPER X 最大关节误差 0.000147，最大末帧物体位置误差 0.0000229 m。按 24 步动作块检查 Panda 的 255 个窗口与 PiPER X 的 676 个窗口。在关节和末端空间分别还原相对目标，最大分量误差低于 0.00000006。见 `sample01/views_report.json` 和 `logs/verify01.log`。

静止与小幅往返各跑三个 100 步回合，物理 500 Hz、控制 50 Hz、相机 20 Hz。不加延迟时各交付 41 帧。额外延迟 125 ms 时，`latest` 和 `aligned` 在两组场景中均交付 14 帧、跳过 27 次。600 个控制步全部核对帧编号、曝光与可用时间、控制和曝光状态。见 `proof01/static/`、`proof01/moving/` 和 `logs/audit01.log`。这些结果只覆盖给定负载和场景。自定义外观仍需随快照同步，主线程上的插件导出和序列化无法被超时机制强制中断。

### 复查 Phase 2.1

| 环境 | 结果 | 日志 |
| --- | --- | --- |
| H200 CPU | 181 项通过，25 项跳过 | `logs/cpu03.log` |
| H200 未安装 ManiSkill 的独立环境 | 33 项运行时测试通过 | `logs/noms02.log` |
| A100 卡 2 首轮 | 198 项通过 | `logs/gpu01.log` |
| A100 卡 2 最终，开启物理、Vulkan 和规划 | 206 项全部通过，耗时 491.65 秒 | `logs/gpu02.log` |

各轮有重叠。相对 Phase 2 的 163 项净增 43 项。首轮后又补了双臂控制器、渲染进程握手后停读等用例，并让官方规划导出的示范通过实际 ACT 数据读取器。最终 pytest 报告 9,501 条弃用警告，来自 ManiSkill 对 NumPy 数组的处理（9,029）、旧日志方法（4）和 datasets 的标量转换（468）。升级依赖时应复查。

`source.txt` 为代码提交，`logs/gpu02.sha256` 记录末轮核对的 21 个源码和测试文件。`evidence.sha256` 覆盖本批 154 个文件，清单自身的 SHA-256 为 `a003c0e2673f1189cd472d9b6140a5878922a683deee686dffdcddcd533f4eb6`。

每批改动前先跑针对该问题的故障用例，日志见 `logs/red01.log` 至 `logs/red04.log`。前两批覆盖原生时限、采样、状态复用、快速路径、参数冲突、IK 和重渲染。第三批覆盖大快照及无本体描述时的训练入口。第四批进一步暴露双臂控制器缺项、错编号、指定控制与实际不符。中途 `logs/render01.log` 和 `logs/cpu01.log` 还暴露了测试环境缺少动作空间、错误回包被重复消费和历史相机描述检查的问题。对应的回放漂移、进程退出、基座旋转和限位测试均纳入最终回归。

在仓库根目录使用已配置的 ManiSkill 环境。GPU 运行前还需要本机可用的 Vulkan、指定的计算卡和独立规划环境，见[操作手册](../../../examples/simBenchmarks/ManiSkill/README.md#准备环境)。

```bash
# H200 仅 CPU，使用已激活的仿真环境
unset STARVLA_TEST_PHYSICS STARVLA_TEST_PLANNER STARVLA_TEST_DEMOS
python -m pytest -q -p no:cacheprovider tests/test_maniskill_*.py

# A100 完整回归，使用已验证的两种本体数据
export STARVLA_TEST_DEMOS="$PWD/playground/Checkpoints/experiments/maniskill_phase1_261228_2155/lerobot"
STARVLA_TEST_PHYSICS=1 STARVLA_TEST_PLANNER=1 python -m pytest -q -p no:cacheprovider tests/test_maniskill_*.py

# 在共享存储上核对本批证据。最后一行需要当前代码与复核版本一致
B=playground/Checkpoints/experiments/phase2_1_261229_1605
(cd "$B" && sha256sum -c --quiet evidence.sha256)
sha256sum -c --quiet "$B/logs/gpu02.sha256"
```

## Phase 2 仿真接口与独立渲染

2026-12-29 在 SYSU 首轮验收 [D01](../maniskill-design.md#d01) 和 [D05](../maniskill-design.md#d05) 的七个子项。起点为 `maniskill-phase1.1`，源代码提交 `75f847f`，阶段标签 `maniskill-phase2`。原生时限、控制步末曝光等后续修正见 [Phase 2.1 复核](#phase-21-复核)。以下路径相对于 `playground/Checkpoints/experiments/phase2_261229_1118/`。数据与权重保留在共享存储中。使用方法见[操作手册](../../../examples/simBenchmarks/ManiSkill/README.md)。

H200 上的 CPU 回归通过 140 项，跳过 23 项。A100 卡 2 启用 Vulkan、物理与规划后，最终 163 项全部通过，pytest 报告 9,492 条警告。这些测试有重叠。上一版为 147 项，本次净增 16 项，覆盖环境接口、资源清理、插件、渲染、训练与候选权重配置。命令和结果见 `logs/cpu05.sh`、`logs/cpu05.log`、`logs/full02.sh`、`logs/full02.log`。首次 162 项回归及后续原生重放、旧 ACT 闭环见 `logs/accept01.log`。修复权重筛选后增加一项用例，再跑全部 163 项。复跑同刻对照图在 `full02/sync/`。

### 任务接入和资源管理

- [环境协议](../../../starVLA/simulation/environment.py)把主环境、控制结果和渲染副本分开。调用方重置主环境并恢复轨迹初态，[执行器](../../../starVLA/simulation/evaluator.py)从环境取得动作布局。成功、终止与截断单独记录。固定步数快速路径只对本类或实例显式声明的任务生效。原生录制器接管环境后由它关闭场景。
- [ManiSkill 后端](../../../starVLA/simulation/maniskill/)持有注册表、控制器、时钟回调、场景快照、采集和原生轨迹。LeRobot 写入保留在公共层。未安装 ManiSkill 的 H200 Python 环境单独通过全部 27 项运行时测试，覆盖三种模式、丢帧、异常恢复及资源释放，见 `logs/noms03.log`。单独导入执行器、相机和时钟时还核对了没有加载 SAPIEN、PyTorch 或 ManiSkill 适配模块。这只验证了后端边界，尚未接入第二种物理引擎。
- [插件测试](../../../tests/test_maniskill_backend.py)把[测试模块](../../../tests/fixtures/maniskill_lab.py)复制到临时目录，从该模块注册继承 Panda 的本体、桌面任务、逐步策略和整回合专家。验证主进程、独立渲染和新进程重放。手动指定可信模块后导出 1 回合 3 帧。省略 `--module` 的新进程拒绝该任务，归档不能自行指定要导入的代码。

### 两类渲染问题分别检查

**画面是否正确。** 只在线下对照中让主环境也渲染。主场景与副本在同一物理步拍摄外部和腕部两路 224 × 224 RGB。按名恢复刚体、关节及相机局部位姿。材质或标记由任务显式给出完整视觉状态，资产结构变化时按版本重建并重新绑定相机。验证了初态、移动、变色、遮挡、改变外参、新增物体和下一回合重置，共 7 组。对照图和原始指标见 `accept01/sync/`，每张图从左到右为主场景外部、腕部和对应的两张副本图。

| 检查 | 标准 | 实测 |
| --- | --- | --- |
| 两路中较大的 RGB 平均绝对差，按 0–255 计 | 不高于 0.5 或重复渲染噪声加 0.25 中的较大值 | 静态噪声 0，最大约 0.000498 |
| 外部相机可见目标掩码 | IoU 至少 0.97，质心偏差不超过 1 px | 最小 IoU 为 1，最大质心偏差 0 px |
| 按主场景物体中心和相机参数独立投影 | 偏差不超过 2 px | 最大 0.649 px |
| 遮挡、改色和跨回合清理 | 已遮挡或已移除的目标色少于 5 像素 | 完全遮挡后为 0，新物体重置后消失 |

前两轮测试暴露了测试任务遗漏父类抓取判定、木纹被误识别为红色两处问题。已保留父类判定，按颜色优势和饱和度筛选，再用几何投影独立核查。原始日志为 `logs/scene01.log` 至 `logs/scene03.log`。动态任务的其他外观变化仍需实现并验证各自的同步接口。

**画面何时可用。** 只给子进程的非首帧渲染增加 125 ms 等待。Panda 种子 1501，实时异步，物理 500 Hz、控制 50 Hz、相机 20 Hz。每个回合 100 个控制步，含第 0 帧共 41 次拍摄机会。静止和小幅往返各复用同一相机进程跑三个回合。相机忙时跳过新请求，最多一份在途快照。以下为这次共享负载下的结果。

| 姿态 | 附加延迟 | 对齐 | 交付 / 跳过 | 观测时图像年龄 P95 |
| --- | --- | --- | --- | --- |
| 静止 | 0 ms | latest | 41 / 0 | 60.48 ms |
| 静止 | 125 ms | latest | 15 / 26 | 280.14 ms |
| 静止 | 125 ms | aligned | 15 / 26 | 280.13 ms |
| 往返 | 0 ms | latest | 41 / 0 | 60.68 ms |
| 往返 | 125 ms | latest | 15 / 26 | 280.26 ms |
| 往返 | 125 ms | aligned | 14 / 27 | 280.28 ms |

600 个控制步全部满足曝光、渲染完成、主进程可用、观测、下发、生效、执行结束的先后顺序。无跨回合或未来帧。静止时仅凭状态值无法发现错配。运动时每回合有 98 步当前状态与曝光状态不同。逐行核对后，`latest` 取控制时实测值，`aligned` 取曝光时保存的实测值。延迟组两者的 TCP 位置最大相差 1.158 mm。见 `delayed_render.py`、`moving_render.py`、`delay01/` 和 `moving01/`。延迟组的跳帧用于检验对齐，不能用来推断任务成功率。

### 两种本体与 ACT

- 对同一批原生记录重放并导出 LeRobot。Panda 种子 4100、4101 共 301 步，PiPER X 种子 23、24 共 722 步。固定预算下 4/4 轨迹复现，1,023 条动作逐项等于 HDF5 原始动作，最大关节偏差 0.000147 rad，末帧物体位置最大偏差 0.0229 mm。核对每个控制步对应的帧号、时序和状态列。见 `accept01/native_*` 与 `accept01/lerobot/`。
- 两种本体、关节和末端、绝对和固定锚点相对动作，共 8 种配方。每种执行两个已知目标序列，16/16 通过，绝对与相对两条路径的 TCP 最大差为 0.00527 mm。8 组 ACT 各更新一次，梯度均非零，重载输出最大差为 0。见 `logs/accept01.log`、`logs/matrix02.log`。
- 两个有完整配置的真实 Panda 权重分别来自 `panda_native_261227_1530/plain/` 的 2,000 步 XYZ 相对模型和 `maniskill_phase1_1_261229_0934/native_act/` 的一步原生模型。固定两路无红色 RGB 和本体读数，在第 0、6 步核对归一化输入、网络输出、反归一化、目标和控制指令。20 个数组最大差为 0，阈值为 1e-6。见 `fixed_input.py`、`before.npz`、`after2.npz`。用 `tag_reference.py` 从旧 Git 标签直接加载原策略和后端，再与 `75f847f` 对照，数值仍完全一致。见 `logs/compare02.log`、`tag11.npz`、`candidate02.npz`。
- 旧 `tcp_targets`、时间编码、红色参照和锚点噪声用定值样例核对。默认 ACT 只需要双 RGB 和本体状态。保留有配置的旧平移复现入口 `--legacy-tcp`。初版单文件或缺失控制器元数据时明确拒绝，改用当前配方重新训练。新相对末端模型用 `--action-space eef --action-representation relative`，不沿用旧版仅平移的语义。
- 使用 `regress01/lerobot/` 的新导出，分别通过正式训练入口以 batch 2 更新一步，再加载权重。Panda 为 16 维状态、10 维相对末端动作，PiPER X 为 15 维状态、7 维相对关节动作。见 `train01/` 和 `logs/train01.log`。一步模型位于 `playground/Checkpoints/debug/phase2_261229_1118/train01_{feedback,piper_x}/`。未进行收敛训练。
- 筛选入口 `--select-from` 首轮保存成了 YAML 的脚本策略名，配置为整回合专家时还会误要求录制。先用 `logs/select_red.log` 复现报错，再让权重筛选覆盖专家配置。总配置保留筛选目录，候选配置记录实际权重和保护版本。两台机械臂各运行 12 步并核对配置，见 `select01/` 与 `select02/`。两者都未完成抓放，短测只检验推理和指令下发。

### PiPER X 短测为什么未执行手臂动作

一步权重在种子 1501 的 12 个控制步都触发了 `joint_limit`。收到两块预测，手臂接受 0 块。Panda 一步权重接受两块，共 4 步触发限速。模型训练只有一次参数更新，不能据此评估抓放能力。

用两条 PiPER X 原生示范独立复核，722 条目标全部通过限位。每条 361 步，按块长 24 取 338 个窗口，共 676 个。固定块起点编码、解码后的最大绝对误差为 1.49e-8。用同一模型读取两条示范的首帧，前 6 步都只有第 4 关节超限。目标在 1.6308 到 1.6352 rad 之间，URDF 上限为 1.553343 rad。见 `offline_guard.py` 和 `offguard01/report.json`。

在 A100 卡 2 以种子 1501 重建同一初态。逐块用网络输出乘标准差、加均值、再加请求时的关节角，独立计算的关节目标与运行器解码的最大差为 1.28e-8 rad。第 4 关节目标为 1.61405 至 1.61665 rad，其他五轴均在限位内。12 步均按规则保持手臂、执行夹爪。重置后让同一初态的专家计划经相对动作编码、解码和保护下发，351 步零拒绝并完成抓放，实际指令与专家计划最大差约为 7.45e-9。这里执行完整计划，未追加采集配方末尾的 10 步稳定等待。

这次拒绝来自一步模型的目标越界。保留保护规则，正式训练后需重新测量越界率和成功率。见 `guard_probe.py`、`guard01/blocks.npz`、`guard01/summary.json`、`guard01/model.json` 和 `guard01/expert.json`。

### 旧模型闭环与实时性

沿用原 Panda XYZ 相对动作 ACT、种子 1501 和 1502、每回合 300 步。物理 500 Hz、控制 50 Hz、双相机 20 Hz、动作块 24、每 6 步刷新，无额外延迟。A100 卡 2 上步进 2/2，实时异步 2/2，两种模式各交付 242 帧，无跳过。详见 `accept01/step/` 和 `accept01/realtime_async/`。样本只有两个种子。

实时异步两回合 RTF 为 1.00008、1.00010，保持动作 4 步，控制周期超时 24/600，物理步超时 1,757/6,000。实时倍率接近 1 仍有局部超时。频率与调度算法解耦、分离机器负载与时钟误差归入 Phase 3。此处没有评测 RTC 或动态目标。

### 复查 Phase 2

在 SYSU 的仓库根目录，使用 H200 的 ManiSkill Python 环境。校验清单包含 214 份脚本、数据文件和日志，含调试过程中的失败记录。清单本身的 SHA-256 为 `f6b3b0b0c76b39e3d2a21999adb1565bfdb61b93f8ac4c77a4da92af99efad74`。汇总文件 `verification.json` 另含两个真实权重的 SHA-256。下列复核命令只读，完整物理回归步骤见[验收清单](../maniskill-design.md#已有测试入口与验收记录)。

```bash
B=playground/Checkpoints/experiments/phase2_261229_1118
(cd "$B" && sha256sum -c --quiet evidence.sha256)
python -B "$B/verify.py" | diff - "$B/verification.json"
```

## Phase 1.1 复核

2026-12-29 在 `maniskill-phase1` 上修复审查提出的 8 个问题，版本为 `maniskill-phase1.1`。仍属于 [D02](../maniskill-design.md#d02)。H200 和 A100 共享实验目录 `playground/Checkpoints/experiments/maniskill_phase1_1_261229_0934/`，本节路径以此为根。原始证据保留在上一版目录。

| 问题 | 修复和验证 |
| --- | --- |
| 任务成功掩盖回放拒绝 | 独立复录累计整个回合的拒绝，并检查末步后的关节和物体位置。注入早期或末步 IK 失败、末步关节漂移及物体滑移，录制和普通重放均拒绝。官方回放整批通过后才发布。 |
| 同控制器绕过保护 | 两条 Panda 轨迹分别默认回放和显式指定相同的 `pd_ee_delta_pose`，两种写法都保留保护版本，301 步动作一致，关节与末帧物体位置最大误差均为零。另测实际转换见下文。 |
| 状态列和动作列错序 | 导出补齐控制时、曝光时两列的名称。训练核对状态、原生动作和物理目标，部署在同控制模式下还校验已有的控制器类名。旧无名列只能根据已知布局解释，无法仅凭元数据识别数值被单独调换的文件。 |
| 原生权重丢失 IK 保护 | 从限速 13、11 步的两条 Panda 示范导出 301 帧，用原生动作训练 ACT 一步，重新加载时恢复 `ik_guard_version=1`。无标记旧权重继续按采集时的控制方式运行。 |
| 关节越界吞掉夹爪指令 | Panda 与 PiPER X 越界测试均保持上一次手臂目标、执行本步夹爪指令并保留请求来源。下一步等待时保持更新后的夹爪目标。 |
| 手臂拒绝混入首次执行统计 | 对同一份旧 PiPER X 日志重算，25 步下发中 17 步被手臂接受。5 块下发，3 块至少一次被手臂接受。推理到首次接受的 P95 从原口径 111.48 ms 变为 114.65 ms，变化来自样本集合。见 `timing.json`。 |
| 单精度边界误拒 | 在线与离线统一使用 1e-6 rad 的边界容差。两台机械臂在首关节上限经 float32 存储后仍可求解，输入与输出均约束回合法范围。超出容差仍拒绝。 |
| 半圈基座姿态符号翻转 | 校验单位长度，按旋转矩阵比较。两种本体的接近 180° 基座与相反符号的四元数通过，异常范数与真实基座位移仍被拒绝。 |

### 测试范围

- H200 运行 126 项非物理检查，跳过 21 项。A100 卡 2 运行全部 147 项。两台机器的测试有重叠。A100 共报告 9,491 条警告，数量与上一轮一致，未改动上游依赖。见 `logs/cpu03.log` 和 `logs/gpu02.log`。
- A1–A8 两种本体、两种动作空间和两种表示各跑两个种子。已知目标执行 16/16，绝对与相对路径最大差 0.00527 mm。原生示范重放各 2/2，四条示范共 1,023 步，原始动作逐项一致。与旧档案的 `inputs.json` 完全相同。旧 64 条示范共 9,256 帧，在关节和末端空间都通过窗口转换。
- 8 个组合的 ACT 各用两帧做一步更新并重新加载。加载端使用原生及跨空间实测控制器元数据，重载前后预测最大差为 0。旧脚本的数字占位动作名会被新校验拒绝，原归档未改动。见 `logs/matrix02.log`。
- 旧 Panda ACT 的 2,000 步权重按种子 1501、1502 复测。控制 50 Hz、物理 500 Hz、相机 20 Hz，块长 24，刷新间隔 6，不额外注入延迟。步进 2/2、实时异步 2/2，均无丢帧。实时异步等待 4 步，控制超时 15/600，物理超时 1,680/6,000。上版同参数分别为 14 和 1,701 次超时。共享负载下的短测不用于推断调度性能变化，D03 仍待验收。
- 新训练的原生权重在 Panda 上实际执行 30 步，5 步限速。两份旧短测权重在同样的 40 ms 额外延迟下各跑 30 步，PiPER X 等待 4 步、接受 18 步、只下发夹爪 8 步，5 个下发块中手臂接受 3 个。Panda 接受 26 步，5 个块均有手臂目标生效。三次短测均未完成抓取，结论仅覆盖接口与统计。
- 故障测试使用真实 CPU PhysX 和 ManiSkill 录制器，在种子 4100 的第 156 步把 IK 返回值替换为失败。任务仍成功，关节最大偏差仅 4.43e-5，独立复录检测到 1 次拒绝，未保存回合。官方回放同样拒绝，未发布目录。恢复正常求解后，两条轨迹重新录制、StarVLA 重放与官方重放各 2/2。另用官方 PickCube 演示的第 12、13 号回合验证 `pd_joint_pos` 转 `pd_ee_delta_pos`，两条都通过。

### 如何核验

进入仓库根目录，`PY` 指向 H200 的 ManiSkill 解释器。下面的检查只读取已有产物。

```bash
E=playground/Checkpoints/experiments/maniskill_phase1_1_261229_0934
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
"$PY" -B "$E/verify.py" | cmp - "$E/verification.json"
(cd "$E" && sha256sum -c --quiet evidence.sha256)
```

`logs/red01.log` 保留第一轮反例。后续补测还暴露了状态列缺失、物理目标错序、旧调用方预建空目录的兼容问题，分别见 `logs/target02.log` 和 `logs/empty01.log`。最终测试按 [Phase 1 命令](#phase-1-复核)运行，`STARVLA_TEST_DEMOS` 指向上一版的 `lerobot/`。保留 `regress01/` 的新导出、旧 ACT 对照，`live01/` 的短测及 `fault.py` 的复现实例。所有训练日志、模型和数据仅在共享盘归档。

## Phase 1 动作与运动学

2026-12-28 在 SYSU 以 `maniskill-phase0` 为起点，候选代码最终标记为 `maniskill-phase1`。对应[验收清单 D02](../maniskill-design.md#d02)。数据与日志在 H200 共享盘的 `playground/Checkpoints/experiments/maniskill_phase1_261228_2155/`，以下记为 `E`。H200 运行离线和训练短测，A100 卡 2 用 CPU PhysX、Vulkan 和 GPU 推理。两端复用 Phase 0 的环境和资产。仅支持固定基座单臂，未在真机上验证。

### 接口与选型

- [本体](../../../starVLA/simulation/robot/embodiment.py)从本地 URDF 读取关节、速度限位和法兰到 TCP 固定链。世界、基座、TCP 的位姿用米和 WXYZ 四元数。采集、训练和推理核对本体版本、URDF 摘要、关节与相机顺序、频率、控制方式和外参。Panda 夹爪行程上限 0.08 m，PiPER X 为 0.10 m，后者双指反向。Panda 的负驱动预紧不能从实测零开度还原。
- [动作转换](../../../starVLA/simulation/robot/action.py)将原生指令还原为关节或 TCP 目标。原生增量按控制器的 `use_target` 相对上次目标或当前实测值。ManiSkill 3.0.1 这两个末端增量控制器按基座轴平移，旋转向量先限单位范数，再乘 `rot_lower=-0.1`，按内禀 XYZ 转为旋转矩阵左乘。用非零多轴指令逐步核对原生内部目标，Panda 6 种、PiPER X 3 种共 9/9 通过。模型的固定锚点相对标签按独立窗口生成，原生动作不改写。例见[使用手册](../../../examples/simBenchmarks/ManiSkill/README.md#两种机械臂的动作表示)。
- [运动学](../../../starVLA/simulation/robot/kinematics.py)用 SAPIEN 3.0.3 自带 Pinocchio，与原生 CPU 末端控制器共享模型来源，既可离线运行，也无需增加另一套 IK 依赖。用 pytorch-kinematics 0.7.6 对照 1,023 帧，FK 最大平移差 0.000084 mm。后者适合批量前向，本次没有改成批量执行。控制时复用原生逆解，只在返回后判断是否可下发。离线跨空间转换每帧以实测关节为初值，解越界时用 SciPy 的有界最小二乘和解析雅可比重试。关节与末端转换可能多解。
- [保护和回放](../../../starVLA/simulation/maniskill/environment.py)对新模型按 URDF 速度限制相邻关节驱动目标的变化量。末端模式限幅并检查原生逆解。关节目标越界时沿用此前保持动作，末端求解失败、奇异、非有限、超时或越界时保持实测手臂关节，下一步重新以实测值限速。原始模型数组非有限或形状错时直接终止，不能进入物理步。在线超时丢弃迟到结果，无法抢占已经执行的原生函数。夹爪和手臂分别处理。这里只校验运动学和驱动目标，不保证实际关节速度或路径无碰撞。

### 运动学对照

[回归样例](../../../tests/test_maniskill_robot.py)使用 Panda 腕部相机版种子 4100、4101 和 PiPER X 种子 23、24。逐帧与实测 TCP 比较 FK，用前一帧关节求当前 TCP 的 IK，回合首帧用自身为初值。记录 `FK(IK(T))` 的位姿残差，关节连续性取解与初值逐关节绝对差的最大值。阈值为位置 0.2 mm 和旋转 0.02°，局部雅可比最小奇异值低于 1e-6 则拒绝。阈值用于这两套模型的工程检查，未标定真实机器误差。

| 本体 | 有效解 | FK 最大平移误差 mm | IK 最大平移误差 mm | IK 最大角误差 ° | 最大单关节变化 rad | 离线 IK 中位数 / P95 / 最大 ms |
| --- | --- | --- | --- | --- | --- | --- |
| Panda | 301/301 | 0.000469 | 0.09979 | 0.00537 | 0.02506 | 0.80 / 1.01 / 2.43 |
| PiPER X | 722/722 | 0.000392 | 0.10000 | 0.00485 | 0.01202 | 0.76 / 1.05 / 6.07 |

常规随机目标每种本体 128 个。另用种子 628 将一个关节初值放在距限位 0.002 rad 处，用独立 FK 生成附近的可达目标。直接逆解收敛后，Panda 有 30/128、PiPER X 有 2/128 越界。离线约束重试后两组均为 128/128。不可达、奇异、错误起点、无穷数、超速、超时和下一步恢复另测。详见 `kincheck.py`、`other_fk.py`、`logs/act04.log`、`logs/edge01.log`。耗时受共享负载影响。

### 八种动作组合

每格都由两条独立示范还原目标，用真实动作队列和原生控制器推进物理，期间没有写回示范状态。每条要求任务成功，与原示范的 TCP 位置差中位数小于 1 mm、峰值小于 10 mm，同空间两种表示的峰值差小于 0.1 mm。阈值来自首轮轨迹对照，作为后续静态回归门槛。另查每格的窗口编解码、非法输入、限位或限幅，并用两帧批量做 ACT 前向、反向、更新、保存和重载。

| 编号 | 本体 | 目标 | 物理成功 | 相对原示范的最大偏差 mm | ACT 输出维数 | 更新前损失 |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | Panda | 关节绝对 | 2/2 | 9.0921 | 8 | 84.65 |
| A2 | PiPER X | 关节绝对 | 2/2 | 0 | 7 | 87.07 |
| A3 | Panda | 关节相对 | 2/2 | 9.0921 | 8 | 87.80 |
| A4 | PiPER X | 关节相对 | 2/2 | 0.0053 | 7 | 82.27 |
| A5 | Panda | 末端绝对 | 2/2 | 9.0906 | 10 | 82.99 |
| A6 | PiPER X | 末端绝对 | 2/2 | 0.0985 | 10 | 99.05 |
| A7 | Panda | 末端相对 | 2/2 | 9.0907 | 10 | 84.08 |
| A8 | PiPER X | 末端相对 | 2/2 | 0.0983 | 10 | 100.97 |

16/16 衡量已知示范目标在两种本体上的执行。Panda 每条有 13 或 11 步触发关节目标限速，导致轨迹偏离原示范。相同空间内仅替换绝对与相对标签，最大路径差为 0.00527 mm。ACT 重载前后的最大预测差为零。绝对组使用曝光对齐，相对组用最新状态，损失只检查训练链路，不能据此比较预测方法或推断学习成功率。`logs/gpu02.log` 中的 `MATRIX` 和 `logs/act04.log` 中的 `RESULT` 可逐条复核。

### 数据和策略回归

- `inputs.json` 记录原始 HDF5、URDF 和旧权重的 SHA-256。历史 Panda 64 条示范 9,256 条指令与原生归档完全一致。按关节和末端分别导入，每种都得到 6,825 个训练窗口和 959 个验证窗口，跨回合不拼接。每隔 25 个窗口和每组末尾抽查，反归一化后两种空间最大数值误差分别为 4.47×10⁻⁸ 和 2.18×10⁻⁸。见 `legacy.py`、`logs/legacy03.log`。
- 按 Phase 0 的输入重放，`native_feedback/` 和 `native_piper_x/` 各 2/2，无跳帧。新导出在 `lerobot/{feedback,piper_x}/`。301 + 722 条原始指令全部相等。与 HDF5 逐步对比，Panda 关节误差为零，PiPER X 的关节和手指坐标最大误差为 1.47×10⁻⁴，末帧刚体位置最大分量差 0.023 mm。重建的控制目标与导出值最大分量差小于 3×10⁻⁸，两种本体的开度均与实测手指位置相符。
- 带保护的两条 Panda 示范，种子 4100、4101 的限速次数分别为 13、11。复录后用 StarVLA 回放，关节与末帧物体误差均为零，再由 ManiSkill 官方 CPU 回放 2/2。关键是归档保留 `record.json` 里的 `ik_guard_version`，回放逐回合重建限速器。见 `guarded_v2/`、`logs/archive02.log`。首版验证脚本未补回渲染设备，改用与命令行相同的配置入口，过程见 `logs/archive01.log`。
- `logs/cli02.log` 复用训练入口，Panda 关节相对 1 步，PiPER X 末端相对 6 步。PiPER X 第 3 步停下并以 `--resume` 恢复。与连续训练对照，两次存盘各 234 个张量完全相等，模型文件摘要也相同。仅验证单进程 CPU，见 `resume_comparison.json`。短测权重与配置在 `smoke/cli_panda/` 和 `smoke/cli_piper/`，未保存冗余优化器副本。没有训练新的收敛基线。
- `live_panda/` 与 `live_piper/` 使用上述权重各跑 30 个控制步，块长 24、刷新间隔 6、额外延迟 40 ms。Panda 等待 4 步、接受 26 个手臂目标，其中 9 步限速。PiPER X 等待 5 步、接受 17 个目标、拒绝 8 个越界解。分别跳过 19、21 个过期动作，逐个核对请求锚点和实际取用范围。两回合均未完成任务。检查点用于接口测试，这里不报告策略成功率。
- `regression_step/` 和 `regression_realtime_async/` 使用旧 Panda ACT 第 2,000 步权重，种子 1501、1502，步进与实时异步各 2/2。保持原有 500/50/20 Hz、块长 24、刷新 6 步。异步 RTF 中位数 1.00013，物理超时 1,701/6,000，控制超时 14/600，保持 4 步，相机跳过 0/242。只验证功能回归，当前负载与 Phase 0 不同。原有两组 20/20 仍属历史记录。

### 失败及修复

首轮 PiPER X 在线奇异性检查向原生雅可比传入了不完整的关节链。现从原生求解器取全链顺序，只替换受控手臂关节，再取对应雅可比列。修复后的单步更新模型连续 12 步请求越界，离线复核首个目标，约束重试仍有 5.2 mm 残差，按规则拒绝。见 `logs/oldact.log`、`logs/newact.log` 和 `logs/diag01.log`。

冻结版脚本检查历史源码摘要，不能直接验收当前候选。独立校验使用 `inputs.py`，保留 `logs/legacy01.log`。首次全量转换曾触发 50 ms 单帧超时，离线批量改用独立的 1 s 预算，执行仍按一个控制周期判断。LeRobot 有时把单列开度读成一维，现同时验证两种形状和内容。相关失败见 `logs/legacy02.log`、`logs/act03.log`、`logs/actcli.log`。修复后复跑，未剔除出错示范。

### Phase 1 复核

H200 通过 99 项，跳过 21 项物理或规划测试。A100 通过全部 120 项，包含 82 项旧回归和 38 项新增测试。使用上一阶段的环境与原始输入。下列命令从仓库根目录运行，`PY` 为相应机器的 ManiSkill 解释器，仿真机先选可用的渲染设备。默认读取 Phase 0 的两组示范，亦可指定 `STARVLA_TEST_DEMOS="$E/lerobot"`。

```bash
E=playground/Checkpoints/experiments/maniskill_phase1_261228_2155
"$PY" -m pytest -q tests/test_maniskill_*.py
"$PY" -B "$E/verify.py"
# 在有 Vulkan 的仿真机上运行全套回归
STARVLA_TEST_PHYSICS=1 STARVLA_TEST_PLANNER=1 "$PY" -m pytest -qs tests/test_maniskill_*.py
```

`E/verify.py` 从日志重新计算 `verification.json`，不重启仿真。`E/evidence.sha256` 可校验归档内容。A100 全套测试报告 9,491 条警告，单独复查 Panda 末端组合时能复现 ManiSkill `base_agent.py` 调用 `np.isnan` 触发的 NumPy 2 兼容性警告，未修改上游依赖。脚本、结果摘要和实验输入留在共享盘，Git 只收录实现、测试、配置和文档。原始命令与失败日志在 `E/logs/`。这些命令记录了当时的临时工作树和唯一输出路径，重新运行请按[手册](../../../examples/simBenchmarks/ManiSkill/README.md#两种机械臂的动作表示)选择新目录。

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

历史种子 1501–1520 的两组 20/20 已核对 40 份逐回合记录、命令和日志，见 `provenance/history/`。历史配置的 `policy` 为 `pick`，命令显式指定了同一 ACT 权重。当前[策略加载](../../../starVLA/simulation/maniskill/collection.py)优先用显式权重，[入口](../../../examples/simBenchmarks/ManiSkill/run.py)将其标成 `act_checkpoint`。除该字段和回合数，解析后的配置值一致。首轮恢复脚本误查命名空间包的文件路径，在进入测试前退出。改查实际模块 `runtime.py` 后重跑，原始失败日志在 `logs/h200/`、`logs/a100/`。

### 后续怎么回归

- 每批先在候选代码上跑[回归测试](../maniskill-design.md#已有测试入口与验收记录)，另加能暴露当批问题的正常和异常用例。CPU 结果单列。改本体、动作、录制或渲染时，在仿真机重放两条 Panda 和两条 PiPER X 轨迹，按现有 [轨迹检查](../../../starVLA/simulation/maniskill/trajectory.py) 逐步核对动作和关节、末帧物体、任务结果和丢帧。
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
