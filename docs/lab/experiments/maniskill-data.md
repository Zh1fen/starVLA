# ManiSkill 示范、训练和静态任务

2026-12-31 · [研究导航](../README.md) · [技术债和验收清单](../maniskill-design.md) · [操作手册](../../../examples/simBenchmarks/ManiSkill/README.md)

本页对应 Phase 4。**PiPER X 已能从脚本示范训练出可用的 ACT，在默认桌面抓放测试中成功 10/10。** 这 10 个初态都离某条训练示范不到 5 mm。把方块初始分布向右移后，专家成功 10/10，ACT 降到 6/10。测试种子独立，空间覆盖仍有限。

## 任务和专家覆盖

表中「可训练」指在对应数据上实际做过参数更新。「闭环」指学习策略在仿真中执行动作。脚本成功和模型成功分列。同一任务换本体、物体、控制器或目标后，不能直接沿用原结论。

| 任务、本体、物体 | 已注册 | 能出图 | 控制器与解法 | 专家成功 | 可训练 | 学习策略闭环 |
| --- | --- | --- | --- | --- | --- | --- |
| StarVLA-PickPlace-v1，Panda 腕部相机版，托盘 | 是 | 是 | `pd_ee_delta_pose`，反馈抓放 | 强制偏抓后重试 1/1 | 旧 ACT，见[历史记录](maniskill-panda-act.md) | 旧权重步进、异步各 1/1 |
| PickCube-v1，Panda，官方方块 | 是 | 是 | `pd_joint_pos`，官方 MPLib | PLANNER_RESULT | 官方 RGB＋qpos，ACT 4 步 | 短测 50 步，0/1 |
| PushCube-v1，Panda，官方方块 | 是 | 是 | `pd_ee_delta_pose`，直线推块 | 2/2 | 未测 | 未测 |
| StarVLA-Tabletop-v1，Panda 腕部相机版 | 是 | 是 | `pd_ee_delta_pose`，推块、抬升、放置 | 40 mm 推、40 mm 抬、36 mm 放各 2/2 | 未测 | 未测 |
| StarVLA-Tabletop-v1，PiPER X | 是 | 是 | `pd_joint_pos`，竖直抓取、抬升、放置 | 40 mm 抬、36 mm 放各 2/2，40 mm 放 48/48 | 40 mm 放置，ACT 与 DiffusionPolicy | 见[学习策略验证](#学习策略验证) |

- [共用技能](../../../examples/simBenchmarks/ManiSkill/experts/skills.py)复用抓取几何、推块路径、放置与抬升阶段。Panda 通过末端反馈推进。PiPER X 用专用解析逆解和关节插值，保留末段停留。官方任务继续调用上游规划器。没有通用任意物体抓取器，PiPER X 推块也未验收。
- `skills01/matrix.json` 有 7 组共 14/14。36 mm 组把目标 X 移动 −10 mm，密度 500 kg/m³，摩擦 0.85，实际单个碰撞体，质量 23.328 g。40 mm 桌面组密度 600，摩擦 0.7，质量 38.4 g。对照均为原点居中、轴对齐实心方块，未来换网格需重新检查碰撞和抓点。
- 另一次 Panda 故障注入，首次抓取偏移 65 mm，下探卡住，原结果 0/1。修复下探停滞检测后，先张爪、竖直撤回，再重新接近，同种子 4100 在 225 步内成功。见 `skills01/recover/attempts.jsonl`、`skills02/matrix.json`。回归 PiPER X 两条旧示范，动作逐元素一致。
- `tele01/{stream,web}/` 用同一组已知动作分别走文件流和回环 HTTP，140/140 步一致。原始记录区分 `scripted`、`motionplanning`、`action_stream`、`teleop_web`、`teleop_viewer` 和 `policy`。通道不能证明操作者身份。**D08.2 留待真人操作**，后续单列操作者、回合总数、重置与放弃、成功率、首次查看及首次操作到结束的时间。原生桌面拖拽也没有实测。

## 采集与来源

[操作手册](../../../examples/simBenchmarks/ManiSkill/README.md#示范采集与回放)给出采集、回放、合并和转换命令。`--record` 保留原生录制，`--collect` 同时生成 LeRobot v3。原始 HDF5、任务配置、种子和控制频率随归档保存。失败或中断保留诊断，已有目标拒绝覆盖。未通过可复现性检查的回合不会计入示范。

[来源实现](../../../starVLA/simulation/data/provenance.py)用任务、种子、控制器和原生动作生成摘要。合并、截取和转换保留原始 `source_uid`、来源路径及原回合号。`action_uid` 标识当前控制器的动作，`export_uid` 校验导出的扁平动作。读取时不跟随清单中的历史路径。相同任务下按种子切分，防止同一初态的不同导出落到两侧。摘要不保证不同种子的初态足够远。

| 对照 | 实测结果 | 证据 |
| --- | --- | --- |
| PiPER X 在线与重放 | 2 回合共 722 行。动作、回合号、时间戳、控制步、相机步、帧号、本体步及来源一致。时延列不同。重放关节最大绝对偏差 8.36×10⁻⁵，末帧物体最大偏差 0.0172 mm | `native01/{online,live,replay,offline}/`、`logs/nativechk01.log` |
| 官方关节目标转 `pd_ee_delta_pos` | PickCube 第 12、13 回合均成功，时长分别保持 3.55、4.00 秒。末帧方块偏差 2.058、0.589 mm。关节列最大偏差 0.539、0.136，含不同单位，不能当作同轨迹 | `native01/control/replayed/sources.jsonl` |
| 数据污染 | 原来能接收的副本重复合并、失败轨迹、同源切分和跨回合窗口现已拒绝。中断、错误帧号与改动过的动作另有回归 | `logs/{archive00,archive01,leak00,leak01}.log` 和[数据测试](../../../tests/test_maniskill_data.py) |

新版 `meta/starvla.json` 记录 `data_version`、`observation_source` 和 `timing_origin`。在线观测为 `online`，事后重放为 `replay`，官方转换为 `official_replay`，后者只有 qpos 和 RGB，没有原始时延。只用在线实时运行日志分析部署时延。缺 TCP 的官方配方拒绝末端标签。早期导出没有完整字段时保留边界，缺本体描述的物理标签要从原始记录重新导出。

## 训练和闭环验证

实验归档根目录是 `playground/Checkpoints/experiments/phase4_261231_1331/`。数据集是 `playground/Datasets/phase4_261231_1331_piper/`，含 48 个 PiPER X 方块放置回合、17,328 行和双视角视频。原始采集、LeRobot 导出与原始审计均保留在归档目录。

| 项目 | 配置和结果 |
| --- | --- |
| 专家采集 | PiPER X，`pd_joint_pos`，50 Hz 控制、20 Hz 相机、500 Hz 物理，48/48 成功。 |
| 数据审计 | 17,328 行，关节最大误差 0.000316，动作反向次数 0。初始位置范围 X −17.29–17.01 mm、Y −95.41–−62.23 mm。 |
| ACT | 2,000 步，全参数训练。留出动作误差从 0.1604、0.1122、0.0840 降到 0.07962。周期权重筛选 4/4，另取 10 个种子 10/10。 |
| ACT 空间覆盖 | 10 个测试初态到最近训练初态的距离为 0.269–4.140 mm，中位数 2.557 mm。将 X 初态整体右移后，距离为 14.92–30.46 mm，中位数 22.66 mm，专家 10/10，ACT 6/10。 |
| ACT 异步 | 5 Hz 推理、额外 60 ms 延迟、混合等待，3 个种子 3/3。每回合记录 4 次过期相机、约 22 个控制超时和约 144 个物理超时。不能据此证明异步优于同步。 |
| DiffusionPolicy | 原 2,000 步全参数训练误差 0.2018，筛选 0/4。独立长训 8,000 步后误差降到 0.0229，3,000 步 3/4，4,000–8,000 步均 4/4，最终权重在 10 个未见种子上 10/10。 |
| 扩散诊断 | 原 2,000 步模型的 90 个留出窗口标签往返最大误差 3.35×10⁻⁸，但夹爪预测较差。长训模型静态步进 10/10。5 Hz 推理、60 ms 延迟的 3 回合异步对照为 1/3，控制超时和物理超时仍存在，不能据此声称异步更好。 |
| 续训 | ACT 与 DiffusionPolicy 都完成 2 步中断、恢复到 4 步和连续 4 步对照。参数、优化器、调度器、随机状态、数据游标和验证输出逐项一致。 |
| 并行采集 | 4 回合单进程和双进程均 4/4，重建场景后 HDF5、来源摘要和回放逐项一致。短测延续了 24 回合结果，双进程吞吐较单进程提高，显存按进程数增加。 |
| 数据读取 | 64 MiB 与 1,536 MiB 图像缓存都保持固定样本哈希一致。实际 H200 测量的进程峰值 RSS 为 742 与 1,918 MiB。小缓存随机读取较慢，不能把缓存采样速度当成训练吞吐。 |
| 官方转换 | 12 回合、890 帧 RGB，转换前后视频像素、PTS 和 Parquet 表格逐项一致。新版转换峰值 682 MiB，用时 6.54 秒。 |

ACT 的闭环结果适合做当前静态抓放基线。空间覆盖有限，右移后的 6/10 只能作为分布外退化证据。DiffusionPolicy 保留训练、续训、采样和接口验证结果，但在修复夹爪行为前不应与 ACT 做成功率排名。

## 运行时和并行边界

默认动作块由权重声明。当前 ACT 和 DiffusionPolicy 配方都是单步观测、24 步动作块、50 Hz 动作频率。控制、相机、物理和模型请求频率分开配置。`--parallel` 只用于内置脚本的步进采集，不能用于实时策略、规划专家或异步评测。显式并行时默认每回合重建场景，避免接触状态跨回合污染。

主环境版本记录在各归档的 `config.json`。本批主环境使用 Python 3.10.22、ManiSkill 3.0.1、SAPIEN 3.0.3、PyTorch 2.6.0、NumPy 2.2.6、LeRobot 0.4.3、PyArrow 25.0.1。MPLib 只在规划环境中加载，主环境配置的 `mplib_loaded` 为 `false`。所有 GPU 实测只使用 A100 卡 2，运行入口通过 `h200-shell` 检查共享挂载和显存。

## 证据索引

- 数据切分、视频缓存和归一化检查：`tests/test_maniskill_data.py`、`loader01/`、`video00/`、`video01/`、`profile01/`。
- 配置来源、入口保护和并行隔离：`tests/test_maniskill_config.py`、`par01/`、`par03/`、`par04/`、`contact02/`。
- 本体技能、失败恢复和遥操作接口：`tests/test_maniskill_skills.py`、`skills01/`、`skills02/`、`tele01/`。
- 原生记录、控制器转换和官方 RGB：`native01/`、`convert00/`、`convert02/`、`official_match01/`、`official_match02/`。
- ACT 和 DiffusionPolicy 的训练、断点恢复与闭环：`piper_train01/`、`piper_select02/`、`piper_hold01/`、`shift01/`、`dp02/`、`dptrain01/`、`dpselect01/`、`dpsample01/`。
- 归档文件的 Git 版本与任务脚本摘要见各 `logs/*.head`、`logs/*.sha256`。大权重只保留在实验目录，不进入 Git。

## 当前结论和未完成项

Phase 4 的自动验证已经覆盖数据、读取、配置、来源、并行、本体技能、训练、续训、官方转换和学习策略闭环。最终 A100 卡 2 GPU 回归为 330 passed、0 skipped，CPU 回归为 300 passed、30 skipped。真人遥操作效率和原生桌面 Viewer 操作按安排留待后测。DiffusionPolicy 还没有成功的 PiPER X 闭环，下一步应先检查夹爪标签的可学习性、动作块内夹爪损失权重和控制器解码，再重新训练小规模对照。

Phase 5 的动态目标、延迟扫描、RTC 和标准化评测协议没有提前实现。它们不属于本页的自动验收范围。


## 校验和与复现指针

本批实验脚本在启动时把当时的 Git 提交写入 `logs/*.head`，把仿真入口、模型实现、配置和 ManiSkill 测试写入同名 `logs/*.sha256`。优先使用 `phase4_261231_1331` 归档中的这些文件核对代码版本，不要只凭实验目录名判断结果。示范和权重不进入 Git，需在服务器上保留归档路径。

`bash
cd /opt/data/caoguangzhi/zhanyifeng/a100/training/zhanyifeng/projects/starVLA
cat playground/Checkpoints/experiments/phase4_261231_1331/logs/gpu01.head
sha256sum -c playground/Checkpoints/experiments/phase4_261231_1331/logs/gpu01.sha256
sha256sum playground/Checkpoints/experiments/phase4_261231_1331/piper_train01/model/best_loss.pt
sha256sum playground/Checkpoints/experiments/phase4_261231_1331/dptrain01/model/best_loss.pt
`

`piper01/raw`、`piper_train01`、`piper_hold01`、`dptrain01` 和 `dpselect01` 是本页主要结果的归档路径。`gpu01` 是最终 GPU 回归，退出码和最后日志以 `logs/gpu01.exit`、`logs/gpu01.log` 为准。
