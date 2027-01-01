# LingBot-VLA v2 6B · RoboTwin 2.0

[研究导航](../README.md) · [A100 挂载与环境](../infrastructure.md) · [转换与训练示例](../../../examples/simBenchmarks/Robotwin/train_files/lingbot_v2/README.md) · [评测入口](../../../examples/simBenchmarks/Robotwin/eval_files/lingbot_v2/)

模型注册为 [LingBotVLA2](../../../starVLA/model/framework/VLM4A/LingBotVLA2.py)。StarVLA 内部实现 Qwen3-VL、MoE 动作专家、流匹配、图像与关节处理。转换、微调和部署都无需外部 LingBot 代码库。仿真沿用 RoboTwin 2.0 的专家筛选、步数上限和成功判定。

## SYSU A100 单终端评测

新终端或 tmux 窗格先执行 `~/.local/bin/h200-shell`。确认 `df -h "$H200_ROOT"` 的源为 `h200-storage:/data`，检查显存和端口。转换后的官方 50K 已就位，使用物理卡 2 时执行

```bash
source "$H200_ROOT/zhanyifeng/.venvs/activate-robotwin.sh" &&
cd "$STARVLA_DIR" &&
GPU=2 PORT=18352 bash examples/simBenchmarks/Robotwin/eval_files/lingbot_v2/run_eval.sh \
    --task click_bell --config demo_clean --episodes 1
```

- 启动器用 `.venvs/starVLA` 运行模型服务，用 `.venvs/robotwin` 运行仿真。退出时会关闭本次服务。首次加载要从 H200 读取约 25.5 GB。
- 默认权重为 `playground/Checkpoints/lingbot_v2_robotwin_starvla/checkpoints/model.safetensors`。评测微调结果时，在启动命令前加 `CHECKPOINT=playground/Checkpoints/<run_id>/final_model/pytorch_model.pt`。保留转换目录中的处理器、架构和统计文件。
- `--task all` 覆盖 50 项，`--episodes` 是每项有效回合数。随机场景用 `--config demo_randomized`。默认录像，`--no-video` 关闭。默认 `--instruction-type unseen --seed 0` 从候选种子 100000 开始。复查时以日志中的实际指令为准。
- 输出在 `playground/Checkpoints/lingbot_v2_robotwin_starvla/eval_<日期>_<时间>_<PID>/`，含 `server.log`、`eval.log` 和每项的 `<task>/result.json`、`<task>/episode0.mp4` 等。核对 JSON 中的 `server.framework` 和 `server.checkpoint` 可确认实际加载的策略。

### 物体接触稳定性与官方对照

本入口现默认使用 `--physics stable_v2`。复现 12 月 24 日的 Randomized 或此前的接触修复复测时传 `--physics stable`。本地复查原始评测或同官方协议对比时，显式传 `--physics official`。原始运行 `eval_clean10_gpu2_20261221_1432` 使用未修改的物理设置，Clean 共 454/500。各设置的完整评测结果应分开报告，不能将补跑的成功回合替换进旧结果。

第一版 `stable` 只在下表 5 项中对指定碗、篮子和入篮物体设置 PhysX 的 `max_depenetration_velocity` 上限 0.5 m/s。该参数限制求解器纠正穿透时引入的分离速度，物体仍可自由运动、滑落或被碰出容器。保持原有质量、惯量、时间步、机器人控制、步数预算与成功判据。专家筛选与策略执行共用同一设置，因此入选种子可能变化。比较时核对日志中的实际场景种子与指令。每项的 `result.json` 记录 `physics.requested` 与 `physics.effective`，其余任务保持 `official`。

**CPU 回归。** 在已激活的 RoboTwin 环境中执行以下命令。去掉 `--sweep` 只测每项一个固定案例。

```bash
cd "$STARVLA_DIR"
CUDA_VISIBLE_DEVICES="" python tests/check_robotwin_contacts.py --root "$ROBOTWIN_PATH" --sweep
```

用实际碰撞网格做无机械臂的落体对照。SAPIEN 3.0.0b1，250 Hz，每组保持初始姿态相同，统计任一动态物体线速度超过 3 m/s 的场景数。这个阈值只用于低高度落体诊断，不参与评测判分。饮料罐第 0 组在原设置下曾在一个物理步内从 0.48 m/s 升至 46.37 m/s，接触点报告约 10.6 cm 穿透。单独按质量缩放惯量仍有尖峰，因此第一版保留原有惯量。

| 任务 | 原设置 | 稳定设置 | 最高速度变化（m/s） |
| --- | ---: | ---: | ---: |
| `place_can_basket` | 13/60 | 0/60 | 46.37 → 2.07 |
| `place_object_basket`（玩具车） | 7/60 | 0/60 | 17.25 → 1.61 |
| `place_bread_basket` | 9/100 | 0/100 | 25.89 → 1.57 |
| `stack_bowls_three` | 6/100 | 0/100 | 6.96 → 1.14 |
| `stack_bowls_two` | 0/100 | 0/100 | 2.04 → 1.10 |

H200 上完成 420 组配对 CPU 测试。A100 的 RoboTwin 环境用 CPU 复核了 5 组固定案例。记录在 `$STARVLA_WORK/cache/robotwin/contact_fix_1432/`。落体用的种子独立于评测种子。双碗沿用相同资产的防护，落体测试未复现原视频中的双碗翻飞。

### 2026-12-23 失败案例闭环复测

A100 物理卡 0，LingBot-VLA v2 50K。选取旧 Clean 评测中上述 5 项的全部 11 个失败回合。每个回合先跑稳定设置，再跑官方设置，共 22 次。使用旧日志中的场景种子、unseen 指令和原步数上限，沿用先前已通过专家筛选的样本，不重新筛选。模型服务从种子 42 按历史动作块数重建采样偏移。本次两组共同执行的动作块已逐段核对噪声摘要。旧运行未保存噪声，无法验证与旧运行逐项一致。闭环输入和动作会随物理状态变化。

| 样本 | 官方复测 | 稳定设置 |
| --- | ---: | ---: |
| 旧录像出现突发位移 | 5/7 | 7/7 |
| 其余失败 | 1/4 | 1/4 |
| 合计 | 6/11 | 8/11 |

仅稳定设置成功的有饮料罐 1、9 号和玩具车 4 号。饮料罐 9 号及玩具车 4 号在官方组物体速度峰值分别为 10.60 和 28.58 m/s，稳定组为 0.75 和 1.15 m/s。只有官方组成功的是三碗 6 号，稳定组第三只碗从桌边掉落。两组都成功 5 次、都失败 2 次。样本来自历史失败，每组只复测一次，结论仅适用于这些案例。原始 454/500 保持不变。

产物位于 `playground/Checkpoints/lingbot_v2_robotwin_starvla/contact_pair_20261223_141406/`。打开 `comparison.html` 查看旧录像和两个复测版本。逐回合记录见 `paired_results.csv`，动作与物体位置、速度见 `<任务>/episode<编号>/<模式>/trajectory.npz`。复测脚本保存在 `$STARVLA_WORK/cache/robotwin/contact_pair_20261223_141406/`。

### 2026-12-26 两组失败回合复查与第二版物理设置

复查范围为 Randomized 的 57 个失败回合，以及 Clean 原始 46 个失败回合中扣除上次复测转成功的 8 个后剩下的 38 个。后者有 3 个用上次 `stable` 复测仍失败的录像。对照逐回合日志、录像抽帧和帧间变化，重点回看了抓取、释放和跌落附近的连续帧。旧日志没有完整的逐步关节、接触和动作记录。

| 历史评测 | 记录 |
| --- | --- |
| Clean，`official` | 454/500。原失败中有 8 个在 `stable` 复测成功，替换后为 462/500（92.4%），仅作失败复测合并统计 |
| Randomized，`stable` | `eval_randomized10_stable_gpu2_20261224_020049`，443/500（88.6%） |
| `stable_v2` | 尚未进行闭环策略评测，无新成绩 |

**修复内容**

- `move_stapler_pad` 和 `place_fan` 直接向场景添加垫片，绕过了 RoboTwin 的桌高偏移，任务还在垫片落稳前缓存了目标高度。现在在创建物体后、加入杂物前，对原本在 0.741 米高度创建的垫片及其目标同步施加桌高偏移。按随机场景中的 4 个失败种子单独重建桌面和物体，落稳后缓存高度误差从 7.07–25.30 毫米降至约 0.08–0.50 毫米。订书机的目标用于专家规划，判分读取实际垫片位置。风扇的目标用于规划和判分，判分容差不变。专家筛选结果可能改变。
- RoboTwin 的 `Actor.set_mass` 改写质量后仍可能保留原碰撞网格的主惯量。对 [INERTIA_ASSETS](../../../examples/simBenchmarks/Robotwin/eval_files/lingbot_v2/eval_robotwin.py) 列出的 13 项任务中的指定动态凸网格，按质心到最远顶点的距离 R 检查主惯量。只有超过质量乘 R² 的几何上界（留 0.1% 数值余量）才尝试校正。按各凸块体积与密度重建原始质量，等比例缩放主惯量，保留质量、质心、碰撞形状、摩擦和抓取控制。未改机器人、关节物体和随机杂物。原有 5 项接触保护继续生效。
- 每个任务的 `result.json` 内，`physics.effective` 标识该任务使用的配置。`inertia_corrections` 按物体名累计实际校正的刚体数，`pad_corrections` 累计移动垫片的次数。计数包括专家筛选、未入选场景和策略重置，不能按成功回合数解释。

**证据和限制**

- Randomized 的 5 个饮料罐失败回合在抓取或搬运阶段已经失去稳定夹持。Clean 的第 0 个罐子复测轨迹显示先滚到桌边再落地。不能仅凭离开画面或落地前的速度峰值判定求解器异常。闹钟与铃铛共 17 个失败回合，CPU 射线检查所用 4 个模型的顶部中心相对标注点高度差均小于 30 毫米。录像不能确定接触位置和夹爪闭合是否同时满足，保留原判据。
- 同一批 420 组落体的三种设置分别有 35、0、0 组超过 3 m/s（依次为 `official`、`stable`、`stable_v2`）。新版的饮料罐落体最高速度为 2.60 m/s，第一版为 2.07 m/s。该项验证仅说明新版仍通过既有阈值检查。
- H200 用 CPU 检查了 46 个失败种子的局部物体场景和 1 个双碗对照，去掉渲染和机器人，保留任务物体的碰撞网格。另用 Aloha 双臂模型和 TOPP 回放 Clean 饮料罐复测第 0、3 回合的前 170 条已录动作。接触后即使旧模式也与历史轨迹有差异，不作闭环成绩使用。A100 上只跑了 CPU 快检。
- 复查脚本、各组统计和可筛选的 `robotwin-failure-review.html` 存在 SYSU 的 `$STARVLA_WORK/cache/robotwin/failure_review_20261225/`。复测请创建独立输出目录，保留配置、实际种子与指令，按完整评测分别报告。

## 从通用 Base 开始训练

[权重转换与新增机器人](../../../examples/modelExtensions/LingBotVLA2/README.md) 说明了如何通过同一脚本的 `--release base` 和 `--release robotwin` 选择权重。训练默认读 `playground/Checkpoints/lingbot_v2_6b_base_starvla/checkpoints/model.safetensors`。Base 的 6 个分片映射到 1,708 个张量，转换保留原精度。相机顺序、状态和动作槽位以及归一化边界由 [robotwin.json](../../../examples/simBenchmarks/Robotwin/train_files/lingbot_v2/robotwin.json) 提供。评测脚本默认读已针对 RoboTwin 微调的 50K，测自己的权重需显式指定 `CHECKPOINT`。

当前[训练配方](../../../examples/simBenchmarks/Robotwin/train_files/lingbot_v2/README.md)通过 `lerobot_datasets` 读取 StarVLA 发布的 LeRobot 数据。SYSU 已准备 Clean 的 50 个任务，共 2,500 条示范。默认单任务使用 `playground/Datasets/RoboTwin/Clean/click_bell/`，含 50 条示范、3,855 个可采样时刻。全套 Clean 使用 `--datasets.vla_data.data_mix lingbot_robotwin_clean`。

此前使用 `aloha-agilex_clean_50` 的 HDF5 实验保留为历史记录。按关节序列匹配后，按铃任务的 50 条轨迹与 LeRobot 版的状态和动作一致，两版回合编号不同。新入口已在 H200 上用 CPU 验证 6B Base 单样本前向和反向，未更新权重。

示例用三路 RGB、语言和关节状态预测后续 50 步绝对关节指令，掩掉末尾填充。默认开启全部策略参数训练、BF16 和激活重算。三个教师网络仅产生监督信号。训练目标为流匹配、当前和未来深度、视频、负载均衡和路由器 z 损失之和。日志中的 `align/*` 只用于诊断。

### 单卡检查

在 A100 的 `h200-shell` 核对挂载、GPU 占用和授权卡号。下面的命令只读一条示范并进行前向、反向，不更新权重、不启动仿真。不传 `--checkpoint` 时按配方读取 Base。

```bash
source "$H200_ROOT/zhanyifeng/.venvs/activate-starvla.sh"
cd "$STARVLA_DIR"
CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)" \
  PYTHONPATH=. python tests/check_lingbot_batch.py --memory-fraction 0.368 \
  --checkpoint playground/Checkpoints/debug/lingbot_v2/lingbot_v2_base_cpu_20261221_2119/final_model/pytorch_model.pt
```

### 训练入口调整与验证范围

2026-12-22，训练已统一到 StarVLA 的 `VLATrainer`，由 Accelerate 管理分布式封装、累积、反向、裁剪和完整状态。Muon 和数据游标作为扩展保留。示例 YAML 与启动脚本沿用原路径。详见[训练与续训](../workflows/training.md)。

- CPU 小模型单进程与双进程 DDP 均通过默认权重导出、AdamW 和 Muon 的断点对照，覆盖梯度累积、跨轮采样与数据加载子进程。另用真实 `click_bell` 样本和线性层跨进程重启，三步的损失、动作 MSE、学习率、数据进度和最终参数与连续运行一致。
- 用新入口在 CPU 只读加载下文 6B 的旧第 1 步断点，恢复 1,708 个模型张量、1,672 份优化器状态、5e-6 学习率和下一批数据。未执行新一轮 6B 权重更新。此前的单卡反向和双卡初始化记录均早于本次调整。

### 双卡短训与恢复（待验证）

旧实现只验证到双卡加载和分布式初始化，在第 0 步停止。新的 Accelerate FSDP 路径尚未在 GPU 上验证。下例用物理卡 2 和 0，先停在第 1 步。等第一个命令正常退出后，用相同 `RUN_ID` 和总步数重启到第 2 步。

```bash
source "$H200_ROOT/zhanyifeng/.venvs/activate-starvla.sh"
cd "$STARVLA_DIR"
export RUN_ID=lingbot_v2_check_$(date +%Y%m%d_%H%M%S)
script=examples/simBenchmarks/Robotwin/train_files/lingbot_v2/run_train.sh
args=(--run_root_dir playground/Checkpoints/debug/lingbot_v2 --trainer.strategy fsdp_cpu --framework.teacher_cpu true --trainer.max_train_steps 2 --trainer.num_warmup_steps 0)
GPU=2,0 bash "$script" "${args[@]}" --trainer.stop_after_steps 1 &&
GPU=2,0 bash "$script" "${args[@]}" --trainer.is_resume true
```

参数分片和优化器状态卸载到 CPU，使用 AdamW。用 `nvidia-smi` 核对脚本打印的物理卡号和 UUID，日志中的 CUDA 设备编号是进程内编号。按原配方正式训练时去掉测试用的 `--run_root_dir`、步数、预热和停止参数。其他训练模式和输出结构见[训练示例](../../../examples/simBenchmarks/Robotwin/train_files/lingbot_v2/README.md)。

## 2026-12-22 模块重构对照

在 H200 主机上仅使用 CPU，分别加载改动前后的源码副本。每次固定 PyTorch 种子 42 和同一份动作噪声，取 `click_bell` 第 0 条样本，Base 的时间步固定为 0.5。两次都用 BF16 自动混合精度。对照结果如下。

- Base 和 RoboTwin 50K 各严格加载 1,708 个张量，键名、顺序、形状与类型一致。使用统一的转换入口从两个官方版本重新转换，架构配置和每个张量都与现有产物相同。
- Base 训练模式下关闭梯度计算，六项损失、总损失、对齐指标和四组在线教师特征逐元素一致，总损失为 0.36877227。50K 推理不加载教师，归一化动作的 1 × 50 × 14 个值完全一致。
- 13 项离线单元测试通过，覆盖对齐头反传、条件归一化、DINOv2 共享层、机器人描述优先级及旧版转换产物。此次未做 6B 参数更新，也没有重启 A100 上的仿真。之前的 GPU 记录对应重构前的实现。
- 脚本和日志保存在 `$STARVLA_WORK/cache/robotwin/decouple_1222_1606/`，包括 `probe.py`、`old.log`、`new.log`、`converter_test.py`、`converted.log` 和 `unit.log`。

## Base 短测记录

2026-12-21，以下运行目录已归档到 `playground/Checkpoints/debug/lingbot_v2/`。短测用于检查梯度、保存和恢复。两步损失不能说明收敛或任务成功率。

- A100 物理卡 2 对 CPU 续训导出的 6B 权重执行单样本检查。严格加载，全部 6,375,906,359 个参数允许求梯度。取 `click_bell` 数据第 0 条，三个教师运行在 CPU，总损失 0.34371707，其中流匹配 0.31485882。六项求和通过，视觉、语言、动作、MoE、辅助头的梯度范数均有限且非零。PyTorch 已分配显存峰值 23.79 GiB，不含优化器状态。没有更新参数。原始记录在 `$STARVLA_WORK/cache/robotwin/probe2.log`。
- H200 主机仅用 CPU 跑了 6B 全参数 AdamW。中断续训 `lingbot_v2_base_cpu_20261221_2119` 和连续训练 `lingbot_v2_base_cpu_reference_20261221_2119` 的两步损失都是 0.33253327、0.36009631。重新启动恢复了 1,672 份优化器状态，第二步学习率为 5e-6。最终 1,708 个张量逐项相同，视觉、语言、动作专家、MoE、辅助头均有更新。重载后预测得到有限的 1×50×14 动作。早期调试运行曾漏载深度教师投影，复查请使用这里列出的运行。
- CPU 的 `lingbot_v2_muon_cpu_20261221_2127` 使用 Muon 与 AdamW 混合更新一步，损失 0.33253327，训练批次归一化动作 MSE 为 0.462605。两进程 CPU DDP 用小模型分别验证 AdamW 和 Muon，含梯度累积、跨轮取数和中断后恢复。
- 用 `OMP_NUM_THREADS=6 python tests/check_lingbot_run.py playground/Checkpoints/debug/lingbot_v2/<run_id>` 检查完整微调后的张量、各分支更新和损失求和。追加 `--reference playground/Checkpoints/debug/lingbot_v2/<连续训练的运行目录>` 逐项检查同条件确定性重启结果。

## 官方 RoboTwin 50K 历史联调

2026-12-21 在 StarVLA `zhanyifeng/dev` 的 `1b4739f` 加本次工作区改动上验证，使用 A100 物理卡 2。

- 官方 50K 的 6 个分片映射为 1,708 个张量。转换逐张量检查值和数据类型，严格加载成功。模型服务运行时仅加载本仓库及 StarVLA 环境中的通用依赖。
- 保留官方配置中的 `vlm_causal: true`。固定同一观测、BF16 噪声和时间 0.5，预处理、动作标签、掩码和流匹配损失与官方一致。10 次去噪后 50×14 物理动作的平均绝对误差约 0.00098，最大约 0.01017。官方两次同噪声推理的最大差异约 0.0096。对照仅覆盖这一条样本。
- `click_bell` 单步微调读取 50 条示范，共 3,855 个可采样时刻。损失 0.011383。保存于 `playground/Checkpoints/debug/lingbot_v2/lingbot_v2_robotwin_20261221_104339_247684/final_model/pytorch_model.pt`，经 StarVLA 严格重载。1,708 个张量均为有限值，837 个张量发生变化，冻结 VLM 保持一致。早期调试目录 `lingbot_v2_robotwin_20261221_103238_219430` 使用了错误的非因果掩码，不用于评测。
- 用转换后的官方 50K 评测 `click_bell / demo_clean`，场景种子 100000，未见指令 “Find the bell with raised round top and click its top center.”。第 56 / 400 步成功，单回合 1/1。已解码核对 57 帧录像，结果与日志见 `playground/Checkpoints/lingbot_v2_robotwin_starvla/eval_20261221_105011_264750/`。只验证了这一个回合。

早期外部服务对照位于 `playground/Checkpoints/debug/lingbot_v2/lingbot_v2_robotwin/eval_20261221_095454_130663/`。该次试跑仅用于检查仿真环境。原生结果单独记录。

## 版本与资源

以下路径相对 `$STARVLA_WORK`。代码和资源共享在 H200，本页的仿真依赖和渲染仅在 A100 验证。

| 资源 | 版本和位置 |
| --- | --- |
| [LingBot-VLA v2](https://github.com/Robbyant/lingbot-vla-v2/tree/951475ae1b1d87553e7dc47c97b53a3d695c0d13) | 源码移植参考，RoboTwin 统计随仓库保存为 `robotwin_stats.json` |
| [通用 Base](https://huggingface.co/robbyant/lingbot-vla-v2-6b/tree/11c703bf6a5c1f45b3b69168482da11fdbba53d7) | `weights/lingbot-vla-v2-6b` 含深度和视频教师，另有 [MoGe](https://huggingface.co/microsoft/moge-2-vitb-normal) 存于 `weights/moge-2-vitb-normal` |
| [RoboTwin 50K](https://huggingface.co/robbyant/lingbot-vla-v2-6b-robotwin/tree/0451855729ec904f970600e0aec8b84661423afe) | `weights/lingbot-vla-v2-6b-robotwin`，Base、MoGe 和 RoboTwin 50K 的原始权重均从 `playground/Pretrained_models/` 下的同名链接访问。保留顶层 `lingbotvla_cli.yaml` 与 `checkpoints/global_step_50000/hf_ckpt` 的相对位置 |
| [Qwen3-VL 处理器](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17) | `weights/Qwen3-VL-4B-Instruct-processor`，只使用配置与分词器文件 |
| [RoboTwin stable_2.0](https://github.com/RoboTwin-Platform/RoboTwin/tree/13c3c47ff4312dd62484bcd51be034af55c062d1) | `projects/RoboTwin`，由原生脚本在 A100 生成机器人的 cuRobo 绝对路径。换挂载点需在该目录重新运行 `python script/update_embodiment_config_path.py` |
| [仿真资源](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/3dc3b798668feb99ac61cc9086d84cbcc3d79186) | `datasets/RoboTwin2-assets`，`projects/RoboTwin/assets` 下有机器人、物体和背景纹理链接。评测无需演示轨迹 |

仿真端用 uv 独立安装，Python 3.10.22、PyTorch 2.6.0+cu124、SAPIEN 3.0.0b1、MPLib 0.2.1、cuRobo 0.7.8、PyTorch3D 0.7.9。按 RoboTwin 安装脚本调整了环境内的 URDF 编码和 MPLib 规划条件。系统 FFmpeg 缺少动态库，环境的 `bin/ffmpeg` 链接到 imageio-ffmpeg 的静态程序。依赖清单、编译记录和 A100 扩展 wheel 保存在 `cache/robotwin/`。
