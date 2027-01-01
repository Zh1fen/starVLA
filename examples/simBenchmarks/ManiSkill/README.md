# ManiSkill 任务接入与实时仿真

从 StarVLA 仓库根目录运行。采集入口见[示范采集与回放](#示范采集与回放)，新任务可先试[网页遥操作](#网页与设备遥操作)。默认任务使用 Panda 腕部相机版，将红色方块放入带挡边的绿色托盘。成功要求方块中心位于托盘内侧、落到盘底、速度低且已松爪。场景使用 CPU PhysX 和独立进程中的 Vulkan 双相机。训练和推理支持 StarVLA 的 ACT 和 DiffusionPolicy。已有模型的异步对照见[复现成对评测](#复现成对评测)。

## 代码导航

| 要做的事 | 从哪里开始 |
| --- | --- |
| 运行、回放或采集 | [run.py](run.py)、[参数校验](configs/cli.py) 和 [任务配置](configs/) |
| 录制、重放或转换示范 | [采集流程](../../../starVLA/simulation/maniskill/collection.py)、[轨迹合并与官方回放](../../../starVLA/simulation/maniskill/trajectory.py)、[LeRobot 输出](../../../starVLA/simulation/recorder.py) |
| 官方规划与人工演示 | [规划器](experts/official.py)、[遥操作](experts/teleop.py)、[网页控件](gallery/teleop.html) |
| 训练 ACT 或 DiffusionPolicy | [训练入口](train.py)、[ACT 配方](configs/act.yaml)、[扩散配方](configs/diffusion.yaml)、[示范读取](../../../starVLA/simulation/data/dataset.py)、[模型约定](../../../starVLA/simulation/policy/models.py) |
| 添加任务或物体 | [抓放环境](tasks/pick_place.py)、[可配置桌面](tasks/tabletop.py) |
| 添加本体 | [PiPER X](robots/piper_x.py) 和 [桌面适配注册](tasks/__init__.py) |
| 本体与动作 | [本体描述](../../../starVLA/simulation/robot/embodiment.py)、[离线运动学](../../../starVLA/simulation/robot/kinematics.py)、[动作转换](../../../starVLA/simulation/robot/action.py) |
| 修改专家策略 | [共用技能](experts/skills.py)、[Panda](experts/panda.py)、[PiPER X](experts/piper_x.py) |
| 转换本体或调用规划器 | [资产转换](tools/prepare_piper_x.py)、[MPLib 规划](tools/plan.py) |
| 修改公共执行接口 | [环境协议和控制结果](../../../starVLA/simulation/environment.py)、[闭环执行器](../../../starVLA/simulation/evaluator.py) |
| 修改实时调度或渲染 | [时钟与推理线程](../../../starVLA/simulation/runtime.py)、[请求调度](../../../starVLA/simulation/scheduling.py)、[动作缓冲与延迟](../../../starVLA/simulation/execution/)、[时序统计](../../../starVLA/simulation/timing.py)、[进程与帧管理](../../../starVLA/simulation/renderer.py)、[场景快照与相机](../../../starVLA/simulation/maniskill/rendering.py) |
| 成对评测和离线复算 | [对照条件](configs/benchmark.yaml)、[协议与指标](../../../starVLA/simulation/evaluation/)、[事件审计](../../../starVLA/simulation/evaluation/audit.py) |
| 修改策略加载或评测 | [策略权重适配](../../../starVLA/simulation/policy/checkpoint.py)、[旧 Panda 实验](../../../starVLA/simulation/policy/legacy.py) |

[ManiSkill 后端](../../../starVLA/simulation/maniskill/)负责[插件注册](../../../starVLA/simulation/maniskill/registry.py)、[原生控制与物理回调](../../../starVLA/simulation/maniskill/environment.py)、原生轨迹和 RGB 渲染。公共执行器只使用环境接口。每个回合由采集或筛选入口重置主场景一次，按需恢复轨迹初态，再构建控制器。每次控制调用只下发一次原生动作，后端逐物理子步驱动时钟。录制时由原生录制器负责关闭底层环境。

内置 YAML 统一放在 `configs/`。两个入口的 `--config` 仍识别原示例目录下的旧路径，用户自己的同名文件优先。导出的场景 YAML 可放在任意位置。

Python 脚本可从 `examples.simBenchmarks.ManiSkill.tasks` 导入 `make` 取得原生环境。配置解析后调用 `ms.configure(raw, cfg)`，再用 `ms.Environment(raw, cfg)` 适配公共接口。单回合执行用 `starVLA.simulation.evaluator.run_episode`，批量运行用 `starVLA.simulation.maniskill.collection.run_series`，原生轨迹用 `starVLA.simulation.maniskill.trajectory`，权重加载用 `starVLA.simulation.policy.load_policy`。

验证记录见 [仿真回归与时序对照](../../../docs/lab/experiments/maniskill-simulation.md)、[数据与训练对照](../../../docs/lab/experiments/maniskill-data.md) 和 [Panda ACT 实验](../../../docs/lab/experiments/maniskill-panda-act.md)。

## 仿真展厅

在本地浏览器打开 [仿真展厅](gallery/index.html)，可搜索场景、机器人与物体，点击图片放大，用左右方向键切换视角。复制网页时保留完整的 `gallery/` 目录，浏览无需启动仿真器。

打开「任务编辑」可以查看注册表、切换机器人、拖动桌面物体与目标、配置随机范围并导出 `scene.yaml`。网页只编辑布局，物理交互在仿真机运行。展厅还收录了 ManiSkill 内置示例，以及用 RoboTwin 外观模型搭建的书桌、餐桌和工具台。三组布景仅供视觉预览，未配置任务判定。图片为 ManiSkill 3.0.1 和 SAPIEN 的离线渲染，分辨率为 1800 × 1200。

新增展品时，将渲染图放到 `gallery/images/`，在 `gallery/catalog.js` 中按同类条目登记来源和视角。保留原模型的标识，方便回查。

## 准备环境

仿真机需要可用的 NVIDIA Vulkan 驱动和 CUDA。无需桌面显示服务。以下命令用于新机器，已有环境直接使用其 Python。环境根目录由使用者指定。

```bash
export ENV_ROOT="$HOME/.venvs"
uv venv --python 3.10 "$ENV_ROOT/maniskill"
uv pip install --python "$ENV_ROOT/maniskill/bin/python" -r examples/simBenchmarks/ManiSkill/requirements.txt
export PY="$ENV_ROOT/maniskill/bin/python"
```

使用官方运动规划、官方桌面交互或 Panda 关节规划时创建以下独立环境。MPLib 0.1.1 的规划器在 NumPy 2 下会崩溃，LeRobot 0.4.3 的依赖需要 NumPy 2。规划进程使用相邻的 `maniskill-planner`，也可用 `MANISKILL_PLANNER_PYTHON` 指向其他兼容解释器。

```bash
uv venv --python 3.10 "$ENV_ROOT/maniskill-planner"
uv pip install --python "$ENV_ROOT/maniskill-planner/bin/python" numpy==1.26.4 mplib==0.1.1
```

## PiPER X 桌面抓放

[piper_x.yaml](configs/piper_x.yaml) 使用 AgileX 的 PiPER X 六轴本体和 AGX 双指夹爪。SYSU 共享目录已准备好资产。换到新机器后，在仓库根目录执行一次下面的命令。转换器会验证官方提交，展开夹爪结构，将 URDF、网格和许可证保存在 `playground/Datasets/piper_x/680fa925/`。之后无需 ROS 或外部仓库即可运行。

```bash
SRC=playground/Datasets/agx_arm_urdf_680fa925
git clone --filter=blob:none --no-checkout https://github.com/agilexrobotics/agx_arm_urdf.git "$SRC"
git -C "$SRC" checkout --detach 680fa925cd00db7e2628563d2edc5540963045de
"$PY" examples/simBenchmarks/ManiSkill/tools/prepare_piper_x.py "$SRC"
```

从展厅「PiPER X 定点放置」进入任务编辑，可以调整初始位置、目标和随机范围。先检查脚本示范，再运行带 40 ms 额外推理延迟的异步测试。用网页导出的文件时，将 `CFG` 改为它的路径。

```bash
M=examples.simBenchmarks.ManiSkill
CFG=examples/simBenchmarks/ManiSkill/configs/piper_x.yaml
"$PY" -m "$M.run" --config "$CFG" --seed 17
"$PY" -m "$M.run" --config "$CFG" --mode realtime_async --delay-ms 40 --seed 23
```

[本体实现](robots/piper_x.py) 提供关节位置、关节增量、末端位姿增量三种控制。默认动作是六个关节角（弧度）和一个归一化的夹爪指令（−1 合拢，+1 张开），双指反向联动。状态由八个关节位置和末端位姿组成，共 15 维。前视和腕部相机提供 RGB。腕部相机外参、夹爪摩擦和控制增益为仿真设定，未经真机标定。

[PickExpert](experts/piper_x.py) 只在重置后读取初始物体和目标位置，按竖直下抓解析逆解生成关节目标，执行中依靠物理接触搬运物体。适用于 `pd_joint_pos` 和原点居中、轴对齐、边长 36–40 mm 的方块，支持放置和抬升。切换到其他物件或推块时，需要另配策略。没有避障规划，布局超出工作空间会报错。采集与评测见[PiPER X 学习策略](#piper-x-学习策略)。

## 配置来源与运行记录

`"$PY" -m examples.simBenchmarks.ManiSkill.run --help` 按检查、采集、合并回放、评测、时钟和遥操作分组。运行目录和训练数据目录分别指定，使用新路径。检查只输出 JSON，不能和采集合用。

| 字段 | 取值规则 |
| --- | --- |
| 场景、时钟与控制器 | 默认值来自 `configs/panda.yaml`。其他任务按注册表和原生控制频率设默认值。任务 YAML 覆盖默认值，显式命令行参数再覆盖 YAML。单改控制频率时换算步数，保证任务预算时长，显式步数优先。 |
| 训练权重 | 模型决定动作块长度、动作采样频率、图像顺序、状态和解码规则，显式不一致会报错。命令行选择模型可替换配方的脚本专家，同时显式给出模型和专家参数会报错。 |
| 轨迹 | 种子、控制器、动作、步数和物理配置随原始回合。只允许截取回合、调整视角和输出等操作。控制器转换使用 `--target-control`。 |
| 运行时 | `config.json` 的 `config_sources` 记录生效来源，`config_overrides` 保留被命令行替换的配方值。`timing_sources` 细分模型、策略、轨迹、环境和按时长换算的字段。筛选的顶层配置由首个实际加载的权重补全模型名和时钟。每个候选目录单独记录权重文件。 |
| 整回合专家 | 专家自行推进仿真。YAML 和命令行都不得给这类专家设置动作块、调度器、刷新或推理频率。显式指定模式时用 `step`，延迟为 0。 |
| 依赖 | `runtime_versions` 区分主进程和独立规划进程的解释器、软件包、图形会话和 Vulkan 入口。安装了 MPLib 不代表加载过该模块。已识别的单臂本体在 `robot_spec.robot.urdf_sha256` 保存 URDF 摘要。 |

## 选择任务和本体

以下命令从仓库根目录执行。无需在配置文件中改 Python 路径，`PY` 指向已安装依赖的解释器。省略配置时使用 [panda.yaml](configs/panda.yaml)。原生任务保留 ManiSkill 指定的默认机器人和控制器，默认用保持动作做预览。注册表中有记录不代表已经下载资产或提供专家策略。

```bash
M=examples.simBenchmarks.ManiSkill
E=examples/simBenchmarks/ManiSkill
"$PY" -m "$M.run" --list
"$PY" -m "$M.run" --env-id PickCubeSO100-v1 --inspect
"$PY" -m "$M.run" --env-id TwoRobotStackCube-v1 --mode realtime_async --steps 40
"$PY" -m "$M.run" --config "$E/configs/push.yaml" --episodes 2
"$PY" -m "$M.run" --config "$E/configs/tabletop.yaml"
"$PY" -m "$M.run" --config scene.yaml
```

`--inspect` 在仿真机创建环境，输出机器人标识、控制器、相机、动作及状态字段。多臂可指定 `--robot panda_wristcam,panda_wristcam`。部分环境固定机器人，优先沿用默认组合。针对桌面控制的运行器使用单个 CPU PhysX 环境和独立的 Vulkan 渲染进程，原生任务默认物理 100 Hz、控制 20 Hz、相机 20 Hz。默认步数取自注册表。`steps` 是运行预算，原生时限由环境独立判定。默认 `stop_on_done: true` 会在任务终止、达到原生时限或耗尽预算时停止。增大 `steps` 不会延长原生时限。脚本示范的时间预算由 YAML 单独指定，不能当作官方评测成绩。没有成功判定的环境只用于预览。

| 希望修改的内容 | 做法 |
| --- | --- |
| 任务与本体 | 用 `env_id`、`robot`、`control`。额外构造参数放在 `env_kwargs`，例如 `SceneManipulation-v1` 可指定 `scene_builder_cls` |
| 视角 | 默认按环境注册顺序读取全部 RGB。可设置 `cameras: {front: base_camera, wrist: hand_camera}` 选择并命名，统一用 `size` 设置正方形分辨率 |
| 数据与动作 | 按机器人顺序拼接所有关节，再拼接可用的末端位姿。多机器人动作按 Gym Dict 空间顺序展平，执行前还原。等待时增量归零，绝对位置保持。自定义控制器可以提供 `neutral_action` 数组和 `hold_indices` 下标 |
| 新策略 | `policy: my_package.policy:make_policy`。工厂接收 `(env, cfg)`，返回可调用对象。输入包含 `image`、`state`、`step` 与时间戳，输出为 `[horizon, dim]`。默认维度是原生动作列数，带解码器的策略见[时间尺度](#分开设置动作采样和推理频率)。实时推理线程不得直接读写物理环境 |
| 新任务、场景或机器人 | 在自己的 Python 模块中使用 ManiSkill 的 `register_env`、`register_scene_builder`、`register_agent`，再用 `modules: [my_package.tasks]` 或 `--module my_package.tasks` 在两个进程导入。新机器人通过下文的桌面适配接口声明初始姿态和专家。其他任务沿用各自的本体约束 |

运行器使用 `env.step` 推进原生任务，保留原有物理钩子，只有本类或实例显式声明 `starvla_fixed_horizon = True` 的单臂任务且配置 `stop_on_done: false` 时才用固定步数路径，逐步执行物理钩子、递增环境计数，只在末步计算成功。Panda 托盘默认使用此路径。自定义桌面通过 YAML 开启。多臂 Dict 经过正常的动作还原和 `env.step`。固定预算或动作回放可用 `stop_on_done: false` 继续执行，日志仍保留到达原生时限的 `truncated` 标记。超过原生时限的结果仅用于该固定预算。实时适配要求存在本体状态、可恢复的场景快照、连续 Box 或多臂 Dict 动作及 RGB 相机。自定义任务若有未被物理快照记录的外观或内部状态，需自行同步并验证回放。需要原生向量环境、自定义观测模式或其他仿真后端时，使用以下 Python 接口，返回 Gym 包装器。这个入口不包含 StarVLA 的实时时钟。

```python
from starVLA.simulation.maniskill import create

env = create("PickCube-v1", robot_uids="panda", obs_mode="state", num_envs=1)
try:
    obs, info = env.reset(seed=17)
finally:
    env.close()
```

## 扩展任务与同步画面

可运行的[插件示例](../../../tests/fixtures/maniskill_lab.py)展示了本体、任务、逐步策略和整回合专家。把自己的模块放在 Python 可搜索的路径，运行、采集、回放都显式传 `--module my_package.tasks`。主进程、渲染进程和规划进程各自导入模块。回放忽略存档中的模块和策略路径。继承任务时保留父类观测需要的字段，例如 `PickCubeEnv` 依赖 `is_grasped`。子类需要自行声明是否允许固定步数快速路径。

普通刚体和连杆会按名称同步。单场景标准相机同步相对安装位姿，机械臂上的相机随连杆移动。物理进程是唯一推进时间的进程。新增任务时按需要实现下列接口。

| 何时需要 | 接口和责任 |
| --- | --- |
| 改颜色、灯光、标记或其他额外视觉状态 | 在主场景实现 `starvla_visual_state(tick)`，返回可序列化的数据。在副本实现 `starvla_apply_visual_state(payload, tick)`，恢复当前帧完整外观。实时采样可能跳过中间帧，不能依赖逐帧增量。 |
| 运行中替换资产或新增物体 | 更新非负整数 `starvla_scene_version`。副本实现 `starvla_rebuild_scene(version, payload)`，重建相同结构并设置对应版本。后端重新获取传感器和状态布局。对象名或维度不匹配时停止。 |
| 判定依赖过去的事件 | 在主环境重置、更新任务历史。推块的 `was_lifted` 就属于此类。重放从种子、重置参数和初态开始逐步执行原生动作。单帧渲染快照不用于从中途恢复训练或任务。 |

可通过 `test_rendered_scene_matches_physics_at_exposure` 离线对照主环境与副本。该测试会额外渲染参考图，因此不要用它测实时性能。闭环运行最多保留一个在途渲染请求，繁忙时跳过新请求。首帧等待副本就绪，复用缓冲区前复制图像和状态。进程退出、错序、超时或回包迟到会中止本次运行。YAML 中的 `render_timeout_s` 默认 120 秒，从采样开始计时，包含首帧握手、管道收发和渲染。插件导出快照及序列化在主线程执行，耗时计入期限，无法抢占卡住的插件代码。

## 扩展桌面本体与策略

先用 ManiSkill 的 `register_agent` 注册本体，在同一模块末尾调用 `Tabletop.register_robot`。下面示意给已有的本体类和专家工厂绑定桌面参数，示例见 [桌面适配注册](tasks/__init__.py)。`initialize` 在场景默认初始化后调用，负责安装基座和设置关节。自定义本体必须实现任务所需的 `is_grasping`、`is_static`，提供与控制器一致的动作空间。

```python
from examples.simBenchmarks.ManiSkill.tasks.tabletop import Tabletop

Tabletop.register_robot(
    MyArm.uid,
    initialize=initialize_tabletop,  # (agent, env_idx)
    expert=MyExpert,                # (env, cfg) -> 可调用策略
    preset={
        "label": "My Arm", "base": [-0.4, 0], "control": "pd_joint_pos",
        "spawn": [0, -0.08], "goal": [0, 0.14], "jitter": 0.018,
        "cube": {"edge": 0.04, "place": 360, "lift": 180, "max_lift": 0.11},
    },
)
```

- 配置 `modules: [my_package.my_arm]`、`robot: my_arm`、`policy: table`。前两项分别对应模块名和实际 uid。桌面任务根据加载的本体选择专家。未提供专家时使用 `hold` 预览。显式指定工厂时可用 `examples.simBenchmarks.ManiSkill.experts.piper_x:PickExpert`。旧配置中的 `examples.simBenchmarks.ManiSkill.piper_x:PickExpert` 仍可在运行入口加载。
- `preset` 是展厅预设，位置和长度单位为米。示例中的 `place`、`lift` 是控制步预算，`max_lift` 是目标高度上限。仅当提供相应专家时声明 `cube`。预设只影响网页，运行时以导出的 YAML 和实际专家校验为准。更改后用下文的 `--export-gallery` 命令追加 `--module my_package.my_arm` 刷新索引。
- 独立策略可在扩展模块中用 `@register_policy("name")` 注册工厂，装饰器来自 `starVLA.simulation.maniskill`。也可以沿用 `policy: package.module:factory`。预览名 `hold` 和 `random` 保留。新策略无需修改运行器。

## 添加资产与桌面任务

[tabletop.yaml](configs/tabletop.yaml) 配置了 `StarVLA-Tabletop-v1`。支持 `place` 放置、`push` 推动和 `lift` 抬升。放置要求松开、静止、中心在目标半径内且高度接近目标，推动还要求全程抬高不超过 2.5 cm，抬升要求抓住且达到目标高度。位置单位是米，四元数为 wxyz，`jitter` 是初始 XY 独立均匀随机的半宽。场景里的 `props` 可以是静态、动态或纯视觉装饰。支持方块、球与自定义网格。

如需复用本机 RoboTwin 魔方，可以使用以下预览配置。模型文件需要单独存在，修改参数后先预览，避免尺度不符、初始穿透或不可达。物体世界位姿由 `spawn` 设置，外观和碰撞网格共用局部偏移、旋转和缩放。凹形物体可将 `collision` 设为多个凸件的路径列表。

```yaml
env_id: StarVLA-Tabletop-v1
robot: panda_wristcam
control: pd_ee_delta_pose
physics_hz: 500
control_hz: 50
policy: hold
env_kwargs:
  objective: place
  spawn: [0, -0.08, 0.041]
  goal: [0, 0.14, 0.034]
  item:
    shape: mesh
    root: ../RoboTwin/assets/objects/073_rubikscube
    visual: visual/base0.glb
    collision: collision/base0.glb
    scale: 0.04
    rotation: [0.70710678, 0.70710678, 0, 0]
    offset: [0, 0, -0.033]
    density: 600
    friction: 0.7
```

用以下命令更新展厅的 `registry.js`。它扫描已注册环境、机器人、场景构建器和同一资产下 `visual/`、`collision/` 中同名的 GLB 文件。网格索引只记录路径，未自动调校尺寸、碰撞体或抓取点。优先传相对路径，以便跨机器复用。不要加载来源不明的模块或配置。

```bash
"$PY" -m "$M.run" --export-gallery --asset-root ../RoboTwin/assets/objects
```

## 采集与学习新任务

`hold` 和 `random` 只做预览。配套专家包括 Panda 托盘抓放 `pick`、原生推块 `push`，Panda 和 PiPER X 的方块放置与抬升 `table`。Panda 还可在 `StarVLA-Tabletop-v1` 中将 `objective` 改为 `push`，沿物体到目标的连线推进。小方块下抓按中心高度调整接触点，改边长时一起调整初始和落位高度。网格、偏心碰撞体和旋转物体需要自定义抓取候选。托盘关节规划只适配 Panda，其他原生任务可查询[官方规划示范](#官方规划示范)。采集必须提供指令，只有任务成功且动作重放通过的回合才会进入 LeRobot v3。新数据包含 `meta/starvla.json`，用于检查机器人、控制器、相机顺序与字段。训练时按数据推断状态、动作和视角，需至少两个种子不同、通过验证、长度满足动作块的示范。

```bash
ID=push_$(date +%Y%m%d_%H%M%S)
DS=playground/Datasets/$ID
OUT=playground/Checkpoints/experiments/$ID
"$PY" -m "$M.run" --config "$E/configs/push.yaml" --episodes 4 --collect "$DS" --output "$OUT/collect"
"$PY" -m "$M.train" --dataset "$DS" --output "$OUT/act"
```

闭环测试沿用下文的 `--checkpoint` 参数，并传同一任务的 `--config`。确认训练与评测的种子不重叠。当前训练样例一次读取一个接口一致的数据集，未提供异构本体混训。

## 默认 Panda 示例

先选择允许使用的显卡。示例用首张可见卡，单环境的默认配置见 [panda.yaml](configs/panda.yaml)。

```bash
"$PY" -m examples.simBenchmarks.ManiSkill.run --mode realtime_async --episodes 1
"$PY" -m examples.simBenchmarks.ManiSkill.run --mode realtime_sync --delay-ms 40
"$PY" -m examples.simBenchmarks.ManiSkill.run --mode step --control pd_joint_pos
```

| 模式 | 物理时钟 | 策略请求与动作 |
|---|---|---|
| `step` | 等待策略与相机，按仿真步推进 | 按请求时间表调用策略，收到结果再执行 |
| `realtime_sync` | 按真实时间推进 | 发请求后保持控制目标，结果到达从第一项开始执行 |
| `realtime_async` | 按真实时间推进 | 发请求后继续消费旧动作块，按发起步丢弃过期前缀，再替换剩余动作 |

- `--delay-ms` 是每次请求附加的固定等待。动作采样频率 50 Hz 时，24 项预测覆盖 480 ms。异步模式中超出覆盖范围的动作块会被全部丢弃。
- 每次最多一个在途推理。动作耗尽时末端增量归零或保持关节位置，维持最近夹爪目标。实时模式可能发生时钟抖动。平均实时倍率接近 1 仍要检查超时次数。
- `pd_ee_delta_pose` 使用按初始位置生成的脚本专家，7 维归一化末端位姿增量和夹爪指令。建议保留默认 refresh=6。改变刷新间隔或加入高延迟会改变开环轨迹。
- `pd_joint_pos` 用 MPLib 预先生成 7 维绝对关节目标加夹爪指令。规划发生在计时前。未指定 --steps 时，专家回合会按需延长以执行完整轨迹。两种控制格式应分别建数据集和训练。
- 默认 Panda 单环境的策略看到双视角和 16 维机器人状态，包括 7 个关节位置、两个指关节位置、末端 xyz 和 wxyz。脚本和规划专家单独使用物体初始真值。

### 分开设置动作采样和推理频率

以 Panda 为例，一条 24 项、50 Hz 的预测覆盖 480 ms。若每 200 ms 请求一次，两个动作块有 280 ms 重叠。第 0 步请求，第 3 步拿到结果时，同步模式下发 A0，异步模式下发 A3。时间原点均以仿真控制步计，实际耗时见回合日志。

```bash
# 无需权重即可检查请求频率和超时。评测 ACT 时加 --checkpoint "$WEIGHTS"。
"$PY" -m examples.simBenchmarks.ManiSkill.run --mode realtime_async \
    --inference-hz 5 --delay-ms 60 --clock-wait hybrid --no-video
```

| 参数 | 含义与限制 |
|---|---|
| `--horizon H`、`--action-hz A` | 每块 H 项，每秒 A 项。ACT 从权重配置的 `framework.chunk_size` 和训练数据 `fps` 读取，显式传参只能校验。内置逐步脚本按控制周期生成指令。 |
| `--control-hz C` | 每秒下发 C 次控制命令。改频时按原预算秒数向上取整到控制步，显式 `--steps` 优先。原生任务时限独立。Panda 增量抓放脚本按 50 Hz 标定。 |
| `--inference-hz I` | 目标请求率，允许小数，范围为 (0, C]。第 n 次计划请求在第 `ceil(n × C / I)` 步，n 从 0 开始。50/7 的间隔为 7 或 8 步。默认忙时跳过当次请求，下一次仍按原时间表。自适应请求见[延迟和执行策略](#延迟和执行策略)。在同步模式中，若接收和请求发生在同一步，优先执行 A0。 |
| `--refresh N` | 原有按控制步刷新的方式。默认 Panda 为 6 步。普通异步从发起步算，同步从接收步算，FIFO 从该块实际开始的控制步算。显式 `inference_hz` 会去掉内置的默认值。自写 YAML 和命令行合计只选一种，不能同时给出两项。 |
| `--camera-hz`、`physics_hz` | 相机频率不超过 C。物理频率由任务配置或轨迹提供，必须为 C 的整数倍。相机、物理、动作、控制频率均为正整数。 |

A 不能高于 C。A 低于 C 时，对解码后的关节或末端绝对目标做零阶保持。第 k 步选取 `floor((k − origin) × A / C)`，每次下发前按最新实测状态重算控制量，相对动作仍以本次请求的状态为锚点。10 Hz 的 50 个目标在 50 Hz 下覆盖 250 个控制步。原生增量、混合指令及旧版同频 ACT 不允许这样重采样。录制的 LeRobot 行频率为 C，策略输出的 A 单独保存在 `action_spec` 中。

策略可声明 `policy.action_spec = ActionSpec(horizon=50, action_hz=10, dim=7)`，维度须匹配解码器或原生动作布局。使用自定义调度算法时，从 [scheduling.py](../../../starVLA/simulation/scheduling.py) 导入 `ActionSpec` 和 `Scheduler`，继承后按需重写 `request(k, busy)`、`accept(source, chunk, k)`、`take(k)`，用 `--scheduler my_package.planner:MyScheduler` 加载。Python 入口可传 `scheduler_factory=MyScheduler`。示例见[外接插件](../../../tests/fixtures/maniskill_lab.py)。原生回放逐行读取动作，整回合专家按自身逻辑执行，两者都不接受自定义调度器。

控制线程每步轮询一次结果，最多一个请求在途。回合结束时丢弃尾部输出，取消尚未结束的注入等待，并等待已进入的策略调用结束。外接策略应自行限制阻塞时间。默认算法只做过期判断和整块替换，尚未实现 RTC。

### 单步策略的执行窗口

`horizon=1` 时，先核对动作采样率和控制率。默认墙钟异步在请求步开始计算动作有效期，最早在下一控制步接收结果。动作和控制同频时，唯一的动作在接收前就已失效，启动时会报错。修改 `--inference-hz` 或 `--refresh` 只改变请求间隔。允许从接收步启动的 FIFO 和当步交付的虚拟零延迟另外处理。

| 使用场景 | 选择与行为 |
|---|---|
| 每次推理产生一个控制周期的动作 | 用 `--mode realtime_sync`，等待时按布局保持，接收后执行一次 A0。若需要物理暂停等待推理，用 `--mode step`。 |
| 单个绝对目标覆盖多个控制周期 | 可用 `--mode realtime_async`。例如 25 Hz 的目标交给 50 Hz 控制器，第 0 步请求，第 1 步接收还能执行一次，第 2 步才接收则整块过期。原生增量不能重复发送。 |
| 使用 ACT 或外接策略 | 以模型或策略声明的块长和真实采样率为准。权重的 `--horizon` 和 `--action-hz` 仅用于校验，不能靠改参数延长有效期。 |

继承默认调度器且仅修改请求时刻时，以上限制不变。自行变更动作时间原点的调度器需要同时定义 `validate_window(cfg, horizon, action_hz)` 与接收逻辑，保留原始请求步用于追踪。校验可能在创建录制器前和每回合初始化时调用，应保持无副作用。见[单步测试](../../../tests/test_maniskill_scheduling.py)。

Linux 的 `sapien_cuda` 主场景在建场前尝试加载已安装的 PyArrow，避免同一进程切换到 ACT 时才首次导入。没有安装 PyArrow 时仍可使用不依赖它的策略。独立渲染进程跳过该初始化。见[同进程切换诊断](../../../docs/lab/experiments/maniskill-simulation.md#同进程切换到-act-的崩溃)。

## 复现成对评测

先按[准备环境](#准备环境)选择解释器和可用的 GPU。在仓库根目录运行下面的命令。例子使用 [Phase 4.1](../../../docs/lab/experiments/maniskill-data.md#phase-41-复核) 已选好的 PiPER X 权重。一次调用跑完一个模型的全部条件。切换模型时换一对权重与筛选目录，并用新的输出路径。

```bash
M=examples.simBenchmarks.ManiSkill
E=examples/simBenchmarks/ManiSkill
B=playground/Checkpoints/experiments/phase41_261231_2234
WEIGHTS="$B/act01/model/checkpoints/steps_2000_pytorch_model.pt"
SELECT="$B/act_eval01/select"
# 换 DiffusionPolicy 时使用下面两行
# WEIGHTS="$B/dp01/model/checkpoints/steps_8000_pytorch_model.pt"
# SELECT="$B/dp_eval01/select"
OUT="playground/Checkpoints/experiments/piper_execution_$(date +%Y%m%d_%H%M%S)"
"$PY" -B -m "$M.run" --config "$E/configs/piper_x.yaml" \
    --checkpoint "$WEIGHTS" --selection-dir "$SELECT" --size 112 \
    --benchmark "$E/configs/benchmark.yaml" --seed 7200 --episodes 10 \
    --no-video --clock-wait hybrid --output "$OUT"
"$PY" -B -m "$M.run" --audit "$OUT"
```

主对照使用 [benchmark.yaml](configs/benchmark.yaml)。要单独比较 2 Hz、10 Hz、FIFO 预取时刻和抖动重现，请把 `--benchmark` 对应的文件换成 [benchmark_refresh.yaml](configs/benchmark_refresh.yaml)，并使用新输出目录。

每行一个条件。按行设置 `mode`、`refresh` 或 `inference_hz`、延迟和执行策略。任务几何、相机、模型、随机种子、控制步预算共用。`reference` 沿用两份权重的 24 步刷新，换其他模型要按真实块长修改此行。实际控制周期为 20 ms。回合按种子重建场景，先预热模型，再重置模型采样种子。程序会核对已知的训练、留出、筛选与评测种子是否互斥。缺少轨迹元数据或未指定 `--selection-dir` 时先检查 `protocol.json` 中的 `model.unknown_seed_groups`，不能声称已排除重叠。

### 延迟和执行策略

| 参数 | 运行行为 |
| --- | --- |
| `--latency-ms L` | 离线仿真时钟。模型在请求观测上计算，同步或异步调度器到第 `k + ceil(L × control_hz / 1000)` 步才能使用结果。零延迟可在当前步交付。相机等待每次渲染完成，机器负载不改变计划交付步。 |
| `--delay-ms D` | 实时模式使用墙钟和独立推理线程，在模型计算前额外等待 D 毫秒。省略此参数时仍有真实推理耗时。在墙钟与虚拟时钟中分别报告结果。 |
| `--jitter-ms J` | 每回合按种子生成独立均匀分布，中心取 L 或 D，半宽 J 不超过中心。匹配的是每回合第 i 次请求的样本，提交步可能不同。显式指定 L 时 D 必须为 0。 |
| `--cadence fixed` | 默认按固定期限发起，繁忙时跳过。 |
| `--cadence adaptive` | 以 `--inference-hz` 为上限，两次提交最少间隔 `ceil(C / I)` 步。到期仍忙则合并为一次待发请求，空闲后用最新观测发起，不追发旧请求。 |
| `--strategy latest` | 默认异步策略。收到新块后以请求步为原点跳过失效的前缀并替换旧块。整块过期时按控制器布局保持。 |
| `--strategy fifo` | 每块从 A0 开始，当前块完整执行后才切换，最多预取一块。预取过早可能导致观测过旧。若 H=24、动作与控制同频、延迟已知为 5 步，取 `--refresh 19` 可让下一块恰好在切换时到达。回合结束时不延长预算。 |
| `--strategy blend --blend-steps 4` | 在仍有效的重叠段内线性过渡。若可过渡 4 步，新块权重依次为 1/5、2/5、3/5、4/5，第 5 步完全使用新块。 |
| `--strategy ensemble` | 对覆盖当前控制步的所有有效块等权平均。 |

自适应请求、FIFO 和两种融合用于 `realtime_async`。每块相对动作先按自己的请求状态解码为绝对目标，再在相同物理时间上融合。末端四元数统一半球后加权归一化，夹爪跟随新块。原生增量指令禁止直接融合。这里的融合发生在模型产生动作之后，未实现 RTC 的生成过程约束。

### 只读复算和诊断

- `plan.json` 固定对照条件与模型身份，`report.json` 按整组更新。每组有单独的 `config.json`、`protocol.json` 和逐回合 JSON。失败回合保留，异常中止时原计划分母不变，禁止直接用剩余回合计算成功率。
- `--audit "$OUT"` 或 `--audit "$OUT/blend100"` 只读协议和逐步记录，不需模型推理。整组复算还会核对各组配置与初态，缺文件、时间顺序错误或动作来源不匹配会报错。普通评测目录也能单独复算。旧日志缺协议或逐步字段时需重新评测。
- 对照组另存 `decoded_chunks`。可从 `control[].mix` 的请求步、块内索引与权重复算 `target`，再对照原生下发 `command` 与实测 `state`。`initial_holds` 和 `later_holds` 区分首次等待与执行中断。`switch_command_change_rad` 看切换处关节目标跳变，`switch_position_change_rad`、`switch_velocity_change_rad_s` 和 `switch_acceleration_change_rad_s2` 看机械臂实际运动。
- 表中 `*_median_of_p95` 指每回合先取 p95，再对有样本的回合取中位数。没有切换事件时保留空值。墙钟超时用所有控制步或物理步为分母。虚拟时钟下的 RTF 表示离线仿真吞吐，不能用于证明能实时执行。参见[静态对照结果](../../../docs/lab/experiments/maniskill-execution.md)。

## 实时时钟与独立渲染

物理步按单调时钟的绝对时间调度。默认第 `n` 个物理步（从 0 开始）最早在 `start + n / 500` 开始。上一步完成后，主进程可以提前读取已有观测、选择动作并计算控制目标，真正推进 PhysX 前再等到该步的时间。发生延迟时照常补齐物理步，后续截止时间保持不变。控制循环以物理步计数，推理在工作线程执行。长时间的主进程停顿仍然会影响控制和物理，不能保证硬实时。

三种模式均使用同一套 ManiSkill 原生控制器。为已验证的单臂末端控制器配置环境时，后端用当前位姿和关节副本调用一次原生逆解。该步骤在计时前完成，不下发动作或推进物理。`config.json` 的 `ik_warmup_ok` 表示这次求解是否返回有限结果，关节控制和没有本体描述的控制器省略该字段。执行中的逆解保护仍以一个控制周期为期限。新记录包含 `controller_classes`。加载带该字段的 ACT 权重或回放新轨迹时校验控制器类名。旧权重没有此字段时仍可加载，无法追溯旧实现。实时运行受 CPU 负载影响，请重新测量超时，避免沿用旧版本数据。

采样落在控制周期中间时，在该物理步的 `_after_simulation_step` 之后拍摄。落在末子步时，等任务的 `_after_control_step` 完成再拍摄，仍使用该物理步编号。物理步超时在物理回调结束时统计，控制周期超时包含步末场景更新。

主进程固定本次快照的内容，专用线程处理管道收发。独立渲染进程将选定的 RGB 视角写入共享缓冲区。主进程在物理步之间有余量时轮询，收到后复制一次供历史观测和录像使用。墙钟模式中最多有一个待处理快照，忙时跳过本次拍摄并保留最近可用图像。首帧、回合末尾、步进模式和虚拟时钟都会等待渲染完成。

### 共享机器上的时序选项

- `--rgb-readback auto` 默认对单环境 CPU 物理、`sapien_cuda` 渲染、标准 `minimal` RGB 相机使用 SAPIEN 的 Vulkan 主机读回，直接将颜色通道复制到共享内存。其他配置保留 ManiSkill 原生观测。可用 `native` 做对照，或用 `host` 强制要求主机读回，不满足条件时会报错。每回合的 `rgb_readback` 记录实际路径，`camera_requests` 包括首帧和跳过的拍摄。
- `--clock-wait sleep` 是默认值。Linux 上有空闲 CPU 核心时可用 `--clock-wait yield`，在物理步开始前的最后 2 ms 循环让出时间片并检查时钟。500 Hz 下主线程可能占用接近一个逻辑核。`--clock-wait hybrid` 在每个控制周期前半段使用 `sleep`，后半段使用 `yield`，用于折中 CPU 成本和唤醒延迟。物理和控制截止时间保持不变，步进模式忽略等待方式。对比算法时固定读回方式和等待方式，并核对实际读回路径。
- YAML 对应字段为 `rgb_readback` 和 `clock_wait`。下面的双相机示例在既有的仿真环境中运行，先选择获准使用的显卡。

```bash
"$PY" -m examples.simBenchmarks.ManiSkill.run --mode realtime_async \
    --delay-ms 40 --rgb-readback auto --clock-wait yield --no-video
```

## 观测与回放

相机只保留一个在途快照及其曝光时的本体状态，收到回执后按回合、帧号和物理步核对，再把图像与状态一起发布。控制步只能使用本回合已经收到的图像。忙时跳过的拍摄写入 `skipped_frames`，重置先等待上个回合的回执。默认 `--alignment latest` 配对当前状态，`--alignment aligned` 配对图像拍摄时刻的状态。二者分别写入 LeRobot 的 `observation.current_state` 和 `observation.camera_state`，`observation.state` 记录实际输入，`observation.state_tick` 与 `observation.camera_tick` 记录物理步。训练同一份数据时可选任一配对方式，回测必须和训练一致。旧数据只有当前状态，限用 latest。

## 示范采集与回放

`run.py` 负责创建任务、选择专家和输出目录。选择一个入口即可，`--collect` 会完成原生录制、物理重放和 LeRobot v3 写入。下文命令使用同一个 Python 环境和仓库根目录，每次实验换一个输出目录。

| 目的 | 使用方法 | 输出 |
| --- | --- | --- |
| 先留轨迹，稍后决定相机与训练格式 | `--record --output "$EXP/raw"` | `trajectory.h5`、`trajectory.json`、`record.json` |
| 直接生成训练集 | `--collect "$DATA" --output "$EXP/collect"` | 运行目录留原始轨迹，数据目录写入 LeRobot |
| 复核或重渲染 | `--replay "$EXP/raw" --output "$EXP/review"` | 按原控制步回放，加 `--video` 可显式要求视频 |
| 保存学习策略实际执行的动作 | `--checkpoint "$CKPT" --record`，也可改用 `--collect "$DATA"` | 记录模型和权重来源，保留成功且可重放的回合 |
| 导入本地或官方轨迹 | `--replay "$SOURCE" --collect "$DATA"` | 新建数据集，源文件只读 |
| 合并同一配置的原始记录 | `--merge "$EXP/batch_a" "$EXP/batch_b" --output "$EXP/merged"` | 重新编号的原生轨迹和逐条来源 |
| 转换控制器 | 在关节目标 HDF5 回放时加 `--target-control pd_ee_delta_pos` | 官方 CPU 回放写入 `replayed/`，再以新控制器验证 |
| 使用官方 LeRobot 配方 | 在采集或导入时加 `--dataset-format maniskill` | 每步原生 RGB、关节 qpos 和控制动作 |

### 官方规划示范

`--list` 列出任务、机器人、逐步策略和整回合专家。下面第一条命令单独加载规划环境，按本机 ManiSkill 的 `MP_SOLUTIONS` 列出规划示例。一个系列里的任务仍受各自支持的机器人、资产和控制模式限制。

```bash
M=examples.simBenchmarks.ManiSkill
ID="ms_pick_$(date +%Y%m%d_%H%M%S)"
EXP="playground/Checkpoints/experiments/$ID"
DATA="playground/Datasets/$ID"
"$PY" -m "$M.run" --list --policy motionplanning
"$PY" -m "$M.run" --env-id PickCube-v1 --policy motionplanning \
  --instruction "Pick up the cube." --seed 5 --episodes 3 \
  --output "$EXP/planned" --collect "$DATA" --no-video
```

规划器调用官方整回合求解函数，使用 `pd_joint_pos`。整回合专家按 `--episodes` 收集指定数量的成功轨迹，`--attempts` 限制尝试次数。`attempts.jsonl` 记录实际执行与失败。逐步策略的 `--episodes` 指运行回合数，入库数量可能更少。使用 `--checkpoint` 时由该权重决定动作，替代 YAML 中的默认专家。训练和评测请使用互不重叠的种子。没有现成解法的任务可用遥操作或编写专家。

### 导入官方或自采轨迹

`SOURCE` 可指向原生 HDF5、同名 JSON 清单、含 `trajectory.h5` 的目录或单条旧 NPZ。导入外部 HDF5 不要求有 StarVLA 的 `record.json`。默认读取全部回合，`--episode-index` 按清单顺序从 0 计数，`--episodes` 指定读取条数。使用自定义任务时再次显式传入可信的 `--module`，归档中的插件与遥操作设置不会自动运行。

```bash
SOURCE=playground/Datasets/ManiSkill-v3/PickCube-v1/motionplanning/trajectory.h5
"$PY" -m "$M.run" --replay "$SOURCE" --episode-index 2 --episodes 12 \
  --instruction "Pick up the cube." --size 96 --dataset-format maniskill \
  --collect "${DATA}_rgb" --output "$EXP/rgb" --no-video
"$PY" -m "$M.run" --replay "$SOURCE" --episode-index 12 --episodes 2 \
  --instruction "Pick up the cube." --target-control pd_ee_delta_pos \
  --collect "${DATA}_delta" --output "$EXP/delta" --no-video
```

- 默认 `--dataset-format starvla` 记录当前本体、曝光时本体、两种物理步和时序字段。实时策略用本次控制实际看到的画面，回合结束后独立重放动作并写 HDF5。重新导入时图像和时间由新一次回放生成，历史真实延迟请看原始 LeRobot 与运行日志。
- `--replay-engine maniskill` 单独启用 `replay_cpu_sim`。转换控制器或使用官方数据格式会自动启用它。仅支持官方实现覆盖的单臂扁平动作及转换组合。多臂 Dict 和旧 NPZ 用默认回放。官方转换后轨迹可能变长或变短，检查新任务结果，不把两种控制指令逐数比较。
- 显式指定与源相同的 `--target-control` 会走同控制器回放，保留 `ik_guard_version` 并核对动作、关节轨迹与末帧物体位置。官方回放先写临时目录，整批通过才生成 `replayed/`。请使用新的输出路径。
- 在线策略的独立复录同时检查控制前状态和最后一个动作后的状态。查看 `replay_joint_max_error`、`replay_actor_max_error_m`、`replay_arm_rejections` 和 `replay_action_guard`。任务成功、两类最大偏差均低于 0.001 且未发生手臂拒绝，才保存该回合。
- `--dataset-format maniskill` 使用官方回放、列生成和元数据工具，RGB 每次转换 16 帧，直接写入视频。保留真实相机名。训练用 `--alignment latest --action-representation native`。该路径只含单臂 qpos、RGB 和原生控制指令，无法恢复 TCP 锚点、相机时钟或异步延迟。
- 仅重放动作时，可以通过 `--config views.yaml` 重新选择、改名或调整视角顺序。例如将 `cameras: {front: base_camera}` 写入该文件，只导出前视。所选传感器须存在，机器人、控制器、本体状态、动作顺序、控制及物理频率仍须匹配。官方格式要求完整相机集合。合并归档和加载 ACT 时仍检查原有视角与顺序。
- 对启用 IK 保护的记录，官方回放每次 `reset` 后重新核对基座并绑定当前求解器。即使任务成功，只要出现手臂拒绝也不发布该批数据。
- 默认回放只在回合开始时恢复初态，再逐步执行原动作。校验实际动作、关节轨迹、末帧物体位置和成功状态，关节或位置偏差超过 0.001 时停止。缺少关节参考的旧归档入库前再独立执行一次。失败轨迹可用默认 `--replay` 诊断，不能导入训练集。完整写出才发布新目录，已有目标不会被覆盖。
- `meta/starvla.json` 记录环境接口，`meta/replay.jsonl` 逐条记录核验结果。导入数据时，`episode` 指 LeRobot 编号，`replay_episode` 指本次读取的 HDF5 编号，`source_episode` 追溯到原始清单。官方转换器按 HDF5 键排序，三个编号可能不同。

### 观测来源

`meta/starvla.json` 的 `observation_source` 区分控制时实际取得的图像 `online`、StarVLA 重放时的图像 `replay` 和官方重新渲染的 RGB `official_replay`。只有在线实时执行的原始日志能说明当时的推理延迟。后两种无法还原操作者或模型当时看到的画面时序。

新数据用 `meta/replay.jsonl` 将每个 LeRobot 回合对应到种子、原始回合和动作摘要。源编号须与源路径或 `source_uid` 一起看。新 NPZ 保留原生录制中的来源、成功回合编号和动作摘要。老 NPZ 未写来源时标为 `legacy_npz`，本地编号从 0 开始。逐步策略或整回合解法插件可在返回的控制器上声明 `source_type`，例如 `policy`。未声明时记为 `plugin`。控制器转换保留原始标识，另记新动作摘要及轨迹误差。加载训练数据时检查时间、索引和单臂控制指令。新录制的来源清单和 LeRobot 数据行用 `origin_digest` 核对派生动作与原始回合的对应关系。摘要用于发现误改，不能证明操作者身份。原生录制目录若含 `.recording` 说明发布中断，HDF5 和 NPZ 都暂不可用。

### 多次采集与归档

在同一任务分几次录制时，给每次采集使用不同的种子范围和运行目录。合并前检查场景、任务、本体、控制器、观测配置和动作布局。确认一致后调用官方 `merge_trajectories`，按输入顺序重新编号。合并目录的 `sources.jsonl` 保存每条示范的原始路径、回合号与种子。同场景下不同专家产生的示范可保留各自的来源。合并仅整理数据，训练前仍需回放核验。

```bash
"$PY" -m "$M.run" --merge "$EXP/batch_a" "$EXP/batch_b" --output "$EXP/merged"
"$PY" -m "$M.run" --replay "$EXP/merged" --collect "${DATA}_merged" \
  --output "$EXP/review" --no-video
```

使用官方示范时，先运行 `"$PY" -m mani_skill.utils.download_demo` 查询可用任务。需要下载时再运行 `"$PY" -m mani_skill.utils.download_demo PickCube-v1 -o playground/Datasets/ManiSkill-v3`，按解压后的实际 HDF5 路径指定 `--replay`。已有原始数据无需重复下载。需要直接检查回放后的原生观测时，可用 `mani_skill.trajectory.dataset.ManiSkillTrajectoryDataset` 读取 `replayed/trajectory.h5`。

### 并行录制

在一张可见 GPU 上启动多个独立进程。限 `--mode step`、`--record` 和内置 `pick`、`push` 或 `table`。每个进程按分配的连续种子建场、录制和检查回放。合并前核对所有尝试和成功示范。进程失败时只保留各自的诊断文件。模型评测、实时调度、整回合规划和 LeRobot 写入仍单独运行。

```bash
M=examples.simBenchmarks.ManiSkill
RUN_ID="batch_$(date +%Y%m%d_%H%M%S)"
BATCH="playground/Checkpoints/experiments/$RUN_ID"
"$PY" -m "$M.run" --config examples/simBenchmarks/ManiSkill/configs/piper_x.yaml \
  --mode step --size 112 --seed 7100 --episodes 24 --parallel 2 --record --no-video --output "$BATCH"
"$PY" -m "$M.run" --replay "$BATCH/merged" --no-video \
  --collect "playground/Datasets/$RUN_ID" --output "$BATCH/replay"
```

`--parallel 1` 从运行目录直接回放。显式指定 `--parallel` 时默认每回合重建场景，消除跨回合接触状态的影响。可在 YAML 用 `reset_options: {reconfigure: false}` 保留原生重置方式，此时分区顺序可能影响细小接触误差。省略 `--parallel` 维持原行为。多进程的 `workers/` 各有独立的编号，`results.json` 记录尝试号、工作进程及合并号，失败回合没有合并号。零成功分区保留全部尝试，其余分区仍可合并。整批零成功时先保留总表，再以非零状态退出且不发布 `merged/`。进程异常、清单缺失、归档不一致也会停止合并。比较吞吐要算入建场和合并时间。单环境时限另测。

### 网页与设备遥操作

在无头仿真机启动下列命令。页面提供当前相机画面和手动单步控制，操作者思考时暂停物理推进。使用 `--teleop-port 0` 可自动选端口。

```bash
"$PY" -m "$M.run" --policy teleop --teleop-port 18766 --seed 4101 \
  --episodes 1 --size 192 --record --output "$EXP/manual" --no-video
```

服务器仅监听本机回环地址。在本地另开终端运行 `ssh -NT -o ExitOnForwardFailure=yes -L 127.0.0.1:18766:127.0.0.1:18766 仿真机别名`，替换为运行仿真的 SSH 主机名。打开服务器打印的完整地址，保留 `#` 后的会话令牌。用数值框或加减按钮设置动作，可重复执行 1 至 10 步。重录会还原同一种子，成功后可保存，结束采集会丢弃当前未提交回合。保存结束后关掉转发。需要直接生成训练集时把 `--record` 换为 `--collect "${DATA}_manual"`。

有桌面显示和可用的 SAPIEN Viewer 时，单独指定 `--policy teleop` 可调用官方交互示例，需独立规划环境。使用键盘或设备桥接时，`--teleop-input -` 从标准输入逐行接受 JSON 动作数组，也可传文件路径。按 `--inspect` 中的动作顺序发送，空行结束回合，`restart` 重录，`quit` 退出。动作长度与上下界在进入仿真前检查。网页和动作流无需 MPLib。

网页与动作文件都能传入动作，不能只凭通道推断是否来自真人。整回合的 `attempts.jsonl` 按次记录种子、状态和耗时，包括跳过、重新开始、失败和取消。网页提交另记从首次查看及首次操作至结束的时间。文件流标为 `action_stream`，网页为 `teleop_web`，原生桌面为 `teleop_viewer`。真人实验需要另行记录操作者与协议。

### 自定义整回合专家

已有逐步策略使用 `register_policy`。需要自己调用 `reset` 和 `step` 的规划、人工或脚本示范使用 `register_solver`。例如在可导入的 `my_expert.py` 中复用桌面策略，按整回合录制。

```python
from starVLA.simulation import maniskill as ms


@ms.register_solver("my_demo")
class Demo:
    def __init__(self, env, cfg):
        self.cfg = cfg

    def __call__(self, rec, seed):
        rec.reset(seed=seed)
        env = rec.unwrapped
        policy = ms.factory("table")(env, self.cfg)
        for step in range(self.cfg["steps"]):
            action = policy({"step": step, "state": ms.state(env)})[0]
            *_, info = rec.step(action)
        return {"ok": bool(info["success"].item())}
```

运行 `"$PY" -m "$M.run" --module my_expert --config "$E/configs/tabletop.yaml" --policy my_demo --episodes 2 --record --output "$EXP/plugin"`。由框架负责提交成功轨迹、记录失败尝试和关闭环境。始终通过 `rec.step` 执行动作，使用 `rec.unwrapped` 读取任务状态。专家可选实现 `close()` 和 `metadata()`。扩展任务、机器人、专家分别放入 `tasks/`、`robots/`、`experts/`，通用读写放在 `starVLA/simulation/`。

## 用 ManiSkill 原生格式录制 Panda 示范

默认托盘任务需要松爪并让方块稳定落入托盘。[反馈专家](experts/panda.py) 根据实测末端位置与夹爪反馈切换阶段。下面的命令按方块初始位置分成 4 × 4 个区域，每区录 4 条成功轨迹，在同一次命令中重放并生成训练集。

```bash
RUN_ID="panda_native_$(date +%Y%m%d_%H%M%S)"
DATA="playground/Datasets/$RUN_ID"
EXP="playground/Checkpoints/experiments/$RUN_ID"
M=examples.simBenchmarks.ManiSkill
"$PY" -m "$M.run" --policy feedback --per-cell 4 --seed 4100 \
  --output "$EXP/native" --collect "$DATA" --no-video
"$PY" -m "$M.train" --dataset "$DATA" --output "$EXP/act" \
  --steps 2000 --batch-size 16 --action-space eef --action-representation relative
```

每区交替加入接近阶段的平面扰动并重新对准。独立渲染进程以 20 Hz 拍摄前视和腕部画面，50 Hz 控制流复用最新可用帧。训练输入为两路 RGB 和 16 维本体状态，整个动作块以请求时的末端位姿为参考。评测仍用 300 步和原有任务判定。旧的 `tools.native_demos` 命令已转发到相同入口，保留历史实验的调用方式。

## 两种机械臂的动作表示

Franka Panda 与 PiPER X 都可选关节或末端目标，再选绝对或固定锚点相对表示。训练时显式传 `--action-space`，或在 [act.yaml](configs/act.yaml) 启用 `datasets.vla_data.action`。选择空间后默认使用固定锚点相对表示。既不选空间也不指定旧实验时，直接学习原生控制动作。单独传 `--action-representation relative` 或 `absolute` 需要在 YAML 中明确动作空间。

| 训练参数 | 部署时的控制器 | 每步输出维数，包含夹爪 |
| --- | --- | --- |
| `--action-space joint --action-representation relative` 或 `absolute` | `--control pd_joint_pos` | Panda 8，PiPER X 7 |
| `--action-space eef --action-representation relative` 或 `absolute` | `--control pd_ee_delta_pose` | 默认 10，平移 3、旋转 6、夹爪 1 |

下面从已有的 Panda 示范训练末端相对动作。先按[环境说明](#准备环境)设置 `PY`，按实际数据位置设置 `DATA`。换 PiPER X 时改用该本体的示范，并在两条评测命令中添加 `--config examples/simBenchmarks/ManiSkill/configs/piper_x.yaml`。

```bash
M=examples.simBenchmarks.ManiSkill
ID="act_eef_$(date +%Y%m%d_%H%M%S)"
DATA="playground/Datasets/$ID"
EXP="playground/Checkpoints/experiments/$ID"
# 旧示范缺少本体元数据时，从原生录制重新导出。已有新版数据可直接指定 DATA。
"$PY" -m "$M.run" --replay playground/Checkpoints/experiments/panda_native_261227_1530/native \
  --collect "$DATA" --no-video --output "$EXP/replay"
"$PY" -m "$M.train" --dataset "$DATA" --output "$EXP/act" --action-space eef --action-representation relative
CKPT="$EXP/act/final_model/pytorch_model.pt"
"$PY" -m "$M.run" --checkpoint "$CKPT" --control pd_ee_delta_pose --mode step --seed 1501 --no-video --output "$EXP/step"
"$PY" -m "$M.run" --checkpoint "$CKPT" --control pd_ee_delta_pose --mode realtime_async --seed 1501 --no-video --output "$EXP/async"
```

- 关节目标用弧度。末端以基座为参考，平移用米。相对原点取本次请求真正使用的状态，`latest` 用控制时状态，`aligned` 用相机曝光时状态。一整个块共用同一个原点，异步返回后不随丢弃的前缀改变。模型输出的绝对目标或解码后的目标在下发时转成控制器命令。
- 末端相对表示默认沿基座轴，旋转为 `Rᵢ R₀ᵀ`。设 `frame: tool` 可改为 `T₀⁻¹ Tᵢ`。旋转可选 `rotation_6d`（前两列）、`quat_wxyz`、`rotvec` 或 `euler_xyz`（内禀 XYZ）。夹爪默认连续，−1 夹紧、+1 张开。`gripper: binary` 以大于零为开，丢失中间开度。
- 使用含完整状态的 StarVLA LeRobot 导出。原生指令在 `action`，由其恢复的物理目标在 `controller.target`，实测状态和开度在 `observation.current_state`、`observation.gripper_width`。末端目标记录在 IK 和关节限速之前。跨空间转换未必唯一。仅含 qpos 的官方格式仍按原生动作训练。
- 新数据在 `observation.state`、`observation.current_state`、`observation.camera_state` 中保存相同的关节与末端字段名。训练按本体和原生控制器校验列顺序。旧导出若两列附加状态都没有字段名，只能按已核对的布局解释。外部更改过数值顺序的文件应从原始轨迹重新导出。
- 部署前校验本体、频率、相机和基座位姿，控制模式相同时也核对已有的控制器类名。版本化末端目标使用 IK 保护。原生动作权重继承采集时记录的 `ik_guard_version`，没有标记的旧权重沿用原控制方式。
- `action_guard` 汇总限速和拒绝原因，`arm_rejections` 记录手臂拒绝次数。关节目标越界时保持上次手臂目标，末端逆解失败时保持实测关节，两个分支都继续下发有效的夹爪指令。触发手臂拒绝的回合不进入示范。详见[修复与验收](../../../docs/lab/experiments/maniskill-simulation.md#phase-11-复核)。

离线 FK、IK 不需要创建场景。以基座系目标为例，初值和输出都只含手臂关节。求解失败时 `q` 为空，检查 `reason`。

```python
from starVLA.simulation.robot.embodiment import embodiment
from starVLA.simulation.robot.kinematics import Kinematics

r = embodiment("piper_x")  # 也可用 panda_wristcam
kin = Kinematics(r)
q = r.limits[:, :2].mean(axis=1)
target = kin.fk(q)
target[2, 3] += 0.001
result = kin.ik(target, q)
print(result.reason, result.q, result.translation_m, result.angle_rad)
```

## 采集、训练和回测

以下为独立实验示例。先选择 GPU，执行训练时使用单个可见设备。每次新实验使用新目录。采集和评测的种子分开。

```bash
RUN_ID="maniskill_$(date +%Y%m%d_%H%M%S)"
DATA="playground/Datasets/$RUN_ID"
EXP="playground/Checkpoints/experiments/$RUN_ID"
ACT="$EXP/act"
M=examples.simBenchmarks.ManiSkill
"$PY" -m "$M.run" --mode step --seed 101 --episodes 32 --collect "$DATA" --no-video --output "$EXP/collect"
"$PY" -m "$M.run" --replay "$EXP/collect/episode_0000.npz" --output "$EXP/replay"
"$PY" -m "$M.train" --dataset "$DATA" --output "$ACT" --action-space eef --action-representation relative
"$PY" -m "$M.run" --select-from "$ACT" --mode step --seed 401 --episodes 5 --no-video --output "$EXP/select"
CKPT=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$EXP/select/best_success.json")
"$PY" -m "$M.run" --checkpoint "$CKPT" --seed 701 --episodes 20 --mode realtime_async --output "$EXP/eval"
```

上例学习完整末端相对位姿。省略动作空间时直接学习原生控制器指令。默认只输入当前图像和指定时刻的本体状态。训练集需带有 `meta/starvla.json`，转换物理动作时还需要 `robot_spec`。旧数据缺少这些信息时从原始录制重新导出。

### PiPER X 学习策略

用 PiPER X 内置桌面抓放任务生成示范，选择权重后另测未见种子。环境与资产准备见 [PiPER X 桌面抓放](#piper-x-桌面抓放)。以下用 Bash，先指定仿真环境的 `PY` 和一张可见 GPU。复现 Phase 4.1 的断点测试时，ACT 在训练命令后加 `--stop-after 500`，8,000 步的 DiffusionPolicy 加 `--stop-after 1000`。进程正常退出后，保留同一输出目录和总步数，把 `--stop-after` 及其数值换成 `--resume`。

```bash
M=examples.simBenchmarks.ManiSkill
E=examples/simBenchmarks/ManiSkill
ID="piper_$(date +%Y%m%d_%H%M%S)"
DATA="playground/Datasets/$ID"
EXP="playground/Checkpoints/experiments/$ID"
TASK=(--config "$E/configs/piper_x.yaml" --size 112 --no-video)

"$PY" -m "$M.run" "${TASK[@]}" --mode step --seed 4200 --episodes 48 \
  --collect "$DATA" --output "$EXP/raw"

MODEL=act
"$PY" -m "$M.train" --config "$E/configs/$MODEL.yaml" --dataset "$DATA" --output "$EXP/$MODEL" \
  --action-space joint --action-representation relative --horizon 24 --steps 2000 \
  --batch-size 16 --video-cache-mb 1536 --save-interval 500 --eval-interval 500
"$PY" -m "$M.run" "${TASK[@]}" --mode step --seed 5100 --episodes 4 --refresh 24 \
  --select-from "$EXP/$MODEL" --output "$EXP/${MODEL}_select"
CKPT=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' \
  "$EXP/${MODEL}_select/best_success.json")
"$PY" -m "$M.run" "${TASK[@]}" --mode step --seed 6200 --episodes 10 --refresh 24 \
  --checkpoint "$CKPT" --output "$EXP/${MODEL}_held"
"$PY" -m "$M.run" "${TASK[@]}" --mode realtime_async --seed 6200 --episodes 3 \
  --inference-hz 5 --clock-wait hybrid --delay-ms 60 --checkpoint "$CKPT" --output "$EXP/${MODEL}_async"
```

在同一数据集训练第二个模型，可从 `MODEL=diffusion` 开始重复训练和选择命令。这里显式使用 24 步，扩散配方独立运行时默认 16 步。刷新间隔与块长分开选择，不能默认频繁刷新一定更好。复现 8,000 步长训时，改用 `MODEL=diffusion`、`--steps 8000 --save-interval 1000 --eval-interval 1000`，并指定新目录。新版数据的闭环成绩和恢复验证见 [Phase 4.1 复核](../../../docs/lab/experiments/maniskill-data.md#phase-41-复核)，空间覆盖见[原实验](../../../docs/lab/experiments/maniskill-data.md#训练和闭环验证)。

### 可选实验与历史结果

- `--time-periods 512 256 128 64 32` 加入按控制步计的周期特征，每个回合从零开始。
- 复现旧 Panda 平移实验时，将上面训练命令中的动作空间和表示一起换成 `--legacy-tcp relative` 或 `--legacy-tcp absolute`。限 `latest` 对齐和标准 `pd_ee_delta_pose`。只改变 XYZ，保留原旋转增量和夹爪。历史命令的 `--tcp-targets` 对应 `--legacy-tcp absolute`。
- 仅在 `--legacy-tcp relative` 下可以另加 `--anchor-noise-mm 15`。训练时给 TCP 读数加上采样偏移，同时从整块标签减去同一偏移。验证、部署和归一化统计使用未扰动的读数。
- [历史专项实验](../../../docs/lab/experiments/maniskill-panda-act.md#相对动作的闭环纠偏)还可在旧平移标签和时间编码下用 `--initial-red-view wrist`，以首帧红色参照代替网络本体输入。每次重置重新计算，不能与原点扰动同用。

### 数据和权重

- 例中的回放假设第一条轨迹通过验证。数据按 50 Hz 控制步保存实际动作，20 Hz 双相机复用最近可用帧。LeRobot v3 的标准时间戳对应控制步，`timing` 是相对回合起点的拍摄、可用、观测和动作生效时刻（秒），首帧可为负。步进采集的耗时不能作为真实延迟使用。
- 训练前对每种本体核对 `actual_control`、控制频率、相机和列布局。官方 qpos 使用原生传感器名与从 0 开始编号的关节、动作列。StarVLA 格式校验动作和三列本体状态的名称、顺序、类型及维度。仅通过本体描述校验的旧示范可同时省略两列辅助状态的名称。缺少这些信息的历史数据请从原始轨迹重新导出。已有权重的读取不需要重新导出训练数据。
- 训练前检查 `meta/replay.jsonl`。带有版本信息的数据会额外核对控制步、帧号、同帧拍摄和可用时间、相机状态、控制先后与实际输入状态。图像晚到时，若曝光与某个控制步同刻，还会回查该步的本体状态。使用缺少版本号的早期数据时，加载器发出警告。需要完整校验时请重新采集或从原生归档导出。按初态种子分组留出验证回合，同源副本不能跨集合，动作窗口不跨回合。统计量只看训练行。模型输入顺序、状态、动作、采样频率及归一化约定写入 `datasets.vla_data.policy_spec`。两种模型都读 RGB 和本体状态，指令只做来源记录。
- `--video-cache-mb` 是每个读取进程所有视角的解码图像预算，默认 512 MiB。能装下时每片顺序解码一次，否则按时间戳定位、分块解码、逐出最久未用的块。状态和动作等表格仍常驻内存，加载进程数乘以图像预算只是部分开销。随机读取频繁时可提高预算，小数据优先用 `--workers 0`。预训练 ResNet18 需要本地缓存或允许下载。
- ACT 使用均值和标准差，动作与状态尺度下限为 0.01。DiffusionPolicy 的动作使用训练范围中点和半宽，验证使用固定噪声流，闭环按回合种子独立生成噪声。两种策略都在解码前反归一化动作。
- 训练复用 StarVLA 的 VLATrainer、Accelerate 和训练状态管理。完整配置及切分、统计量见 `config.yaml`。训练损失、梯度、取数和模型耗时见 `metrics.jsonl`。验证在推理模式下计算留出集归一化动作 L1。此例只支持单进程训练。最低误差权重按步数保存为 `best_loss_step_<步数>.pt`。`validation.jsonl` 原子提交验证记录，`best_loss.json` 的 `model` 指向当前最佳文件，续训时按最近完整断点重建索引。末步权重为 `final_model/pytorch_model.pt`，加载时保留相邻的配置目录结构。缺少独立训练配置或控制器元数据的早期 `act.pt` 不再加载，请用当前配方重新训练。
- 续训使用原始训练命令附加 `--resume`，保留原定总步数。可用 `--stop-after N` 提前保存并退出，恢复时去掉该参数。只有 `checkpoints/steps_*_state/complete.json` 已发布的断点才能恢复。不要同时写入同一实验。
- `--checkpoint` 与 `--select-from` 会忽略 YAML 中的脚本专家及其 `per_cell`、`attempts`、`teleop_port`、`teleop_input`。命令行同时指定模型和专家参数时会报错。
- `--select-from` 用相同验证种子比较周期权重与最低 L1 权重，成功数相同时优先验证 L1 较低者。同一步优先用带完整标记的周期权重。历史 `best_loss.pt` 没有可靠的步数绑定，筛选时跳过，仍可用 `--checkpoint` 显式加载。筛选强制逐回合重建场景。单模型评测默认也重建，只有复现旧重置条件时才在 YAML 指定 `reset_options: {reconfigure: false}`。总配置记录 `select_from`，每个 `step_*/config.json` 记录实际评测的 `checkpoint`。只在独立测试种子上报告最终成绩。测试同一权重时建议分别跑 step 与 realtime_async。关节模式训练和评测须使用对应控制器及动作长度。

## 产物与复核

单次运行默认写入 `playground/Checkpoints/experiments/maniskill_*`。上面的示例用 `--output` 将采集日志、ACT 权重和回测结果分别写入同一实验下的 `collect/`、`act/` 和 `eval/`。config.json 记录运行参数，results.json 按完成的回合更新。每回合的 MP4 左边为外部视角，右边为腕部视角。对应 JSON 中 camera、inference 和 control 使用同一单调时钟，source=-1 表示该步没有可用策略动作。physics_overruns 统计物理步晚于 2 ms 预算的次数，control_overruns 统计超过 20 ms 控制截止时间的次数（按默认频率）。requests、accepted、expired 分别记录发起的请求数、已接收的动作块数及过期的预测样本数。inference_ms 统计已接收请求的耗时（含注入延迟）。image_age_ms 统计观测时图像的年龄，action_image_age_ms 统计手臂接受目标时其来源图像的年龄，排除等待与手臂拒绝。首帧也计入 frames，dropped 统计渲染进程繁忙时主动跳过的快照。

### 如何看时序

- `config.json` 的 `timing_sources` 记录时序字段来源。每个回合的 `stats.action_spec` 包含有效块长、动作频率、预测维度、覆盖秒数和采样方式。逐步查看 `control[].source` 与 `action_index`，可定位到请求控制步和块内第几项。无可用动作时分别为 −1 和 `null`。
- `requests` 列出每次实际请求，`missed` 记录错过的计划请求，原因包括工作线程繁忙 `busy`、同步首项优先 `first_action` 和外部调用跳步 `skipped_control`。`stats.request_slots = requests + missed_requests`，其中右侧两项是统计计数。按控制环结束时刻划分 `completed_requests` 和 `inflight_at_end`。已完成但未被轮询的结果也可能没有采用。发起率、完成率和手臂采用率 `requested_hz`、`completed_hz`、`applied_hz` 均以仿真秒数为分母。
- 墙钟模式的 `physics.started` 和 `ended` 可用于重算物理步间隔与耗时。控制步结束超过计划截止时刻的部分记入 `control_late_ms`。另存物理、控制、相机和请求的实际间隔分位数。比较 CPU 开销时用 `cpu_control_s / wall_seconds` 估计控制线程占用的逻辑核数，`cpu_process_s` 含进程内其他线程，不含独立渲染进程。
- `queue_ms` 从提交到工作线程开始，统计控制环结束前完成的请求。后续注入、计算和采用的统计样本范围不同，不能直接把各段的 p95 相加。
- `control` 中的 `observed`、`issued`、`applied`、`end` 分别记录观测就绪、选出动作、该动作对应的第一个物理步即将开始、控制周期计算完成的时刻。此前版本的 `applied` 对应现在的 `issued`。新采集的 LeRobot 数据仍保留原有字段，跨版本分析时注意 `applied_s` 的含义变化。
- `physics_late_ms` 是物理步结束超过截止时间的时长，`action_late_ms` 是动作首个物理步相对计划开始时间的延迟。准时计为零。两者分别统计 p50、p95、p99 和最大值。
- `camera` 中的 `captured`、`rendered`、`available` 分别记录开始取快照、写完共享内存、主进程拿到图像的时刻。`render_ms` 与 `camera_ms` 均从开始取快照计时，分别到后两个时刻为止，排除首帧。用 `(episode_id, frame_id)` 对应 `control` 与 `camera`，检查 `frame_tick == camera.tick` 和 `available <= observed`，再计算 `observed - captured`，可以得到控制步真正使用的图像年龄。
- `skipped_frames` 记录繁忙时跳过的请求。按 `latest` 对齐时，`state_tick` 对应控制时刻。按 `aligned` 对齐时，`state_tick == frame_tick`。控制保护始终用最新实测状态。每步分别记录 `terminated` 和 `truncated`，完成任务看 `stats.success`。
- `delay_elapsed_ms` 为实际注入等待，`policy_ms` 为调用策略和转换输出的时间。每块只取第一次被手臂接受的控制步，`ready_to_apply_ms` 从输出校验完成计时，`infer_to_apply_ms` 从工作线程开始处理计时，均截至该步的 `applied`。这两个指标不测量关节到达目标的时间。
- `dispatched_steps` 和 `dispatched_chunks` 统计队列下发的步数和块数。启用保护时，前者等于 `accepted_arm_targets` 与 `gripper_only_steps` 之和。若只下发了夹爪命令，日志保留原 `source` 并标记 `arm_rejected`。
- `applied_chunks` 只计手臂至少接受了一步的块，`unused_chunks` 包括整块过期或手臂全部拒绝的已接收块，`unaccepted` 为回合结束时仍未接收的请求数。可用 `runtime.inference_stats(trace["inference"], trace["control"])` 重算。旧记录缺少拒绝标记时按非负来源统计，无法追溯未记录的拒绝。
- 对照同步与异步时，用相同的初始种子、频率、动作块长度和推理延迟，比较 `holds`、`inference[].expired`、图像年龄和任务成功率。先确认时钟超时和跳帧情况，避免把机器负载波动当作算法差异。

```bash
"$PY" -m pytest -q tests/test_maniskill_*.py

# 已准备好规划环境和 PiPER X 资产的仿真机，还可验证官方录制、重放与转换。
STARVLA_TEST_PHYSICS=1 STARVLA_TEST_PLANNER=1 "$PY" -m pytest -q tests/test_maniskill_*.py

# 需要已安装的 PiPER X 资产和仿真机。隔离调度因素，三种模式复用同一组动作。
STARVLA_TEST_PHYSICS=1 "$PY" -m pytest -q tests/test_maniskill_integration.py -k "mode_identical_physics or host_readback"
```

物理测试比较三种配置下的控制器类名、逐步本体状态和方块位置，并验证末步成功。读回测试对两种本体运动中的前视与腕部画面做逐像素对照。[独立渲染与插件](../../../tests/test_maniskill_backend.py)另测双进程一致性、外部插件和示范回放。实时超时与异步动作替换另用 `run` 实测。
