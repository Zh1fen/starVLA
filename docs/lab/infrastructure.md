# 运行环境与协作

[研究导航](README.md) · [训练](workflows/training.md) · [评测](workflows/evaluation.md)

## 选择机器

H200 本机和 A100 通过不同路径读写同一份代码、数据、权重和实验目录。两套 Python 环境都存放在 H200 上，各自使用独立的解释器、依赖和渲染配置，避免主机路径或系统库差异影响另一台机器。5880 独立存储，Git 只同步受版本管理的文件。

长任务登录后先开 `tmux new -s train` 或 `tmux new -s eval`。按 Ctrl+B 再按 D 离开，同一主机执行 `tmux attach -t train` 或 `tmux attach -t eval` 返回。SSH 别名和个人绝对路径保留在各自机器的本地配置中。

### A100 先挂载

在每个新 SSH 会话或 tmux 窗格运行 `~/.local/bin/h200-shell`，等新提示符出现后检查挂载。

```bash
df -h "$H200_ROOT"
```

确认来源为 `h200-storage:/data`，再进入挂载内的个人目录和 `projects/starVLA`。挂载失败时停止写入，在新会话恢复挂载。任务完成后才退出挂载会话。H200 和 5880 直接进入本机的 StarVLA 仓库。

### 激活环境

以下相对路径都从 **StarVLA 仓库根目录** 执行。按主机和用途只选一条。另开终端启动第二个进程时，重复该主机的准备步骤。

| 主机 | 训练或模型服务 | LIBERO 客户端或整套评测 |
| --- | --- | --- |
| H200 | `source ../../.venvs/h200/activate-starvla.sh` | `source ../../.venvs/h200/activate-libero.sh` |
| A100 | `source ../../.venvs/activate-starvla.sh` | `source ../../.venvs/activate-libero.sh` |
| 5880 | `source ../../../.venvs/activate-starvla.sh` | `source ../../../.venvs/activate-libero.sh` |

```bash
hostname
pwd
python -c 'import sys; print(sys.executable, sys.base_prefix)'
git status -sb
nvidia-smi
```

SYSU 训练解释器在相应激活脚本同级的 `starVLA/bin/python`，LIBERO 仿真在 `libero/bin/python`。5880 训练使用仓库内的 `.venv`，仿真使用个人目录下的 `.venvs/libero`。示例卡号都要按实际分配调整。

A100 的 [LingBot-VLA v2 / RoboTwin 2.0](experiments/lingbot-v2-robotwin.md) 使用独立仿真环境，入口为 `source ../../.venvs/activate-robotwin.sh`。激活后进入 RoboTwin，使用 `cd "$STARVLA_DIR"` 回到 StarVLA。模型端复用 A100 的 StarVLA 环境。若重建后缺少 HDF5 支持，在 StarVLA 环境执行 `uv pip install --python "$VIRTUAL_ENV/bin/python" h5py==3.16.0`。

## 资源位置

以下为 2026-12-21 可见的项目路径。链接存在只能说明资源入口可达，开始前还需检查所需文件。

| 相对仓库的路径 | H200 / A100 | 5880 |
| --- | --- | --- |
| `playground/Datasets/LEROBOT_LIBERO_DATA` | 有 | 有 |
| `playground/Datasets/LLaVA-OneVision-COCO` | 未部署 | 有 |
| `playground/Pretrained_models/Qwen3-VL-2B-Instruct` | 有 | 有 |
| `playground/Pretrained_models/Qwen3-VL-4B-Instruct` | 未见 | 有 |
| `playground/Checkpoints/` | [2B 微调 run](experiments/libero-2b.md)、[π₀.₅ 转换权重](experiments/pi05-libero.md) | 有 PI 相关模型，未见该 30K run |

## 产物归档

以下路径相对于 `playground/`。H200 和 A100 共用这些文件，切换机器时只需进入对应挂载点下的仓库。

| 内容 | 位置 |
| --- | --- |
| 原始模型与教师权重 | `Pretrained_models/<模型名>/`，SYSU 通过软链接访问共享权重 |
| 转换权重、正式训练 | `Checkpoints/<模型名或 run_id>/`，评测日志、视频和结果随对应模型保留 |
| 探索实验 | `Checkpoints/experiments/<实验名>/`，同一次实验按阶段建子目录 |
| 临时验证 | `Checkpoints/debug/lingbot_v2/` 保存短测和早期联调，`Checkpoints/debug/benchmark/` 保存环境与读写测试 |

SYSU 上原来的 `ms_p0_1408600_<阶段>` 已归入 `Checkpoints/experiments/ms_p0_1408600/<阶段>/`。例如，回测使用 `playground/Checkpoints/experiments/ms_p0_1408600/act/act.pt`。历史日志和配置保留运行时的旧路径。复现实验时用当前示例配方，并按上表指定归档后的权重位置。

## 维护环境

- 两个 SYSU 训练环境共用本地 `playground/sysu/pyproject.toml` 和 `uv.lock`。激活训练环境后用 `uv sync --locked --check` 检查。需要恢复时确认目标解释器、安装包和运行任务，再执行 `uv sync --locked`。5880 独立管理依赖。
- 在已激活的环境可执行 `uv pip check --python "$VIRTUAL_ENV/bin/python"`。H200 仿真依赖清单位于 `$STARVLA_WORK/cache/h200/libero-requirements.txt`。
- A100 使用 CUDA 12.3，H200 使用 CUDA 12.8。仿真默认用 OSMesa 做无头渲染。H200 曾因系统 Mesa 混用而崩溃，先确认激活脚本加载了 `.venvs/h200/osmesa/` 中配套的 libOSMesa 与 libglapi。保留对应的 `LIBERO_HOME`，使官方脚本能读取本机路径。

## 维护 Git 分支

H200 和 A100 共用一个工作区。在 H200 操作 Git 前，先确认变更不会影响两台机器上的任务。日常开发在 `zhanyifeng/dev`，`origin` 是个人 Fork，`upstream` 指向官方。完成推送后，在另一份干净的开发分支执行 `git pull --ff-only`。

需要同步官方并发布到 Fork 时，先检查 `git remote -v`、`git status -sb` 和本地提交。以下操作包含推送。发生分叉或冲突时先检查状态，处理后再继续。

```bash
(
  set -e
  test -z "$(git status --porcelain)" || { echo '请先处理工作区改动'; exit 1; }
  git switch zhanyifeng/dev
  git pull --ff-only
  git fetch upstream starVLA_dev
  git switch starVLA_dev
  git merge --ff-only upstream/starVLA_dev
  git push origin starVLA_dev
  git switch zhanyifeng/dev
  git merge starVLA_dev
  git push origin zhanyifeng/dev
)
```
