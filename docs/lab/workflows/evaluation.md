# LIBERO 仿真评测

[研究导航](../README.md) · [选择环境](../infrastructure.md) · [30K 实验](../experiments/libero-2b.md) · [官方说明](../../../examples/simBenchmarks/LIBERO/README.md)

以下使用 SYSU 的 30K 权重，命令从仓库根目录执行。先检查 GPU，示例卡号 0 按分配修改。5880 要换成本机实际存在的 checkpoint，并核对其配置和数据统计。

## OpenPI 转换权重的评测和录像

转换版 π₀.₅ 使用[专用客户端](../../../examples/simBenchmarks/LIBERO/eval_files/openpi/eval_starvla_openpi_client.py)和[对应模型服务](../../../examples/simBenchmarks/LIBERO/eval_files/openpi/README.md)，双方都选 `--model-source openpi`。下方的 2B 命令适用于 QwenGR00T。

- 之前的 OpenPI 客户端只保存日志和结果。加入录像后，指定 `--result-json <本次目录>/<套件名>.json` 时默认在同目录的 `videos/<套件名>/` 保存主视角 MP4，10 fps，包括最后一帧。关闭录像使用 `--no-save-video`。未指定结果路径时不录制。
- 文件名如 `task_01_episode_03_success.mp4`，任务和回合从 1 开始编号，失败后缀为 `failure`。每次重测使用新目录，避免覆盖。套件结束时核对视频数与 JSON 中的 `total_episodes`。
- 客户端默认只测一个任务一次。每套完整测试 10 个任务、每任务 10 次需指定 `--max-tasks 10 --num-trials 10`。单独为四套生成 JSON，按实际完成数汇总。

## 快速检查一个套件

在同一主机开两个终端，分别激活训练环境和仿真环境。两边各执行一次以下设置。

```bash
export CKPT="$PWD/playground/Checkpoints/qwen3vl_2b_libero_full_20261215_142900/checkpoints/steps_30000_pytorch_model.pt"
export PORT=6694
test -s "$CKPT"
```

终端一使用训练环境启动模型服务。

```bash
STARVLA_DIR="$PWD" GPU_ID=0 bash examples/simBenchmarks/LIBERO/eval_files/run_policy_server.sh
```

终端二使用仿真环境，每个任务试一次，共 10 次。视频写入运行目录的 `results/libero_spatial/`，重复测试前保留需要的视频。结束后在终端一按 Ctrl+C 关闭服务。

```bash
TASK_SUITE_NAME=libero_spatial NUM_TRIALS_PER_TASK=1 \
  bash examples/simBenchmarks/LIBERO/eval_files/eval_libero.sh
```

## 完整评测四套任务

只开一个终端，激活 **LIBERO 仿真环境**。自动脚本为每套任务启动模型服务和客户端，分别调用训练与仿真解释器。每套 10 个任务，每任务 50 次，共 2,000 次，评测脚本默认 seed 为 7。

`9a976af` 的[自动脚本](../../../examples/simBenchmarks/LIBERO/eval_files/auto_eval_scripts/auto_eval_libero.sh)写死了默认参数，同步调用[子脚本](../../../examples/simBenchmarks/LIBERO/eval_files/auto_eval_scripts/eval_libero_parall.sh)后还读取了无效的 `$!`。下例保留官方串行顺序，把参数和输出路径调整写入本轮评测目录内的脚本副本，保护已有的日志和视频。升级后先复核脚本。已验证调度与端口分配，完整 GPU 评测待跑。

```bash
(
  set -eo pipefail
  GPU_ID=0
  BASE_PORT=16450
  run="$PWD/playground/Checkpoints/qwen3vl_2b_libero_full_20261215_142900"
  export CKPT="$run/checkpoints/steps_30000_pytorch_model.pt"
  export STARVLA_DIR="$PWD"
  export starVLA_python="$STARVLA_PYTHON" LIBERO_python="$LIBERO_PYTHON"
  test -s "$CKPT" && test -s "$run/config.yaml" && test -s "$run/dataset_statistics.json" || exit 1
  test -x "$starVLA_python"
  test -x "$LIBERO_python"
  test -d "$LIBERO_HOME/libero"
  src=examples/simBenchmarks/LIBERO/eval_files/auto_eval_scripts
  auto="$src/auto_eval_libero.sh"
  child="$src/eval_libero_parall.sh"
  for key in CKPT_LIST GPU_LIST BASE_PORT SCRIPT_PATH; do
    grep -q "^$key=" "$auto"
  done
  grep -q '^model_root=' "$child"
  for port in $(seq "$BASE_PORT" "$((BASE_PORT + 3))"); do
    busy=$(ss -H -ltn "sport = :$port")
    if [[ -n "$busy" ]]; then
      echo "端口 $port 已占用，请更换 BASE_PORT" >&2
      exit 1
    fi
  done
  EVAL_OUT=$(mktemp -d "$run/eval_$(date +%Y%m%d_%H%M%S)_XXXXXX")
  export EVAL_OUT
  echo "本次输出 $EVAL_OUT"
  sed 's|^model_root=.*|model_root="$EVAL_OUT"|' "$child" > "$EVAL_OUT/suite.sh"
  sed -e 's|^SCRIPT_PATH=.*|SCRIPT_PATH="$EVAL_OUT/suite.sh"|' \
      -e 's/^CKPT_LIST=(/CKPT_LIST=("$CKPT"/' \
      -e "s/^GPU_LIST=.*/GPU_LIST=($GPU_ID)/" \
      -e "s/^BASE_PORT=.*/BASE_PORT=$BASE_PORT/" \
      -e '/^ *pids+=/d' "$auto" > "$EVAL_OUT/auto.sh"
  bash "$EVAL_OUT/auto.sh"
)
```

## 核对结果与排障

- 本次输出在终端打印的 `<run>/eval_<时间>_<随机后缀>/`。其下 `logs/<suite>/` 存放日志，`videos/<suite>/` 存放视频。直接运行原版子脚本会写到 `<run>/logs/` 和 `<run>/videos/`。
- 逐套核对 `# episodes completed so far: 500`、成功次数和最后的 `Total success rate`。四套完成后才取四个成功率的算术平均值。若中断，记录完成数和原因，避免混合不同轮次的结果。
- 若持续等待服务，先核对服务端加载错误、两端端口和 `ss -ltn`。手动流程默认 6694，自动流程示例从 16450 开始。中断后用 `ps -u "$USER" -o pid,args | grep '[s]erver_policy.py'` 核查自己的权重和端口，避免误停其他任务。
- 仿真渲染异常先检查 `LIBERO_HOME` 和 Mesa，见[环境维护](../infrastructure.md)。
