#!/usr/bin/env bash
# 单终端启动 StarVLA 策略服务和官方 RMBench 客户端。
set -eo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../../../.." && pwd)
root=$(realpath "${RMBENCH_PATH:-$repo/../RMBench}")
work=${STARVLA_WORK:-$(cd "$repo/../.." && pwd)}
sim=${SIM_PYTHON:-$work/.venvs/rmbench/bin/python}
model=${MODEL_PYTHON:-$work/.venvs/starVLA/bin/python}
server=$repo/examples/simBenchmarks/Robotwin/eval_files/lingbot_v2/server.py
ckpt=${CHECKPOINT:-$repo/playground/Checkpoints/lingbot_v2_robotwin_starvla/checkpoints/model.safetensors}
port=${PORT:-18362}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$repo:$root" PATH="$(dirname "$sim"):$PATH"
if [[ "${1:-}" == --help ]]; then
    echo "GPU=2 [PORT=18362] [MODEL_DEVICE=cpu] bash run_eval.sh [options] (port and output supplied by launcher)"
    exec "$sim" "$here/eval_rmbench.py" --help
fi
for f in "$model" "$sim" "$ckpt" "$server" "$root/scripts/eval_policy_xpolicylab.py" \
    "$root/assets/embodiments/aloha-agilex/curobo_right.yml" \
    "$root/assets/objects" "$root/assets/embodiments/aloha-agilex/curobo_left.yml"; do
    [[ -e "$f" ]] || { echo "Missing $f" >&2; exit 1; }
done
if [[ -n "${GPU:-}" ]]; then
    CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)
    export CUDA_VISIBLE_DEVICES
fi
: "${CUDA_VISIBLE_DEVICES:?Set GPU or CUDA_VISIBLE_DEVICES for SAPIEN}"
device=${MODEL_DEVICE:-cuda}
model_gpu=$CUDA_VISIBLE_DEVICES
if [[ "$device" == cpu ]]; then model_gpu=""; fi
out=${OUTPUT_DIR:-$repo/playground/Checkpoints/lingbot_v2_robotwin_starvla/eval_rmbench_$(date +%Y%m%d_%H%M%S)_$$}
ckpt=$(realpath "$ckpt")
out=$(realpath -m "$out")
cd "$root"
"$sim" - "$@" --port "$port" --output "$out" <<'PY'
import socket
from examples.simBenchmarks.RMBench.eval_files.eval_rmbench import parse_args
args = parse_args()
with socket.socket() as sock:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", args.port))
PY
mkdir -p "$(dirname "$out")"
mkdir "$out"
echo "RMBench output: $out"
cd "$repo"
CUDA_VISIBLE_DEVICES="$model_gpu" HF_HUB_OFFLINE=1 PYTHONPATH="$repo" \
    TRITON_CACHE_DIR="$work/cache/lingbot_v2/triton" OMP_NUM_THREADS="${MODEL_THREADS:-4}" \
    "$model" -u "$server" --checkpoint "$ckpt" --port "$port" --device "$device" > "$out/server.log" 2>&1 &
pid=$!
cleanup() {
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
start=$SECONDS
until grep -q 'server listening on' "$out/server.log"; do
    if ! kill -0 "$pid" 2>/dev/null; then tail -30 "$out/server.log" >&2; exit 1; fi
    if ((SECONDS - start > 1800)); then echo 'Server startup timed out' >&2; exit 1; fi
    sleep 2
done
cd "$root"
"$sim" -u "$here/eval_rmbench.py" "$@" --port "$port" --output "$out" 2>&1 | tee "$out/eval.log"
