#!/usr/bin/env bash
# One local model server and one RoboTwin client. Pass the evaluation flags to the client.
set -eo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../../../../.." && pwd)
work=${STARVLA_WORK:-$(cd "$repo/../.." && pwd)}
port=${PORT:-18352}
model_python=${MODEL_PYTHON:-$work/.venvs/starVLA/bin/python}
sim_python=${SIM_PYTHON:-$work/.venvs/robotwin/bin/python}
sim_root=${ROBOTWIN_PATH:-$work/projects/RoboTwin}
cd "$repo"
ckpt=${CHECKPOINT:-$repo/playground/Checkpoints/lingbot_v2_robotwin_starvla/checkpoints/model.safetensors}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$repo:$sim_root"
export PATH="$(dirname "$sim_python"):$PATH"
if [[ "${1:-}" == --help ]]; then
    echo "GPU=2 [PORT=18352] bash run_eval.sh [options] (port and output supplied by launcher)"
    exec "$sim_python" "$here/eval_robotwin.py" --help
fi
for f in "$model_python" "$sim_python" "$sim_root/script/eval_policy.py" "$ckpt"; do
    [[ -f "$f" ]] || { echo "Missing $f" >&2; exit 1; }
done
[[ -d "$sim_root/assets/objects" && -d "$sim_root/assets/embodiments" ]] || {
    echo "Missing RoboTwin objects or embodiments in $sim_root/assets" >&2; exit 1;
}
if [[ -n "${GPU:-}" ]]; then
    CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)
    export CUDA_VISIBLE_DEVICES
fi
: "${CUDA_VISIBLE_DEVICES:?Set GPU to one physical GPU index or specify CUDA_VISIBLE_DEVICES}"
out=${OUTPUT_DIR:-$repo/playground/Checkpoints/lingbot_v2_robotwin_starvla/eval_$(date +%Y%m%d_%H%M%S)_$$}
mkdir -p "$(dirname "$out")"
mkdir "$out"
out=$(cd "$out" && pwd)
echo "Output: $out"
echo "Device: $CUDA_VISIBLE_DEVICES, port: $port"
"$sim_python" - "$port" <<'PY'
import socket, sys
with socket.socket() as sock:
    sock.bind(("127.0.0.1", int(sys.argv[1])))
PY

: > "$out/server.log"
PYTHONPATH="$repo" PYTHONNOUSERSITE=1 \
    HF_HUB_OFFLINE=1 TRITON_CACHE_DIR="$work/cache/lingbot_v2/triton" \
    "$model_python" -u "$here/server.py" --checkpoint "$ckpt" --port "$port" > "$out/server.log" 2>&1 &
server=$!
cleanup() {
    kill "$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
echo "Loading checkpoint. See $out/server.log"
start=$SECONDS
until grep -q "server listening on" "$out/server.log"; do
    if ! kill -0 "$server" 2>/dev/null; then tail -n 25 "$out/server.log" >&2; exit 1; fi
    if (( SECONDS - start > 1800 )); then echo "Server startup timed out" >&2; exit 1; fi
    sleep 2
done
cd "$sim_root"
"$sim_python" -u "$here/eval_robotwin.py" "$@" --port "$port" --output "$out" 2>&1 | tee "$out/eval.log"
