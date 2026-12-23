#!/usr/bin/env bash
# From an activated StarVLA environment. Selection uses physical nvidia-smi indices.
set -eo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$here/../../../../.."
if [[ -n "${GPU:-}" ]]; then
    IFS=, read -ra ids <<< "$GPU"
    uuids=()
    for id in "${ids[@]}"; do
        uuids+=("$(nvidia-smi -i "$id" --query-gpu=uuid --format=csv,noheader)")
    done
    CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${uuids[*]}")
    export CUDA_VISIBLE_DEVICES
    echo "Physical GPU $GPU -> $CUDA_VISIBLE_DEVICES"
fi
: "${CUDA_VISIBLE_DEVICES:?Set GPU=2 or GPU=0,2 or CUDA_VISIBLE_DEVICES}"
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
export STARVLA_DISABLE_DEEPSPEED=1 PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1
export STARVLA_DISTRIBUTED_TIMEOUT=${STARVLA_DISTRIBUTED_TIMEOUT:-1800}
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
run=${RUN_ID:-lingbot_v2_robotwin_$(date +%Y%m%d_%H%M%S)_$$}
args=(starVLA/training/train_starvla.py --config_yaml "$here/lingbot_v2_robotwin.yaml" --run_id "$run")
echo "StarVLA run $run on ${#devices[@]} GPU(s)"
if [[ ${#devices[@]} -gt 1 ]]; then
    exec python -u -m torch.distributed.run --standalone --nproc_per_node="${#devices[@]}" "${args[@]}" "$@"
fi
exec python -u "${args[@]}" "$@"
