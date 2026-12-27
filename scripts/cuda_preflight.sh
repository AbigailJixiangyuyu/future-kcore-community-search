#!/usr/bin/env bash
# 本机实验前预检。默认选择物理 GPU 0，可用 CUDA_VISIBLE_DEVICES 指定单个数字。
# 检查后进程退出，不保留 GPU，也不启动实验。
set -euo pipefail
cd -P "$(dirname "$(realpath "$0")")/.."
python_bin="$PWD/.venv/bin/python"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=2
if ! [[ "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+$ ]]; then
    echo '请用 CUDA_VISIBLE_DEVICES 指定一张物理卡的编号，例如 0。' >&2
    exit 2
fi
gpu="$CUDA_VISIBLE_DEVICES"
gpu_uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
check_idle() {
    local pids
    pids=$(nvidia-smi -i "$gpu_uuid" --query-compute-apps=pid --format=csv,noheader,nounits) || return 1
    if [[ -n "$pids" ]]; then
        printf 'GPU %s 已有计算进程，PID 为 %s，未通过独占检查。\n' "$gpu" "$pids" >&2
        return 1
    fi
}
check_idle
"$python_bin" -B scripts/cuda_startup.py preflight "$gpu_uuid"
check_idle
printf 'GPU %s 预检通过，正式进程请沿用 CUDA_VISIBLE_DEVICES=%s 和 --device cuda:0。\n' "$gpu" "$gpu"
