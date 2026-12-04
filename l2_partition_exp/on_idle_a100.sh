#!/usr/bin/env bash
set -euo pipefail

gpu=${1:?Pass A100 UUID}
shift
if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -Fq "$gpu"; then
  printf 'A100 already has a compute process. Skipping this run.\n' >&2
  exit 3
fi
if [[ ${L2_NO_MPS:-0} == 1 ]]; then
  CUDA_VISIBLE_DEVICES="$gpu" "$@"
else
  runtime=$(mktemp -d)
  mkdir "$runtime/pipe"
  export CUDA_MPS_PIPE_DIRECTORY="$runtime/pipe"
  export CUDA_MPS_LOG_DIRECTORY="$runtime"
  CUDA_VISIBLE_DEVICES="$gpu" nvidia-cuda-mps-control -d
  trap 'printf "quit\n" | nvidia-cuda-mps-control' EXIT
  unset CUDA_VISIBLE_DEVICES
  "$@"
fi
