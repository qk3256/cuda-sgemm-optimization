#!/usr/bin/env bash
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
OUT="$HERE/artifacts"
NVCC=/usr/local/cuda-12.4/bin/nvcc
CUOBJDUMP=/usr/local/cuda-12.4/bin/cuobjdump
NVDISASM=/usr/local/cuda-12.4/bin/nvdisasm
mkdir -p "$OUT"

COMMON=(-O3 -DNDEBUG -std=c++17 -gencode arch=compute_80,code=sm_80 --generate-line-info -I"$HERE")

for v in none u1 u2 u4; do
  src="$HERE/variant_${v}.cu"
  "$NVCC" "${COMMON[@]}" -DOUTER_DEVICE_ONLY -ptx "$src" -o "$OUT/${v}.ptx"
  "$NVCC" "${COMMON[@]}" -DOUTER_DEVICE_ONLY -Xptxas=-v,-warn-spills \
    -cubin "$src" -o "$OUT/${v}.cubin" 2>"$OUT/${v}.ptxas.txt"
  "$CUOBJDUMP" --dump-resource-usage "$OUT/${v}.cubin" >"$OUT/${v}.resources.txt"
  "$CUOBJDUMP" --dump-sass "$OUT/${v}.cubin" >"$OUT/${v}.cuobjdump.sass"
  "$NVDISASM" --print-line-info "$OUT/${v}.cubin" >"$OUT/${v}.nvdisasm.sass"
  "$NVDISASM" --print-line-info --print-life-ranges "$OUT/${v}.cubin" >"$OUT/${v}.life.sass"
done

"$NVCC" "${COMMON[@]}" \
  "$HERE/variant_none.cu" "$HERE/variant_u1.cu" \
  "$HERE/variant_u2.cu" "$HERE/variant_u4.cu" \
  "$HERE/outer_bk_bench.cu" -lcublas -o "$OUT/outer_bk_bench"

echo "Artifacts written to $OUT"
