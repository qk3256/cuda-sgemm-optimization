#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
kernel=${1:?Pass src/kernels/19_kernel_cutlass_register_pipeline.cuh}
cuda=${CUDA_PATH:-/usr/local/cuda-12.4}
out="$here/generated"
mkdir -p "$out"
cp "$kernel" "$out/original_gemm.cuh"
awk -v schedule="$here/persistent_loop.inc" '
  /^namespace cutlass_register_pipeline \{/ {
    print "namespace persistent_gemm {"
    next
  }
  /^void sgemmCutlassRegisterPipeline\(/ {
    in_kernel=1
    print
    next
  }
  in_kernel && /const float \*B, float \*C\) \{/ {
    sub(/float \*C\) \{/, "float *C, const int *group_by_sm, const int *task_order,")
    print
    print "                                 unsigned *queue_counters, int split, int tile_count, bool use_groups) {"
    next
  }
  in_kernel && /^  int block_m = blockIdx.y;/ {
    while ((getline line < schedule) > 0) print line
    close(schedule)
    skipping=1
    next
  }
  skipping && /^  const int c_row/ { skipping=0 }
  skipping { next }
  in_kernel && /__shared__ __align__\(16\) float [AB]s/ { next }
  in_kernel && /^}$/ {
    print "    __syncthreads();"
    print "  }"
    in_kernel=0
  }
  /^} \/\/ namespace cutlass_register_pipeline/ {
    print "} // namespace persistent_gemm"
    next
  }
  { print }
' "$kernel" > "$out/persistent_gemm.cuh"
grep -q 'atomicAdd(queue_counters' "$out/persistent_gemm.cuh"
grep -q 'bool use_groups)' "$out/persistent_gemm.cuh"
"$cuda/bin/nvcc" -O3 -DNDEBUG -std=c++17 --generate-code=arch=compute_80,code=sm_80 \
  --generate-line-info -Xptxas=-v,-warn-spills -I"$out" "$here/gemm_bench.cu" \
  -lcublas -o "$here/gemm" 2>"$here/p2_ptxas.log"
"$cuda/bin/cuobjdump" --dump-resource-usage "$here/gemm" > "$here/p2_resources.log"
