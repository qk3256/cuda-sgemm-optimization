#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
gpu=${1:?Pass A100 UUID}
shift
sizes=("$@")
if [[ ${#sizes[@]} == 0 ]]; then sizes=(4 8 16 20 24 32 40 48 64); fi
ncu=${NCU_BIN:-/opt/nvidia/nsight-compute/2025.2.1/ncu}
metrics=lts__t_sector_hit_rate.pct,lts__t_sectors_op_read.sum,lts__t_sectors_op_read_lookup_hit.sum,dram__bytes_read.sum,lts__t_sectors_srcunit_ltcfabric_aperture_device_op_read.sum,lts__ltcfabric2lts_cycles_active.sum
metric_bases=${metrics//.sum/}
metric_bases=${metric_bases//.pct/}
out="$here/p1_prof"
mkdir -p "$out"
"$ncu" --query-metrics --query-metrics-mode suffix --chip ga100 --metrics "$metric_bases" \
  > "$out/queried_metrics.txt"
for size in "${sizes[@]}"; do
  for mode in 0 1 2 3; do
    stem="$out/${size}m_mode${mode}"
    L2_NO_MPS=1 bash "$here/on_idle_a100.sh" "$gpu" "$ncu" \
      --clock-control none --cache-control none --kernel-name regex:scan_l2 \
      --metrics "$metrics" --csv --log-file "$stem.csv" \
      "$here/bandwidth" "$here/p0_sm_map.csv" 12 1 "$size" "$mode" \
      > "$stem.app.log" 2>&1
    if grep -q 'ERR_NVGPUCTRPERM' "$stem.csv" "$stem.app.log"; then
      grep -h 'ERR_NVGPUCTRPERM' "$stem.csv" "$stem.app.log" >&2
      exit 4
    fi
  done
done
