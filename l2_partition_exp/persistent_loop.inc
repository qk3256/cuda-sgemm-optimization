  unsigned sm;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  const int group = group_by_sm[sm];
  const int queue = use_groups ? group : 0;
  const int begin = queue == 1 ? split : 0;
  const int end = use_groups && queue == 0 ? split : tile_count;
  const int group_width = (M / BM) * CTA_GROUP_N;
  __shared__ int task;
  __shared__ __align__(16) float As[2 * BK * BM];
  __shared__ __align__(16) float Bs[2 * BK * BN];
  for (;;) {
    if (tid == 0) {
      const unsigned ticket = atomicAdd(queue_counters + queue * 32, 1u);
      task = ticket < unsigned(end - begin) ? task_order[begin + ticket] : -1;
    }
    __syncthreads();
    const int linear = task;
    if (linear < 0) return;
    const int grouped_x = linear % group_width;
    const int block_m = grouped_x / CTA_GROUP_N;
    const int block_n = (linear / group_width) * CTA_GROUP_N + grouped_x % CTA_GROUP_N;
