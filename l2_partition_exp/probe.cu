#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

#define CHECK(expr) do { \
  const auto status = (expr); \
  if (status != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(status)); \
    std::exit(1); \
  } \
} while (0)

constexpr int kNodes = 64;
constexpr int kLine = 128;
constexpr int kIdLimit = 1024;
constexpr int kProbeShared = 96 * 1024;
constexpr int kProbeCount = 8;
constexpr size_t kEvictionBytes = 256ull << 20;

__device__ __forceinline__ unsigned smid() {
  unsigned value;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(value));
  return value;
}

__device__ __forceinline__ uint64_t next_link(uint64_t pointer) {
  uint64_t next;
  asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(next) : "l"(pointer) : "memory");
  return next;
}

__device__ __forceinline__ uint64_t clock_after(uint64_t pointer) {
  uint64_t value = 0;
  asm volatile("{ .reg .pred valid; setp.ne.u64 valid, %1, 0; "
               "@valid mov.u64 %0, %%clock64; }"
               : "+l"(value) : "l"(pointer) : "memory");
  return value;
}

__device__ __forceinline__ uint64_t walk(uint64_t pointer) {
#pragma unroll 8
  for (int i = 0; i < kNodes; ++i) pointer = next_link(pointer);
  return pointer;
}

__global__ void discover(int* seen) {
  if (threadIdx.x == 0) atomicAdd(seen + smid(), 1);
}

__global__ void init_evict(uint4* data, size_t count) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += size_t(gridDim.x) * blockDim.x) {
    unsigned x = unsigned(i) * 747796405u + 2891336453u;
    x ^= x >> 13;
    data[i] = make_uint4(x, x * 277803737u, x ^ 0x168a236bu, x + unsigned(i));
  }
}

__global__ void evict(const uint4* data, size_t count, unsigned* sink) {
  unsigned accum = 0;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += size_t(gridDim.x) * blockDim.x) {
    uint4 x;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
                 : "l"(data + i));
    accum ^= x.x ^ x.y ^ x.z ^ x.w;
  }
  if (threadIdx.x == 0) sink[blockIdx.x] = accum;
}

struct Result {
  int warm;
  int measure;
  uint64_t warm_cycles;
  uint64_t first;
  uint64_t second;
  uint64_t subsequent;
  uint64_t end;
};

__global__ void probe(int target, uint64_t pointer, Result* result, bool warm) {
  if (threadIdx.x != 0 || smid() != unsigned(target)) return;
  if (atomicCAS(warm ? &result->warm : &result->measure, -1, target) != -1) return;
  const uint64_t start = clock_after(pointer);
  const uint64_t after_first = walk(pointer);
  const uint64_t first_end = clock_after(after_first);
  const uint64_t after_second = walk(after_first);
  const uint64_t second_end = clock_after(after_second);
  if (warm) {
    result->warm_cycles = first_end - start;
    return;
  }
  uint64_t end = after_second;
#pragma unroll 1
  for (int i = 0; i < 4; ++i) end = walk(end);
  const uint64_t finish = clock_after(end);
  result->first = first_end - start;
  result->second = second_end - first_end;
  result->subsequent = finish - second_end;
  result->end = end;
}

struct Job { int ref; int dst; int chain; int repeat; };

int main(int argc, char** argv) {
  cudaDeviceProp prop{};
  CHECK(cudaGetDeviceProperties(&prop, 0));
  if (prop.major != 8 || prop.minor != 0) {
    std::fprintf(stderr, "expected SM80, found %s\n", prop.name);
    return 2;
  }
  const int sm_count = prop.multiProcessorCount;
  std::fprintf(stderr, "%s CC=%d.%d SMs=%d L2=%d bytes\n",
               prop.name, prop.major, prop.minor, sm_count, prop.l2CacheSize);
  int* d_seen;
  CHECK(cudaMalloc(&d_seen, sizeof(int) * kIdLimit));
  CHECK(cudaMemset(d_seen, 0, sizeof(int) * kIdLimit));
  discover<<<sm_count * 64, 32>>>(d_seen);
  std::vector<int> seen(kIdLimit), ids;
  CHECK(cudaMemcpy(seen.data(), d_seen, seen.size() * sizeof(int), cudaMemcpyDeviceToHost));
  CHECK(cudaFree(d_seen));
  for (int id = 0; id < kIdLimit; ++id) if (seen[id]) ids.push_back(id);
  std::fprintf(stderr, "Observed %zu of %d SM IDs:", ids.size(), sm_count);
  for (auto id : ids) std::fprintf(stderr, " %d", id);
  std::fputc('\n', stderr);
  if (int(ids.size()) != sm_count) return 3;
  if (argc > 1 && std::string(argv[1]) == "discover") return 0;

  const int seed = argc > 1 ? std::atoi(argv[1]) : 20261204;
  const int repeats = argc > 2 ? std::atoi(argv[2]) : 3;
  const int ref_count = argc > 3 ? std::atoi(argv[3]) : 8;
  const size_t eviction_bytes = argc > 4 ? (size_t(std::atoi(argv[4])) << 20) : kEvictionBytes;
  if (repeats < 1 || ref_count < 2 || ref_count > sm_count ||
      eviction_bytes < size_t(prop.l2CacheSize) * 2) return 2;
  std::mt19937 rng(seed);
  auto refs = ids;
  std::shuffle(refs.begin(), refs.end(), rng);
  refs.resize(ref_count);
  std::sort(refs.begin(), refs.end());
  std::fprintf(stderr, "Reference SMs:");
  for (auto ref : refs) std::fprintf(stderr, " %d", ref);
  std::fprintf(stderr, "; eviction bytes=%zu\n", eviction_bytes);

  constexpr int arena_bytes = 2 * 1024 * 1024;
  constexpr int offsets[] = {0x0000, 0x2000, 0x9e000, 0x1a4000};
  std::vector<void*> arenas(2);
  std::vector<uint64_t> starts(kProbeCount);
  for (int arena = 0; arena < 2; ++arena) {
    CHECK(cudaMalloc(&arenas[arena], arena_bytes));
    std::vector<uint64_t> host(arena_bytes / sizeof(uint64_t), 0);
    const auto base = reinterpret_cast<uint64_t>(arenas[arena]);
    for (int offset_id = 0; offset_id < 4; ++offset_id) {
      std::vector<int> order(kNodes);
      std::iota(order.begin(), order.end(), 0);
      std::shuffle(order.begin(), order.end(), rng);
      const int offset = offsets[offset_id];
      for (int i = 0; i < kNodes; ++i) {
        host[(offset + order[i] * kLine) / sizeof(uint64_t)] =
            base + offset + order[(i + 1) % kNodes] * kLine;
      }
      starts[arena * 4 + offset_id] = base + offset + order[0] * kLine;
    }
    CHECK(cudaMemcpy(arenas[arena], host.data(), arena_bytes, cudaMemcpyHostToDevice));
  }

  std::vector<Job> jobs;
  for (int chain = 0; chain < kProbeCount; ++chain) {
    for (int r = 0; r < repeats; ++r) {
      for (int dst : ids) {
        jobs.push_back({-1, dst, chain, r});
        for (int ref : refs) jobs.push_back({ref, dst, chain, r});
      }
    }
  }
  std::shuffle(jobs.begin(), jobs.end(), rng);
  uint4* eviction;
  unsigned* sink;
  Result* records;
  CHECK(cudaMalloc(&eviction, eviction_bytes));
  CHECK(cudaMalloc(&sink, sizeof(unsigned) * sm_count * 8));
  CHECK(cudaMalloc(&records, jobs.size() * sizeof(Result)));
  CHECK(cudaMemset(records, 0xff, jobs.size() * sizeof(Result)));
  init_evict<<<sm_count * 8, 256>>>(eviction, eviction_bytes / sizeof(uint4));
  CHECK(cudaFuncSetAttribute(probe, cudaFuncAttributeMaxDynamicSharedMemorySize, kProbeShared));
  CHECK(cudaDeviceSynchronize());

  std::puts("seed,arena,chain,addr_offset,repeat,ref_sm,target_sm,actual_warm,"
            "actual_target,warm_cycles_per_load,first_cycles_per_load,"
            "second_cycles_per_load,repeat_cycles_per_load,valid");
  std::vector<Result> batch(128);
  for (size_t start_job = 0; start_job < jobs.size(); start_job += batch.size()) {
    const size_t end_job = std::min(jobs.size(), start_job + batch.size());
    for (size_t i = start_job; i < end_job; ++i) {
      const auto j = jobs[i];
      evict<<<sm_count * 8, 256>>>(eviction, eviction_bytes / sizeof(uint4), sink);
      if (j.ref >= 0)
        probe<<<sm_count * 4, 32, kProbeShared>>>(j.ref, starts[j.chain], records + i, true);
      probe<<<sm_count * 4, 32, kProbeShared>>>(j.dst, starts[j.chain], records + i, false);
    }
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(batch.data(), records + start_job,
                     (end_job - start_job) * sizeof(Result), cudaMemcpyDeviceToHost));
    for (size_t i = start_job; i < end_job; ++i) {
      const auto j = jobs[i];
      const auto v = batch[i - start_job];
      const bool valid = v.warm == j.ref && v.measure == j.dst && v.end == starts[j.chain];
      std::printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%d\n",
                  seed, j.chain / 4, j.chain, offsets[j.chain % 4], j.repeat, j.ref,
                  j.dst, v.warm, v.measure,
                  j.ref >= 0 && valid ? double(v.warm_cycles) / kNodes : -1.,
                  valid ? double(v.first) / kNodes : -1.,
                  valid ? double(v.second) / kNodes : -1.,
                  valid ? double(v.subsequent) / (4 * kNodes) : -1., int(valid));
    }
    std::fflush(stdout);
  }
  CHECK(cudaFree(records));
  CHECK(cudaFree(sink));
  CHECK(cudaFree(eviction));
  for (auto arena : arenas) CHECK(cudaFree(arena));
}
