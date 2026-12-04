#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#define CHECK(expr) do { \
  const auto status = (expr); \
  if (status != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(status)); \
    std::exit(1); \
  } \
} while (0)

constexpr int kIdLimit = 1024;
constexpr int kShared = 96 * 1024;
constexpr int kThreads = 256;
constexpr int kChunk = 8192 / sizeof(uint4);
constexpr int kPasses = 24;

__device__ __forceinline__ unsigned smid() {
  unsigned id;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
  return id;
}

__device__ __forceinline__ uint4 load_cg(const uint4* address) {
  uint4 x;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "l"(address) : "memory");
  return x;
}

__device__ __forceinline__ uint64_t clock_after(uint64_t value) {
  uint64_t ts = 0;
  asm volatile("{ .reg .pred valid; setp.ne.u64 valid, %1, 0; "
               "@valid mov.u64 %0, %%clock64; }"
               : "+l"(ts) : "l"(value) : "memory");
  return ts;
}

__global__ void init_buffer(uint4* data, size_t n, unsigned seed) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += size_t(gridDim.x) * blockDim.x) {
    unsigned x = unsigned(i) * 747796405u + seed * 2891336453u;
    x ^= x >> 13;
    data[i] = make_uint4(x | 1, x * 277803737u, x ^ 0x168a236bu, x + unsigned(i));
  }
}

__global__ void scrub(const uint4* data, size_t n, unsigned* sink) {
  unsigned value = 0;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += size_t(gridDim.x) * blockDim.x)
    value ^= load_cg(data + i).x;
  if (threadIdx.x == 0) sink[blockIdx.x] = value;
}

__global__ void init_links(uint4* data, const int* next, int chunks) {
  constexpr int nodes = 64;
  for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < chunks * nodes;
       j += gridDim.x * blockDim.x) {
    auto* block = data + size_t(j / nodes) * kChunk;
    auto* address = reinterpret_cast<uint64_t*>(block + (j % nodes) * (kChunk / nodes));
    *address = reinterpret_cast<uint64_t>(block + next[j % nodes] * (kChunk / nodes));
  }
}

// Two randomized, independent 4 KiB dependency chains per 8 KiB chunk.
__global__ void fingerprint(const uint4* data, int chunks, int target,
                            int* claimed, unsigned* times) {
  if (threadIdx.x != 0 || smid() != unsigned(target)) return;
  if (atomicCAS(claimed, 0, 1) != 0) return;
  for (int chunk = 0; chunk < chunks; ++chunk) {
    for (int half = 0; half < 2; ++half) {
      uint64_t ptr = reinterpret_cast<uint64_t>(data + size_t(chunk) * kChunk + half * (kChunk / 2));
      const auto t0 = clock_after(ptr);
#pragma unroll 8
      for (int hop = 0; hop < 32; ++hop) {
        asm volatile("ld.global.cg.u64 %0, [%0];" : "+l"(ptr) :: "memory");
      }
      times[chunk * 2 + half] = unsigned(clock_after(ptr) - t0) / 32;
    }
  }
}

__global__ void scan_l2(const uint4* data, const int* chunk_order, int chunks_per_group,
                        const int* worker_by_sm, int workers_per_group,
                        int* claimed, uint32_t* sums) {
  const int worker = worker_by_sm[smid()];
  if (worker < 0) return;
  __shared__ int mine;
  if (threadIdx.x == 0) mine = atomicCAS(claimed + worker, 0, 1) == 0;
  __syncthreads();
  if (!mine) return;
  const int group = worker / workers_per_group;
  const int rank = worker % workers_per_group;
  uint32_t accum = 0;
#pragma unroll 1
  for (int pass = 0; pass < kPasses; ++pass) {
    for (int i = rank; i < chunks_per_group; i += workers_per_group) {
      const int chunk = chunk_order[group * chunks_per_group + i];
#pragma unroll
      for (int q = 0; q < kChunk; q += kThreads) {
        auto v = load_cg(data + size_t(chunk) * kChunk + q + threadIdx.x);
        accum += v.x ^ v.y ^ v.z ^ v.w;
      }
    }
  }
  sums[worker * kThreads + threadIdx.x] = accum;
}

int main(int argc, char** argv) {
  if (argc != 4 && argc != 6) return 2;
  const int seed = std::stoi(argv[2]);
  const int repeats = std::stoi(argv[3]);
  const int requested_size = argc == 6 ? std::stoi(argv[4]) : 0;
  const int profile_mode = argc == 6 ? std::stoi(argv[5]) : -1;
  if (repeats < 1 || profile_mode < -1 || profile_mode > 3) return 2;
  cudaDeviceProp prop{};
  CHECK(cudaGetDeviceProperties(&prop, 0));
  if (prop.major != 8 || prop.minor != 0) return 2;

  auto* f = std::fopen(argv[1], "r");
  if (!f) return 2;
  char header[256];
  if (!std::fgets(header, sizeof(header), f)) return 2;
  std::vector<int> group_sms[2];
  int sm, group;
  while (std::fscanf(f, "%d,%d", &sm, &group) == 2) {
    if (sm < 0 || sm >= kIdLimit || group < 0 || group > 1) return 2;
    group_sms[group].push_back(sm);
  }
  std::fclose(f);
  const int workers = std::min(group_sms[0].size(), group_sms[1].size());
  if (workers == 0 || group_sms[0].size() + group_sms[1].size() != size_t(prop.multiProcessorCount))
    return 2;
  const int nworkers = 2 * workers;
  std::vector<int> ranks(kIdLimit, -1);
  std::mt19937 rng(seed);
  for (int g = 0; g < 2; ++g) {
    std::shuffle(group_sms[g].begin(), group_sms[g].end(), rng);
    for (int r = 0; r < workers; ++r) ranks[group_sms[g][r]] = g * workers + r;
  }
  std::fprintf(stderr, "%s, %d/%d SMs active, reference %d/%d\n", prop.name,
               nworkers, prop.multiProcessorCount, group_sms[0][0], group_sms[1][0]);

  int *d_ranks, *d_claimed, *d_links;
  uint32_t* d_sums;
  uint4* eviction;
  unsigned* sink;
  const int grid = prop.multiProcessorCount * 4;
  constexpr size_t eviction_count = (192ull << 20) / sizeof(uint4);
  CHECK(cudaMalloc(&d_ranks, ranks.size() * sizeof(int)));
  CHECK(cudaMemcpy(d_ranks, ranks.data(), ranks.size() * sizeof(int), cudaMemcpyHostToDevice));
  CHECK(cudaMalloc(&d_claimed, nworkers * sizeof(int)));
  CHECK(cudaMalloc(&d_links, 64 * sizeof(int)));
  std::array<int, 64> chain{}, links{};
  std::iota(chain.begin(), chain.end(), 0);
  for (int h : {0, 32}) {
    std::shuffle(chain.begin() + h, chain.begin() + h + 32, rng);
    for (int i = 0; i < 32; ++i) links[chain[h + i]] = chain[h + ((i + 1) % 32)];
  }
  CHECK(cudaMemcpy(d_links, links.data(), 64 * sizeof(int), cudaMemcpyHostToDevice));
  CHECK(cudaMalloc(&d_sums, nworkers * kThreads * sizeof(uint32_t)));
  CHECK(cudaMalloc(&eviction, eviction_count * sizeof(uint4)));
  CHECK(cudaMalloc(&sink, grid * sizeof(unsigned)));
  init_buffer<<<grid, kThreads>>>(eviction, eviction_count, seed);
  CHECK(cudaFuncSetAttribute(scan_l2, cudaFuncAttributeMaxDynamicSharedMemorySize, kShared));
  CHECK(cudaFuncSetAttribute(fingerprint, cudaFuncAttributeMaxDynamicSharedMemorySize, kShared));
  cudaEvent_t start, end;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&end));
  std::vector<int> claimed(nworkers);
  std::vector<uint32_t> sums(nworkers * kThreads);
  constexpr const char* labels[] = {"mixed", "contiguous_half", "address_home", "address_remote"};
  std::puts("seed,mib,round,mode,ms,gb_s,covered_workers,checksum,local_pct,agreed_addresses_pct");
  for (int mib : {4, 8, 16, 20, 24, 32, 40, 48, 64}) {
    if (requested_size && mib != requested_size) continue;
    const size_t bytes = size_t(mib) << 20;
    const int chunks = bytes / (kChunk * sizeof(uint4));
    const int half = chunks / 2;
    uint4* data;
    int* d_order;
    unsigned* d_times;
    CHECK(cudaMalloc(&data, bytes));
    CHECK(cudaMalloc(&d_order, chunks * sizeof(int)));
    CHECK(cudaMalloc(&d_times, chunks * 2 * sizeof(unsigned)));
    init_buffer<<<grid, kThreads>>>(data, bytes / sizeof(uint4), seed);
    init_links<<<grid, kThreads>>>(data, d_links, chunks);
    std::array<std::vector<unsigned>, 2> times;
    for (int g = 0; g < 2; ++g) {
      times[g].resize(chunks * 2);
      CHECK(cudaMemset(d_claimed, 0, sizeof(int)));
      CHECK(cudaMemset(d_times, 0, chunks * 2 * sizeof(unsigned)));
      scrub<<<grid, kThreads>>>(eviction, eviction_count, sink);
      fingerprint<<<grid, 32, kShared>>>(data, chunks, group_sms[g][0], d_claimed, d_times);
      CHECK(cudaMemcpy(times[g].data(), d_times, chunks * 2 * sizeof(unsigned), cudaMemcpyDeviceToHost));
      if (std::find(times[g].begin(), times[g].end(), 0) != times[g].end()) return 3;
    }
    auto score = [&](int i, int h) {
      return int(times[1][2 * i + h]) - int(times[0][2 * i + h]);
    };
    std::array<std::vector<int>, 4> order;
    for (int i = 0; i < chunks; ++i) if ((i / 2) % 2 == 0) order[0].push_back(i);
    for (int i = 0; i < chunks; ++i) if ((i / 2) % 2 != 0) order[0].push_back(i);
    order[1].resize(chunks);
    std::iota(order[1].begin(), order[1].end(), 0);
    order[2] = order[1];
    std::stable_sort(order[2].begin(), order[2].end(), [&](int a, int b) {
      return score(a, 0) + score(a, 1) > score(b, 0) + score(b, 1);
    });
    std::sort(order[2].begin(), order[2].begin() + half);
    std::sort(order[2].begin() + half, order[2].end());
    order[3] = order[2];
    std::rotate(order[3].begin(), order[3].begin() + half, order[3].end());

    int agreed = 0;
    for (int i = 0; i < chunks; ++i)
      agreed += (score(i, 0) > 60 && score(i, 1) > 60) ||
                (score(i, 0) < -60 && score(i, 1) < -60);
    const double agreed_pct = 100. * agreed / chunks;
    std::array<double, 4> local{};
    for (int m = 0; m < 4; ++m) {
      int matched = 0;
      for (int i = 0; i < chunks; ++i)
        for (int h = 0; h < 2; ++h)
          matched += (score(order[m][i], h) > 0) == (i < half);
      local[m] = 100. * matched / (2 * chunks);
    }

    uint32_t reference = 0;
    for (int round = -1; round < repeats; ++round) {
      std::array<int, 4> modes{0, 1, 2, 3};
      std::shuffle(modes.begin(), modes.end(), rng);
      for (int m : modes) {
        if (profile_mode >= 0 && (round != 0 || m != profile_mode)) continue;
        CHECK(cudaMemcpy(d_order, order[m].data(), chunks * sizeof(int), cudaMemcpyHostToDevice));
        CHECK(cudaMemset(d_claimed, 0, nworkers * sizeof(int)));
        scrub<<<grid, kThreads>>>(eviction, eviction_count, sink);
        CHECK(cudaEventRecord(start));
        scan_l2<<<grid, kThreads, kShared>>>(data, d_order, half, d_ranks, workers, d_claimed, d_sums);
        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(end));
        CHECK(cudaEventSynchronize(end));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, end));
        CHECK(cudaMemcpy(claimed.data(), d_claimed, nworkers * sizeof(int), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(sums.data(), d_sums, sums.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        const auto covered = std::count(claimed.begin(), claimed.end(), 1);
        const auto check = std::accumulate(sums.begin(), sums.end(), uint32_t(0));
        if (round == -1 || profile_mode >= 0) reference = check;
        if (round >= 0) {
          std::printf("%d,%d,%d,%s,%.6f,%.3f,%d,%u,%.3f,%.3f\n", seed, mib, round,
                      labels[m], ms, (double(bytes) * kPasses) / (1.e6 * ms),
                      int(covered), check, local[m], agreed_pct);
          std::fflush(stdout);
        }
        if (check != reference || covered != nworkers) return 3;
      }
    }
    CHECK(cudaFree(d_times));
    CHECK(cudaFree(d_order));
    CHECK(cudaFree(data));
  }
  CHECK(cudaEventDestroy(start));
  CHECK(cudaEventDestroy(end));
  CHECK(cudaFree(sink));
  CHECK(cudaFree(eviction));
  CHECK(cudaFree(d_sums));
  CHECK(cudaFree(d_claimed));
  CHECK(cudaFree(d_links));
  CHECK(cudaFree(d_ranks));
}
