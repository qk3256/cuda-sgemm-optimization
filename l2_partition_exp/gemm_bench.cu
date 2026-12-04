#include "original_gemm.cuh"
#include "persistent_gemm.cuh"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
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

#define BLAS(expr) do { \
  const auto status = (expr); \
  if (status != CUBLAS_STATUS_SUCCESS) { \
    std::fprintf(stderr, "%s: %d\n", #expr, int(status)); \
    std::exit(1); \
  } \
} while (0)

constexpr int kM = 128;
constexpr int kN = 64;
constexpr int kGroup = 8;
constexpr int kThreads = 128;
constexpr int kIdLimit = 1024;
constexpr int kModes = 7;
constexpr const char* names[] = {"original", "persistent_global", "persistent_dual_mixed",
                                 "persistent_partition_m", "persistent_partition_n",
                                 "persistent_partition_m_flip", "persistent_partition_n_flip"};

int main(int argc, char** argv) {
  if (argc != 6) {
    std::fprintf(stderr, "usage: gemm sm_map.csv square_N seed batches repetitions\n");
    return 2;
  }
  const int m = std::atoi(argv[2]), n = m, k = m;
  const int seed = std::atoi(argv[3]), batches = std::atoi(argv[4]), reps = std::atoi(argv[5]);
  if (m <= 0 || m % (kN * kGroup) || batches < 1 || reps < 1) return 2;
  cudaDeviceProp device{};
  CHECK(cudaGetDeviceProperties(&device, 0));
  if (device.major != 8 || device.minor != 0) return 2;
  auto* f = std::fopen(argv[1], "r");
  if (!f) return 2;
  char header[256];
  if (!std::fgets(header, sizeof(header), f)) return 2;
  std::vector<int> group_by_sm(kIdLimit, -1);
  std::array<int, 2> group_sizes{};
  int sm, group;
  while (std::fscanf(f, "%d,%d", &sm, &group) == 2) {
    if (sm < 0 || sm >= kIdLimit || group < 0 || group > 1 || group_by_sm[sm] >= 0)
      return 2;
    group_by_sm[sm] = group;
    group_sizes[group]++;
  }
  std::fclose(f);
  if (group_sizes[0] + group_sizes[1] != device.multiProcessorCount) return 2;
  const int rows = m / kM, cols = n / kN;
  const int cut_m = (rows * group_sizes[0] + device.multiProcessorCount / 2) / device.multiProcessorCount;
  const int cut_n = cut_m * cols / rows;
  const int tiles = rows * cols;
  const int split = cut_m * cols;
  if (cut_n * rows != split || split <= 0 || split >= tiles) return 2;
  const dim3 normal_grid(rows * kGroup, cols / kGroup);
  const int persistence_grid = 4 * device.multiProcessorCount;
  std::array<std::vector<int>, kModes> orders;
  orders[1].resize(tiles);
  std::iota(orders[1].begin(), orders[1].end(), 0);
  for (int mode = 2; mode < kModes; ++mode) {
    std::vector<int> partitions[2];
    for (int task = 0; task < tiles; ++task) {
      const int x = task % normal_grid.x;
      const int row = x / kGroup;
      const int col = (task / normal_grid.x) * kGroup + x % kGroup;
      bool in_group0;
      if (mode == 2) {
        in_group0 = ((task + 1) * split / tiles) != (task * split / tiles);
      } else if (mode == 3) {
        in_group0 = row < cut_m;
      } else if (mode == 4) {
        in_group0 = col < cut_n;
      } else if (mode == 5) {
        in_group0 = row >= rows - cut_m;
      } else {
        in_group0 = col >= cols - cut_n;
      }
      partitions[in_group0 ? 0 : 1].push_back(task);
    }
    if (int(partitions[0].size()) != split) return 2;
    orders[mode] = std::move(partitions[0]);
    orders[mode].insert(orders[mode].end(), partitions[1].begin(), partitions[1].end());
  }
  int *d_groups;
  std::array<int*, kModes> d_orders{};
  unsigned* counters;
  CHECK(cudaMalloc(&d_groups, kIdLimit * sizeof(int)));
  CHECK(cudaMemcpy(d_groups, group_by_sm.data(), kIdLimit * sizeof(int), cudaMemcpyHostToDevice));
  CHECK(cudaMalloc(&counters, 64 * sizeof(unsigned)));
  for (int i = 1; i < kModes; ++i) {
    CHECK(cudaMalloc(&d_orders[i], tiles * sizeof(int)));
    CHECK(cudaMemcpy(d_orders[i], orders[i].data(), tiles * sizeof(int), cudaMemcpyHostToDevice));
  }

  const size_t elements = size_t(m) * m, bytes = elements * sizeof(float);
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> distribute(-1.f, 1.f);
  std::vector<float> host(elements), reference(elements);
  float *a, *b, *c;
  CHECK(cudaMalloc(&a, bytes));
  CHECK(cudaMalloc(&b, bytes));
  CHECK(cudaMalloc(&c, bytes));
  for (auto& x : host) x = distribute(rng);
  CHECK(cudaMemcpy(a, host.data(), bytes, cudaMemcpyHostToDevice));
  for (auto& x : host) x = distribute(rng);
  CHECK(cudaMemcpy(b, host.data(), bytes, cudaMemcpyHostToDevice));
  cublasHandle_t handle;
  BLAS(cublasCreate(&handle));
  BLAS(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
  const float alpha = 1.f, beta = 0.f;
  BLAS(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
                    b, CUDA_R_32F, n, a, CUDA_R_32F, k, &beta, c, CUDA_R_32F, n,
                    CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
  CHECK(cudaMemcpy(reference.data(), c, bytes, cudaMemcpyDeviceToHost));

  auto launch = [&](int mode) {
    if (mode == 0) {
      cutlass_register_pipeline::sgemmCutlassRegisterPipeline<128, 64, 8, 8, 8, true, 8, 4>
          <<<normal_grid, kThreads>>>(m, n, k, a, b, c);
    } else {
      persistent_gemm::sgemmCutlassRegisterPipeline<128, 64, 8, 8, 8, true, 8, 4>
          <<<persistence_grid, kThreads>>>(m, n, k, a, b, c, d_groups, d_orders[mode],
                                          counters, split, tiles, mode >= 2);
    }
    CHECK(cudaGetLastError());
  };
  std::fprintf(stderr, "%s M=N=K=%d, tasks=%d, split=%d/%d, persistent CTAs=%d\n",
               device.name, m, tiles, split, tiles - split, persistence_grid);
  std::array<double, kModes> max_error{}, relative_error{};
  for (int mode = 0; mode < kModes; ++mode) {
    CHECK(cudaMemset(c, 0xff, bytes));
    CHECK(cudaMemset(counters, 0, 64 * sizeof(unsigned)));
    launch(mode);
    CHECK(cudaMemcpy(host.data(), c, bytes, cudaMemcpyDeviceToHost));
    double sq = 0, ref_sq = 0;
    for (size_t i = 0; i < elements; ++i) {
      if (!std::isfinite(host[i])) return 3;
      const double error = double(host[i]) - reference[i];
      max_error[mode] = std::max(max_error[mode], std::abs(error));
      sq += error * error;
      ref_sq += double(reference[i]) * reference[i];
    }
    relative_error[mode] = std::sqrt(sq / ref_sq);
    std::fprintf(stderr, "%s max_abs=%.8g rel_l2=%.8g\n",
                 names[mode], max_error[mode], relative_error[mode]);
    if (relative_error[mode] > 1e-5) return 3;
  }
  std::array<int, kModes> modes{};
  std::iota(modes.begin(), modes.end(), 0);
  for (int i = 0; i < 5; ++i) {
    for (int mode : modes) {
      CHECK(cudaMemsetAsync(counters, 0, 64 * sizeof(unsigned), 0));
      launch(mode);
    }
  }
  CHECK(cudaDeviceSynchronize());
  cudaEvent_t start, stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));
  std::puts("seed,m,n,k,batch,rep,mode,ms,tflops,max_abs,relative_l2");
  for (int batch = 0; batch < batches; ++batch) {
    for (int rep = 0; rep < reps; ++rep) {
      std::shuffle(modes.begin(), modes.end(), rng);
      for (int mode : modes) {
        // Reset is sequenced immediately before the begin event in this stream.
        CHECK(cudaMemsetAsync(counters, 0, 64 * sizeof(unsigned), 0));
        CHECK(cudaEventRecord(start));
        launch(mode);
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        std::printf("%d,%d,%d,%d,%d,%d,%s,%.6f,%.6f,%.8g,%.8g\n", seed, m, n, k, batch, rep,
                    names[mode], ms, (2. * m * n * k) / (ms * 1e9),
                    max_error[mode], relative_error[mode]);
      }
    }
    std::fflush(stdout);
  }
  CHECK(cudaEventDestroy(start));
  CHECK(cudaEventDestroy(stop));
  BLAS(cublasDestroy(handle));
  CHECK(cudaFree(c));
  CHECK(cudaFree(b));
  CHECK(cudaFree(a));
  CHECK(cudaFree(counters));
  CHECK(cudaFree(d_groups));
  for (int i = 1; i < kModes; ++i) CHECK(cudaFree(d_orders[i]));
}
