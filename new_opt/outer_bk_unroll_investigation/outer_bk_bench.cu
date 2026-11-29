#include <algorithm>
#include <cmath>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
  std::cerr << "CUDA error: " << cudaGetErrorString(e) << " at " << __LINE__ << '\n'; return 2; } } while (0)
#define CUBLAS_CHECK(call) do { cublasStatus_t e = (call); if (e != CUBLAS_STATUS_SUCCESS) { \
  std::cerr << "cuBLAS error: " << int(e) << " at " << __LINE__ << '\n'; return 2; } } while (0)

using Launcher = cudaError_t (*)(int, int, int, const float *, const float *,
                                 float *, cudaStream_t);
extern "C" cudaError_t launch_outer_none(int, int, int, const float *, const float *, float *, cudaStream_t);
extern "C" cudaError_t launch_outer_u1(int, int, int, const float *, const float *, float *, cudaStream_t);
extern "C" cudaError_t launch_outer_u2(int, int, int, const float *, const float *, float *, cudaStream_t);
extern "C" cudaError_t launch_outer_u4(int, int, int, const float *, const float *, float *, cudaStream_t);

static cublasStatus_t strict_sgemm(cublasHandle_t h, int M, int N, int K,
                                  const float *A, const float *B, float *C) {
  const float alpha = 1.0f, beta = 0.0f;
  return cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
                      &alpha, B, CUDA_R_32F, N, A, CUDA_R_32F, K,
                      &beta, C, CUDA_R_32F, N,
                      CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT);
}

int main(int argc, char **argv) {
  int M = 4096, N = 4096, K = 4096, warmup = 20, rounds = 100;
  int profile_variant = -1;
  for (int i = 1; i < argc; ++i) {
    std::string s = argv[i];
    auto value = [&]() { return std::stoi(argv[++i]); };
    if (s == "--M") M = value();
    else if (s == "--N") N = value();
    else if (s == "--K") K = value();
    else if (s == "--warmup") warmup = value();
    else if (s == "--rounds") rounds = value();
    else if (s == "--profile") profile_variant = value();
    else { std::cerr << "unknown arg " << s << '\n'; return 2; }
  }
  if (M % 128 || N % 64 || K % 8 || profile_variant > 3) {
    std::cerr << "shape/variant unsupported\n"; return 2;
  }

  const char *names[] = {"none", "unroll1", "unroll2", "unroll4"};
  Launcher launchers[] = {launch_outer_none, launch_outer_u1,
                          launch_outer_u2, launch_outer_u4};
  const size_t ae = size_t(M) * K, be = size_t(K) * N, ce = size_t(M) * N;
  std::mt19937 gen(1234);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> hA(ae), hB(be);
  for (float &x : hA) x = dist(gen);
  for (float &x : hB) x = dist(gen);

  float *A = nullptr, *B = nullptr, *C = nullptr, *R = nullptr;
  CUDA_CHECK(cudaMalloc(&A, ae * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&B, be * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&C, ce * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&R, ce * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(A, hA.data(), ae * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(B, hB.data(), be * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(C, 0, ce * sizeof(float)));
  CUDA_CHECK(cudaMemset(R, 0, ce * sizeof(float)));

  if (profile_variant >= 0) {
    CUDA_CHECK(launchers[profile_variant](M, N, K, A, B, C, 0));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::cout << "profile_variant=" << names[profile_variant] << '\n';
    return 0;
  }

  cublasHandle_t handle = nullptr;
  CUBLAS_CHECK(cublasCreate(&handle));
  CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
  CUBLAS_CHECK(strict_sgemm(handle, M, N, K, A, B, R));
  CUDA_CHECK(cudaDeviceSynchronize());

  for (int v = 0; v < 4; ++v) {
    for (int i = 0; i < warmup; ++i)
      CUDA_CHECK(launchers[v](M, N, K, A, B, C, 0));
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> samples[4];
  for (int v = 0; v < 4; ++v) samples[v].reserve(rounds);

  for (int r = 0; r < rounds; ++r) {
    for (int p = 0; p < 4; ++p) {
      const int v = (p + r) & 3;
      CUDA_CHECK(cudaEventRecord(start));
      CUDA_CHECK(launchers[v](M, N, K, A, B, C, 0));
      CUDA_CHECK(cudaEventRecord(stop));
      CUDA_CHECK(cudaEventSynchronize(stop));
      float ms = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
      samples[v].push_back(ms);
    }
  }

  std::vector<float> hC(ce), hR(ce);
  CUDA_CHECK(cudaMemcpy(hR.data(), R, ce * sizeof(float), cudaMemcpyDeviceToHost));
  for (int v = 0; v < 4; ++v) {
    CUDA_CHECK(launchers[v](M, N, K, A, B, C, 0));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hC.data(), C, ce * sizeof(float), cudaMemcpyDeviceToHost));
    double max_abs = 0.0, err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < ce; ++i) {
      const double e = double(hC[i]) - hR[i];
      max_abs = std::max(max_abs, std::abs(e));
      err2 += e * e; ref2 += double(hR[i]) * hR[i];
    }
    std::sort(samples[v].begin(), samples[v].end());
    double mean = 0.0;
    for (float x : samples[v]) mean += x;
    mean /= samples[v].size();
    const double median = samples[v][samples[v].size() / 2];
    const double p95 = samples[v][size_t(std::ceil(samples[v].size() * 0.95)) - 1];
    const double tflops = 2.0 * double(M) * N * K / (median * 1e-3) / 1e12;
    std::cout << "variant=" << names[v]
              << ",M=" << M << ",N=" << N << ",K=" << K
              << ",rounds=" << rounds << ",median_ms=" << median
              << ",mean_ms=" << mean << ",p95_ms=" << p95
              << ",tflops=" << tflops << ",max_abs=" << max_abs
              << ",norm_l2=" << std::sqrt(err2 / (ref2 + 1e-30)) << '\n';
  }

  cudaEventDestroy(start); cudaEventDestroy(stop); cublasDestroy(handle);
  cudaFree(A); cudaFree(B); cudaFree(C); cudaFree(R);
  return 0;
}
