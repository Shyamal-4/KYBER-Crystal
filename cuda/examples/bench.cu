// bench.cu -- throughput of batched ML-KEM, CUDA-core NTT vs Tensor-Core NTT.
//   make bench
// Reports end-to-end host->device->host throughput (includes PCIe copies and
// the OS RNG), so it is a conservative number. No result is claimed in the docs:
// run it on your GPU.
#include <chrono>
#include <cstdio>
#include <vector>

#include "kyber_cuda.h"

using namespace kyber_cuda;
using clk = std::chrono::steady_clock;

template <class F>
static double time_ops(F f, size_t n, int reps) {
  f();  // warm-up
  auto t0 = clk::now();
  for (int i = 0; i < reps; i++) f();
  const double s = std::chrono::duration<double>(clk::now() - t0).count();
  return (double)n * reps / s;
}

int main() {
  cudaDeviceProp p; cudaGetDeviceProperties(&p, 0);
  printf("device: %s  ML-KEM K=%d\n", p.name, kyber::K);
  const size_t batches[] = {1024, 16384};
  for (NttMode mode : {NttMode::CudaCores, NttMode::TensorCores}) {
    if (mode == NttMode::TensorCores && !tensor_cores_available(0)) { printf("tensor cores unavailable\n"); continue; }
    for (size_t n : batches) {
      Context* c = create(n, mode);
      if (!c) { printf("create failed\n"); return 1; }
      std::vector<uint8_t> ek(n * EK_BYTES), dk(n * DK_BYTES), ct(n * CT_BYTES), ss(n * SS_BYTES);
      keygen(c, n, ek.data(), dk.data());
      encaps(c, n, ek.data(), EK_BYTES, ct.data(), ss.data());
      double kg = time_ops([&] { keygen(c, n, ek.data(), dk.data()); }, n, 5);
      double en = time_ops([&] { encaps(c, n, ek.data(), EK_BYTES, ct.data(), ss.data()); }, n, 5);
      double de = time_ops([&] { decaps(c, n, dk.data(), DK_BYTES, ct.data(), ss.data()); }, n, 5);
      printf("%-12s batch=%-6zu keygen %9.0f/s  encaps %9.0f/s  decaps %9.0f/s\n",
             mode == NttMode::TensorCores ? "tensor-cores" : "cuda-cores", n, kg, en, de);
      destroy(c);
    }
  }
  return 0;
}
