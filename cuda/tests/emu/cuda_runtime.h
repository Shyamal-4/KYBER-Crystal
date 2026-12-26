/*
 * tests/emu/cuda_runtime.h -- TEST-ONLY CPU emulation of the small part of the
 * CUDA runtime that src/kyber_kernels.cu uses. Build with -DKY_CUDA_EMU and
 * -Itests/emu so that `#include <cuda_runtime.h>` resolves here.
 *
 * What it gives you: the *unmodified* kernel bodies, launch geometry, chunking,
 * strides, shared-memory use and __syncthreads/__syncwarp ordering all execute
 * on a machine without a GPU. Kernels that cooperate (the NTT kernels) run each
 * CUDA thread as a real std::thread with real block / warp barriers, so a
 * missing __syncwarp shows up as a data race / wrong answer.
 *
 * What it cannot give you: execution of the WMMA instructions (the emulated
 * Tensor-Core path uses the plain-loop fallback in gemm3_s8) and any
 * GPU-specific timing or compiler behaviour. It is NOT part of the library.
 */
#pragma once
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __constant__
#define __shared__ static
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __align__(n) __attribute__((aligned(n)))

struct dim3 {
  unsigned x, y, z;
  dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};

namespace cuda_emu {
inline thread_local dim3 g_thread_idx(0, 0, 0), g_block_idx(0, 0, 0), g_block_dim(1, 1, 1), g_grid_dim(1, 1, 1);
inline thread_local bool g_in_kernel = false;

class Barrier {
 public:
  explicit Barrier(int n) : n_(n), count_(0), gen_(0) {}
  void wait() {
    std::unique_lock<std::mutex> lk(m_);
    const int g = gen_;
    if (++count_ == n_) { count_ = 0; gen_++; cv_.notify_all(); }
    else cv_.wait(lk, [&] { return g != gen_; });
  }
 private:
  std::mutex m_; std::condition_variable cv_; int n_, count_, gen_;
};
inline thread_local Barrier* g_block_barrier = nullptr;
inline thread_local Barrier* g_warp_barrier = nullptr;

inline bool in_kernel() { return g_in_kernel; }
inline void syncwarp() { if (g_in_kernel && g_warp_barrier) g_warp_barrier->wait(); }

/* Kernels without barriers: run every (block, thread) sequentially.
 * Cooperative kernels: one std::thread per CUDA thread, per-block barriers. */
template <class F>
void launch(dim3 grid, dim3 block, bool cooperative, F f) {
  for (unsigned b = 0; b < grid.x; b++) {
    if (!cooperative) {
      g_in_kernel = true; g_block_idx = dim3(b); g_block_dim = block; g_grid_dim = grid;
      for (unsigned t = 0; t < block.x; t++) { g_thread_idx = dim3(t); f(); }
      g_in_kernel = false;
    } else {
      Barrier blk((int)block.x);
      std::vector<Barrier*> warps;
      for (unsigned w = 0; w < (block.x + 31) / 32; w++) warps.push_back(new Barrier(32));
      std::vector<std::thread> th;
      for (unsigned t = 0; t < block.x; t++)
        th.emplace_back([&, t] {
          g_in_kernel = true; g_thread_idx = dim3(t); g_block_idx = dim3(b); g_block_dim = block; g_grid_dim = grid;
          g_block_barrier = &blk; g_warp_barrier = warps[t / 32];
          f();
          g_in_kernel = false;
        });
      for (auto& x : th) x.join();
      for (auto* w : warps) delete w;
    }
  }
}
}  // namespace cuda_emu

#define threadIdx cuda_emu::g_thread_idx
#define blockIdx cuda_emu::g_block_idx
#define blockDim cuda_emu::g_block_dim
#define gridDim cuda_emu::g_grid_dim
inline void __syncthreads() { if (cuda_emu::g_block_barrier) cuda_emu::g_block_barrier->wait(); }
inline void __syncwarp() { cuda_emu::syncwarp(); }

/* ---------------------------------------------------------------- runtime */
typedef int cudaError_t;
typedef int cudaStream_t;
enum { cudaSuccess = 0, cudaErrorInvalidValue = 1 };
enum cudaMemcpyKind { cudaMemcpyHostToHost, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
struct cudaDeviceProp { char name[256]; int major, minor; };

inline const char* cudaGetErrorString(cudaError_t) { return "emulated CUDA error"; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaGetDeviceCount(int* n) { *n = 1; return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int) {
  strcpy(p->name, "CPU CUDA emulator (tests/emu)"); p->major = 8; p->minor = 0; return cudaSuccess;
}
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { *s = 1; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMalloc(void** p, size_t n) { *p = calloc(1, n ? n : 1); return *p ? cudaSuccess : cudaErrorInvalidValue; }
inline cudaError_t cudaFree(void* p) { free(p); return cudaSuccess; }
inline cudaError_t cudaMemset(void* p, int v, size_t n) { memset(p, v, n); return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t) { memset(p, v, n); return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind, cudaStream_t) { memcpy(d, s, n); return cudaSuccess; }
