/*
 * kyber_kernels.cu -- CUDA kernels and host orchestration for batched ML-KEM.
 *
 * Execution model
 *   * "stage" kernels : one thread = one KEM operation (kyber_kem.h stage
 *                       functions, identical to the CPU-tested code).
 *   * NTT kernels     : one warp = one polynomial, either the CUDA-core NTT or
 *                       the Tensor-Core GEMM NTT (kyber_ntt.h), batched over all
 *                       polynomials of all operations in the chunk.
 *
 * Secret hygiene on the device: the stage functions wipe their local secrets;
 * after every chunk this file additionally clears the per-op workspace, the
 * state array, the seed buffer and any buffer that held a decapsulation key
 * (cudaMemsetAsync) and destroy() clears everything before cudaFree.
 */
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#include <bcrypt.h>
#pragma comment(lib, "bcrypt.lib")
#else
#include <fcntl.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/random.h>
#endif
#endif

#include "kyber_cuda.h"
#include "kyber_kem.h"

/* Kernel launch. KY_LAUNCH: kernels with no inter-thread communication.
 * KY_LAUNCH_COOP: kernels using __syncthreads/__syncwarp (the NTT kernels).
 * Under -DKY_CUDA_EMU (tests/emu/cuda_runtime.h) the same kernel source is run
 * on CPU threads, which is how the launch geometry, chunking and strides are
 * tested on machines without a GPU. Pass `a<b KY_COMMA c>` for template ids. */
#define KY_COMMA ,
#ifdef KY_CUDA_EMU
#define KY_LAUNCH(kernel, grid, block, stream, ...) \
  cuda_emu::launch((grid), (block), false, [&] { kernel(__VA_ARGS__); })
#define KY_LAUNCH_COOP(kernel, grid, block, stream, ...) \
  cuda_emu::launch((grid), (block), true, [&] { kernel(__VA_ARGS__); })
#define KY_GEMM_DEV KY_GEMM_H
#else
#define KY_LAUNCH(kernel, grid, block, stream, ...) kernel<<<(grid), (block), 0, (stream)>>>(__VA_ARGS__)
#define KY_LAUNCH_COOP KY_LAUNCH
#define KY_GEMM_DEV KY_GEMM_D
#endif

namespace kyber_cuda {
using namespace kyber;

/* ------------------------------------------------------------- host CSPRNG */
static bool os_random(uint8_t* buf, size_t len) {
#if defined(_WIN32)
  return BCryptGenRandom(NULL, buf, (ULONG)len, BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0;
#else
  size_t off = 0;
#if defined(__linux__)
  while (off < len) {
    ssize_t r = getrandom(buf + off, len - off, 0);
    if (r < 0) break;
    off += (size_t)r;
  }
  if (off == len) return true;
#endif
  int fd = open("/dev/urandom", O_RDONLY);
  if (fd < 0) return false;
  while (off < len) {
    ssize_t r = read(fd, buf + off, len - off);
    if (r <= 0) { close(fd); return false; }
    off += (size_t)r;
  }
  close(fd);
  return true;
#endif
}

/* -------------------------------------------------------------- kernels */
enum { TPB = 64, NTT_WARPS = 4 };

__global__ void __launch_bounds__(TPB) k_kg1(const uint8_t* seed, coef_t* ws, uint8_t* ek, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  kg_stage1(seed + 64 * i, ws + i * WS_POLYS * N, ek + i * EK_BYTES);
}
__global__ void __launch_bounds__(TPB) k_kg2(const uint8_t* seed, coef_t* ws, uint8_t* ek, uint8_t* dk, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  kg_stage2(ws + i * WS_POLYS * N, seed + 64 * i + 32, ek + i * EK_BYTES, dk + i * DK_BYTES);
}

__global__ void __launch_bounds__(TPB) k_enc1(const uint8_t* ek, size_t ek_stride, const uint8_t* m, coef_t* ws,
                                               OpState* st, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  enc_stage1(ek + i * ek_stride, m + 32 * i, ws + i * WS_POLYS * N, st + i);
}
__global__ void __launch_bounds__(TPB) k_enc2(const uint8_t* ek, size_t ek_stride, coef_t* ws, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  enc_stage2(ek + i * ek_stride, ws + i * WS_POLYS * N);
}
__global__ void __launch_bounds__(TPB) k_enc3(coef_t* ws, OpState* st, uint8_t* ct, uint8_t* ss, int* status, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  status[i] = (int)st[i].status;
  enc_finish(ws + i * WS_POLYS * N, st + i, ct + i * CT_BYTES, ss + i * SS_BYTES);
}

__global__ void __launch_bounds__(TPB) k_dec1(const uint8_t* dk, size_t dk_stride, const uint8_t* ct, coef_t* ws,
                                               OpState* st, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dec_stage1(dk + i * dk_stride, ct + i * CT_BYTES, ws + i * WS_POLYS * N, st + i);
}
__global__ void __launch_bounds__(TPB) k_dec2(const uint8_t* dk, size_t dk_stride, coef_t* ws, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dec_stage2(dk + i * dk_stride, ws + i * WS_POLYS * N);
}
__global__ void __launch_bounds__(TPB) k_dec3(const uint8_t* dk, size_t dk_stride, const uint8_t* ct, coef_t* ws,
                                               OpState* st, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dec_stage3(dk + i * dk_stride, ct + i * CT_BYTES, ws + i * WS_POLYS * N, st + i);
}
__global__ void __launch_bounds__(TPB) k_dec4(const uint8_t* dk, size_t dk_stride, coef_t* ws, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  enc_stage2(dk + i * dk_stride + 384 * K, ws + i * WS_POLYS * N); /* ek embedded in dk */
}
__global__ void __launch_bounds__(TPB) k_dec5(coef_t* ws, const uint8_t* ct, OpState* st, uint8_t* ss, int* status,
                                               size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  status[i] = (int)st[i].status;
  dec_stage5(ws + i * WS_POLYS * N, ct + i * CT_BYTES, st + i, ss + i * SS_BYTES);
}

/* Batched NTT: warp w handles polynomial (w % per_op) of operation (w / per_op).
 * TENSOR=true : Tensor-Core GEMM formulation (twiddle tiles staged in shared memory).
 * TENSOR=false: CUDA-core butterflies on a shared-memory copy.
 * The early return is warp-uniform and happens after the block-wide barrier. */
template <bool TENSOR, bool INVERSE>
__global__ void __launch_bounds__(32 * NTT_WARPS) k_ntt(coef_t* ws, size_t n_ops, int first_poly, int per_op) {
  __shared__ GemmTables tw;
  __shared__ GemmScratch sc[NTT_WARPS];
  __shared__ __align__(16) coef_t stage[NTT_WARPS][N];
  if (TENSOR) {
    const uint32_t* src = reinterpret_cast<const uint32_t*>(&KY_GEMM_DEV);
    uint32_t* dst = reinterpret_cast<uint32_t*>(&tw);
    for (unsigned t = threadIdx.x; t < sizeof(GemmTables) / 4; t += blockDim.x) dst[t] = src[t];
    __syncthreads();
  }
  const int warp = threadIdx.x >> 5;
  const size_t gw = (size_t)blockIdx.x * NTT_WARPS + warp;
  if (gw >= n_ops * (size_t)per_op) return;
  const size_t op = gw / per_op;
  const int p = (int)(gw % per_op);
  coef_t* f = ws + (op * WS_POLYS + first_poly + p) * N;
  if (TENSOR) {
    if (INVERSE) ntt_gemm_inv(f, &tw, &sc[warp]);
    else ntt_gemm_fwd(f, &tw, &sc[warp]);
  } else {
    coef_t* s = stage[warp];
    for (int i = threadIdx.x & 31; i < N; i += 32) s[i] = f[i];
    __syncwarp();
    if (INVERSE) invntt_alu(s);
    else ntt_alu(s);
    for (int i = threadIdx.x & 31; i < N; i += 32) f[i] = s[i];
  }
}

/* ----------------------------------------------------------------- context */
struct Context {
  NttMode mode;
  size_t cap;
  int device;
  cudaStream_t stream;
  coef_t* d_ws;
  OpState* d_st;
  uint8_t *d_seed, *d_ek, *d_dk, *d_ct, *d_ss, *d_m;
  int* d_status;
};

#define TRY(x)                                                                    \
  do {                                                                            \
    cudaError_t e_ = (x);                                                         \
    if (e_ != cudaSuccess) {                                                      \
      fprintf(stderr, "kyber_cuda: %s failed: %s\n", #x, cudaGetErrorString(e_)); \
      return (int)ERR_CUDA;                                                       \
    }                                                                             \
  } while (0)

static void wipe_device(Context* c);
/* Wipes device scratch / key buffers on every exit path, including errors. */
struct DeviceWipeGuard {
  Context* c;
  explicit DeviceWipeGuard(Context* ctx) : c(ctx) {}
  ~DeviceWipeGuard() { wipe_device(c); }
};
/* Host buffer holding secret randomness; zeroised on every exit path. */
struct HostSecret {
  std::vector<uint8_t> v;
  ~HostSecret() { if (!v.empty()) secure_zero(v.data(), v.size()); }
};

static void wipe_device(Context* c) {
  cudaMemsetAsync(c->d_ws, 0, c->cap * WS_POLYS * N * sizeof(coef_t), c->stream);
  cudaMemsetAsync(c->d_st, 0, c->cap * sizeof(OpState), c->stream);
  cudaMemsetAsync(c->d_seed, 0, c->cap * 64, c->stream);
  cudaMemsetAsync(c->d_m, 0, c->cap * 32, c->stream);
  cudaMemsetAsync(c->d_dk, 0, c->cap * DK_BYTES, c->stream);
  cudaMemsetAsync(c->d_ss, 0, c->cap * SS_BYTES, c->stream);
  cudaStreamSynchronize(c->stream);
}

bool tensor_cores_available(int device) {
  cudaDeviceProp p;
  if (cudaGetDeviceProperties(&p, device) != cudaSuccess) return false;
  return p.major * 10 + p.minor >= 72;
}

Context* create(size_t max_batch, NttMode mode, int device, int* status) {
  auto fail = [&](int s) -> Context* { if (status) *status = s; return nullptr; };
  if (max_batch == 0) return fail(ERR_ARG);
  if (cudaSetDevice(device) != cudaSuccess) return fail(ERR_CUDA);
  if (mode == NttMode::TensorCores && !tensor_cores_available(device)) return fail(ERR_ARG);
  Context* c = new Context();
  memset(c, 0, sizeof *c);
  c->mode = mode; c->cap = max_batch; c->device = device;
  bool ok = cudaStreamCreate(&c->stream) == cudaSuccess;
  auto al = [&](void** p, size_t bytes) { ok = ok && cudaMalloc(p, bytes) == cudaSuccess; };
  al((void**)&c->d_ws, max_batch * WS_POLYS * N * sizeof(coef_t));
  al((void**)&c->d_st, max_batch * sizeof(OpState));
  al((void**)&c->d_seed, max_batch * 64);
  al((void**)&c->d_m, max_batch * 32);
  al((void**)&c->d_ek, max_batch * EK_BYTES);
  al((void**)&c->d_dk, max_batch * DK_BYTES);
  al((void**)&c->d_ct, max_batch * CT_BYTES);
  al((void**)&c->d_ss, max_batch * SS_BYTES);
  al((void**)&c->d_status, max_batch * sizeof(int));
  if (!ok) { destroy(c); return fail(ERR_CUDA); }
  wipe_device(c);
  if (status) *status = OK;
  return c;
}

void destroy(Context* c) {
  if (!c) return;
  cudaSetDevice(c->device);
  if (c->d_ws && c->d_st && c->d_seed && c->d_m && c->d_dk && c->d_ss) wipe_device(c);
  if (c->d_ek) cudaMemset(c->d_ek, 0, c->cap * EK_BYTES);
  if (c->d_ct) cudaMemset(c->d_ct, 0, c->cap * CT_BYTES);
  cudaFree(c->d_ws); cudaFree(c->d_st); cudaFree(c->d_seed); cudaFree(c->d_m); cudaFree(c->d_ek);
  cudaFree(c->d_dk); cudaFree(c->d_ct); cudaFree(c->d_ss); cudaFree(c->d_status);
  if (c->stream) cudaStreamDestroy(c->stream);
  delete c;
}

static void run_ntt(Context* c, size_t n, int first, int per_op, bool inverse) {
  const size_t warps = n * (size_t)per_op;
  const dim3 grid((unsigned)((warps + NTT_WARPS - 1) / NTT_WARPS)), block(32 * NTT_WARPS);
  const bool tc = c->mode == NttMode::TensorCores;
  if (tc) {
    if (inverse) KY_LAUNCH_COOP(k_ntt<true KY_COMMA true>, grid, block, c->stream, c->d_ws, n, first, per_op);
    else         KY_LAUNCH_COOP(k_ntt<true KY_COMMA false>, grid, block, c->stream, c->d_ws, n, first, per_op);
  } else {
    if (inverse) KY_LAUNCH_COOP(k_ntt<false KY_COMMA true>, grid, block, c->stream, c->d_ws, n, first, per_op);
    else         KY_LAUNCH_COOP(k_ntt<false KY_COMMA false>, grid, block, c->stream, c->d_ws, n, first, per_op);
  }
}
static dim3 grid_for(size_t n) { return dim3((unsigned)((n + TPB - 1) / TPB)); }

/* ------------------------------------------------------------------ keygen */
static int keygen_impl(Context* c, size_t n, const uint8_t* dz_user, uint8_t* ek, uint8_t* dk) {
  if (!c || !ek || !dk) return ERR_ARG;
  HostSecret seeds;
  const uint8_t* dz = dz_user;
  if (!dz) {
    seeds.v.resize(n * 64);
    if (!os_random(seeds.v.data(), seeds.v.size())) return ERR_RNG;
    dz = seeds.v.data();
  }
  const int rc = OK;
  TRY(cudaSetDevice(c->device));
  DeviceWipeGuard guard(c);
  for (size_t off = 0; off < n; off += c->cap) {
    const size_t cnt = std::min(c->cap, n - off);
    TRY(cudaMemcpyAsync(c->d_seed, dz + off * 64, cnt * 64, cudaMemcpyHostToDevice, c->stream));
    KY_LAUNCH(k_kg1, grid_for(cnt), TPB, c->stream, c->d_seed, c->d_ws, c->d_ek, cnt);
    run_ntt(c, cnt, 0, 2 * K, false);
    KY_LAUNCH(k_kg2, grid_for(cnt), TPB, c->stream, c->d_seed, c->d_ws, c->d_ek, c->d_dk, cnt);
    TRY(cudaGetLastError());
    TRY(cudaMemcpyAsync(ek + off * EK_BYTES, c->d_ek, cnt * EK_BYTES, cudaMemcpyDeviceToHost, c->stream));
    TRY(cudaMemcpyAsync(dk + off * DK_BYTES, c->d_dk, cnt * DK_BYTES, cudaMemcpyDeviceToHost, c->stream));
    TRY(cudaStreamSynchronize(c->stream));
    wipe_device(c);
  }
  return rc;
}
int keygen(Context* c, size_t n, uint8_t* ek, uint8_t* dk) { return keygen_impl(c, n, nullptr, ek, dk); }
int keygen_derand(Context* c, size_t n, const uint8_t* dz, uint8_t* ek, uint8_t* dk) {
  return dz ? keygen_impl(c, n, dz, ek, dk) : (int)ERR_ARG;
}

/* ------------------------------------------------------------------ encaps */
static int encaps_impl(Context* c, size_t n, const uint8_t* ek, size_t ek_stride, const uint8_t* m_user,
                       uint8_t* ct, uint8_t* ss, int* per_op) {
  if (!c || !ek || !ct || !ss) return ERR_ARG;
  if (ek_stride != 0 && ek_stride != EK_BYTES) return ERR_ARG; /* packed keys only */
  HostSecret mbuf;
  const uint8_t* m = m_user;
  if (!m) {
    mbuf.v.resize(n * 32);
    if (!os_random(mbuf.v.data(), mbuf.v.size())) return ERR_RNG;
    m = mbuf.v.data();
  }
  std::vector<int> st(c->cap);
  int first_err = OK;
  TRY(cudaSetDevice(c->device));
  DeviceWipeGuard guard(c);
  for (size_t off = 0; off < n; off += c->cap) {
    const size_t cnt = std::min(c->cap, n - off);
    if (ek_stride == 0) TRY(cudaMemcpyAsync(c->d_ek, ek, EK_BYTES, cudaMemcpyHostToDevice, c->stream));
    else TRY(cudaMemcpyAsync(c->d_ek, ek + off * ek_stride, (cnt - 1) * ek_stride + EK_BYTES, cudaMemcpyHostToDevice, c->stream));
    TRY(cudaMemcpyAsync(c->d_m, m + off * 32, cnt * 32, cudaMemcpyHostToDevice, c->stream));
    KY_LAUNCH(k_enc1, grid_for(cnt), TPB, c->stream, c->d_ek, ek_stride, c->d_m, c->d_ws, c->d_st, cnt);
    run_ntt(c, cnt, WS_Y, K, false);
    KY_LAUNCH(k_enc2, grid_for(cnt), TPB, c->stream, c->d_ek, ek_stride, c->d_ws, cnt);
    run_ntt(c, cnt, WS_OUT, K + 1, true);
    KY_LAUNCH(k_enc3, grid_for(cnt), TPB, c->stream, c->d_ws, c->d_st, c->d_ct, c->d_ss, c->d_status, cnt);
    TRY(cudaGetLastError());
    TRY(cudaMemcpyAsync(ct + off * CT_BYTES, c->d_ct, cnt * CT_BYTES, cudaMemcpyDeviceToHost, c->stream));
    TRY(cudaMemcpyAsync(ss + off * SS_BYTES, c->d_ss, cnt * SS_BYTES, cudaMemcpyDeviceToHost, c->stream));
    TRY(cudaMemcpyAsync(st.data(), c->d_status, cnt * sizeof(int), cudaMemcpyDeviceToHost, c->stream));
    TRY(cudaStreamSynchronize(c->stream));
    for (size_t i = 0; i < cnt; i++) {
      if (per_op) per_op[off + i] = st[i];
      if (st[i] != OK && first_err == OK) first_err = st[i];
    }
    wipe_device(c);
  }
  return first_err;
}
int encaps(Context* c, size_t n, const uint8_t* ek, size_t ek_stride, uint8_t* ct, uint8_t* ss, int* per_op) {
  return encaps_impl(c, n, ek, ek_stride, nullptr, ct, ss, per_op);
}
int encaps_derand(Context* c, size_t n, const uint8_t* ek, size_t ek_stride, const uint8_t* m, uint8_t* ct,
                  uint8_t* ss, int* per_op) {
  return m ? encaps_impl(c, n, ek, ek_stride, m, ct, ss, per_op) : (int)ERR_ARG;
}

/* ------------------------------------------------------------------ decaps */
int decaps(Context* c, size_t n, const uint8_t* dk, size_t dk_stride, const uint8_t* ct, uint8_t* ss, int* per_op) {
  if (!c || !dk || !ct || !ss) return ERR_ARG;
  if (dk_stride != 0 && dk_stride != DK_BYTES) return ERR_ARG; /* packed keys only */
  std::vector<int> st(c->cap);
  int first_err = OK;
  TRY(cudaSetDevice(c->device));
  DeviceWipeGuard guard(c); /* the uploaded decapsulation keys are cleared even on error */
  for (size_t off = 0; off < n; off += c->cap) {
    const size_t cnt = std::min(c->cap, n - off);
    if (dk_stride == 0) TRY(cudaMemcpyAsync(c->d_dk, dk, DK_BYTES, cudaMemcpyHostToDevice, c->stream));
    else TRY(cudaMemcpyAsync(c->d_dk, dk + off * dk_stride, (cnt - 1) * dk_stride + DK_BYTES, cudaMemcpyHostToDevice, c->stream));
    TRY(cudaMemcpyAsync(c->d_ct, ct + off * CT_BYTES, cnt * CT_BYTES, cudaMemcpyHostToDevice, c->stream));
    KY_LAUNCH(k_dec1, grid_for(cnt), TPB, c->stream, c->d_dk, dk_stride, c->d_ct, c->d_ws, c->d_st, cnt);
    run_ntt(c, cnt, WS_Y, K, false);
    KY_LAUNCH(k_dec2, grid_for(cnt), TPB, c->stream, c->d_dk, dk_stride, c->d_ws, cnt);
    run_ntt(c, cnt, WS_OUT, 1, true);
    KY_LAUNCH(k_dec3, grid_for(cnt), TPB, c->stream, c->d_dk, dk_stride, c->d_ct, c->d_ws, c->d_st, cnt);
    run_ntt(c, cnt, WS_Y, K, false);
    KY_LAUNCH(k_dec4, grid_for(cnt), TPB, c->stream, c->d_dk, dk_stride, c->d_ws, cnt);
    run_ntt(c, cnt, WS_OUT, K + 1, true);
    KY_LAUNCH(k_dec5, grid_for(cnt), TPB, c->stream, c->d_ws, c->d_ct, c->d_st, c->d_ss, c->d_status, cnt);
    TRY(cudaGetLastError());
    TRY(cudaMemcpyAsync(ss + off * SS_BYTES, c->d_ss, cnt * SS_BYTES, cudaMemcpyDeviceToHost, c->stream));
    TRY(cudaMemcpyAsync(st.data(), c->d_status, cnt * sizeof(int), cudaMemcpyDeviceToHost, c->stream));
    TRY(cudaStreamSynchronize(c->stream));
    for (size_t i = 0; i < cnt; i++) {
      if (per_op) per_op[off + i] = st[i];
      if (st[i] != OK && first_err == OK) first_err = st[i];
    }
    wipe_device(c); /* clears the uploaded decapsulation key(s) */
  }
  return first_err;
}

const char* status_string(int s) {
  switch (s) {
    case OK: return "ok";
    case ERR_EK_CHECK: return "encapsulation key failed FIPS 203 modulus check";
    case ERR_DK_CHECK: return "decapsulation key failed embedded hash check";
    case ERR_RNG: return "operating-system RNG failure";
    case ERR_CUDA: return "CUDA runtime error";
    case ERR_ARG: return "invalid argument / unsupported device";
    default: return "unknown";
  }
}

}  // namespace kyber_cuda
