/*
 * kyber_cuda.h -- public host API of the batched ML-KEM GPU library.
 *
 * Plain C++ header (no CUDA types): include it from ordinary host code and link
 * against build/kyber_kernels.o (built by nvcc).
 *
 * Parameter set is fixed at build time with -DKYBER_K=2|3|4 (default 3 =
 * ML-KEM-768). All sizes below follow FIPS 203.
 *
 * Randomness: keygen()/encaps() draw d, z, m from the operating-system CSPRNG
 * (getrandom / BCryptGenRandom). The GPU never generates random numbers.
 * The *_derand variants take caller supplied randomness and exist for
 * known-answer testing ONLY -- never feed them predictable values in production.
 *
 * Batch semantics: every call processes n independent operations. Arrays are
 * packed back-to-back (op i at offset i*SIZE). Per-operation failures (invalid
 * key) are reported through the optional per_op_status array and the
 * corresponding outputs are zeroed; the call returns the first non-OK status.
 */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "kyber_common.h"

namespace kyber_cuda {

enum : int {
  EK_BYTES = kyber::EK_BYTES,
  DK_BYTES = kyber::DK_BYTES,
  CT_BYTES = kyber::CT_BYTES,
  SS_BYTES = kyber::SS_BYTES
};

enum class NttMode {
  CudaCores,   /* radix-2 NTT on the integer ALUs (FIPS 203 Alg. 9/10)        */
  TensorCores  /* report sec. 9.5: 3-phase 16x16 INT8 GEMM NTT (needs sm_72+) */
};

struct Context; /* opaque */

/* max_batch bounds device memory (about 10.5 KB per operation for K=3);
 * larger n are processed in chunks. Returns nullptr on failure and sets
 * *status (kyber::Status). */
Context* create(size_t max_batch, NttMode mode, int device = 0, int* status = nullptr);

/* Zeroises all device buffers, then frees them. */
void destroy(Context* ctx);

int keygen(Context* ctx, size_t n, uint8_t* ek, uint8_t* dk);
int encaps(Context* ctx, size_t n, const uint8_t* ek, size_t ek_stride, uint8_t* ct, uint8_t* ss,
           int* per_op_status = nullptr);
int decaps(Context* ctx, size_t n, const uint8_t* dk, size_t dk_stride, const uint8_t* ct, uint8_t* ss,
           int* per_op_status = nullptr);
/* ek_stride / dk_stride: 0 = one key used for all n operations, or exactly
 * EK_BYTES / DK_BYTES for n packed keys (other strides are rejected). */

/* Test-only entry points with explicit randomness (dz: n*64 bytes d||z; m: n*32). */
int keygen_derand(Context* ctx, size_t n, const uint8_t* dz, uint8_t* ek, uint8_t* dk);
int encaps_derand(Context* ctx, size_t n, const uint8_t* ek, size_t ek_stride, const uint8_t* m,
                  uint8_t* ct, uint8_t* ss, int* per_op_status = nullptr);

const char* status_string(int status);

/* true if `device` has INT8 Tensor Cores usable through WMMA (compute >= 7.2). */
bool tensor_cores_available(int device = 0);

}  // namespace kyber_cuda
