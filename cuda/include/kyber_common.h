/*
 * kyber_common.h -- parameters, host/device macros and constant-time primitives.
 *
 * Everything in include/ is written once and compiled twice: by nvcc for the
 * GPU and by an ordinary C++ compiler for the CPU test-suite. That is what
 * lets the arithmetic (NTT, compression, FO transform, ...) be checked against
 * independent FIPS 203 implementations without needing a GPU.
 *
 * Parameter set is chosen at compile time:  -DKYBER_K=2 | 3 (default) | 4
 *   K=2 -> ML-KEM-512, K=3 -> ML-KEM-768, K=4 -> ML-KEM-1024
 */
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __CUDACC__
#define KY_HD __host__ __device__
#define KY_DEV __device__
#define KY_INLINE static __forceinline__
#else
#define KY_HD
#define KY_DEV
#define KY_INLINE static inline __attribute__((always_inline))
#endif

#ifdef __CUDA_ARCH__
#define KY_UNROLL _Pragma("unroll")
#else
#define KY_UNROLL
#endif

/* ---------------------------------------------------------------- params */
#ifndef KYBER_K
#define KYBER_K 3
#endif

#if KYBER_K == 2
#define KY_ETA1 3
#define KY_DU 10
#define KY_DV 4
#elif KYBER_K == 3
#define KY_ETA1 2
#define KY_DU 10
#define KY_DV 4
#elif KYBER_K == 4
#define KY_ETA1 2
#define KY_DU 11
#define KY_DV 5
#else
#error "KYBER_K must be 2, 3 or 4"
#endif

namespace kyber {

enum : int {
  N = 256,
  Q = 3329,
  K = KYBER_K,
  ETA1 = KY_ETA1,
  ETA2 = 2,
  DU = KY_DU,
  DV = KY_DV,

  SYMBYTES = 32,
  POLYBYTES = 384,                    /* ByteEncode_12 of one polynomial    */
  EK_BYTES = 384 * KYBER_K + 32,      /* 800 / 1184 / 1568                  */
  DK_BYTES = 768 * KYBER_K + 96,      /* 1632 / 2400 / 3168                 */
  CT_U_BYTES = 32 * KY_DU * KYBER_K,
  CT_BYTES = 32 * (KY_DU * KYBER_K + KY_DV), /* 768 / 1088 / 1568           */
  SS_BYTES = 32,

  /* Per-operation polynomial workspace used by the staged pipeline.        */
  WS_Y = 0,                  /* K polys: y (sampled), then y_hat (NTT)      */
  WS_E1 = KYBER_K,           /* K polys: e1                                 */
  WS_E2 = 2 * KYBER_K,       /* 1 poly : e2                                 */
  WS_OUT = 2 * KYBER_K + 1,  /* K+1 polys: u_hat/w_hat, v_hat -> inverse NTT*/
  WS_POLYS = 3 * KYBER_K + 2,
  STATE_BYTES = 128          /* per-operation scratch state                 */
};

/* Status codes returned by the batch API. */
enum Status : int {
  OK = 0,
  ERR_EK_CHECK = 1, /* encapsulation key failed the FIPS 203 modulus check  */
  ERR_DK_CHECK = 2, /* decapsulation key failed the embedded-hash check     */
  ERR_RNG = 3,
  ERR_CUDA = 4,
  ERR_ARG = 5
};

}  // namespace kyber

/* ---------------------------------------------------- constant-time utils
 * Rules followed throughout the library:
 *   - no branch and no memory index depends on a secret value,
 *   - secret-dependent selection is done with masks (cmov),
 *   - comparisons of secret/derived data use ct_verify (no early exit),
 *   - division/modulo by q is replaced by multiply-shift (provably exact over
 *     the ranges used; verified exhaustively in tests/test_cpu.cpp).
 * ct_barrier() is an empty asm with a register constraint: it stops the
 * compiler from proving a mask is 0/1 and turning the mask code back into a
 * branch. (It cannot, however, stop a vendor's assembler from doing so -- see
 * SECURITY.md.)
 */
KY_HD KY_INLINE uint32_t ct_barrier(uint32_t x) {
#if defined(__CUDA_ARCH__) || defined(__GNUC__) || defined(__clang__)
  asm volatile("" : "+r"(x));
#endif
  return x;
}

/* 1 if x != 0 else 0, branch-free. */
KY_HD KY_INLINE uint32_t ct_nonzero(uint32_t x) {
  return ct_barrier((x | (0u - x)) >> 31);
}

/* Returns 0 if the two buffers are equal, 1 otherwise. Never exits early. */
KY_HD static uint32_t ct_verify(const uint8_t* a, const uint8_t* b, size_t len) {
  uint32_t acc = 0;
  for (size_t i = 0; i < len; i++) acc |= (uint32_t)(a[i] ^ b[i]);
  return ct_nonzero(acc);
}

/* r := (b ? x : r) for b in {0,1}, without branching. */
KY_HD static void ct_cmov(uint8_t* r, const uint8_t* x, size_t len, uint32_t b) {
  const uint32_t mask = ct_barrier(0u - (b & 1u));
  for (size_t i = 0; i < len; i++)
    r[i] = (uint8_t)(r[i] ^ ((uint8_t)mask & (r[i] ^ x[i])));
}

/* Zeroise memory in a way the optimiser may not remove. */
KY_HD static void secure_zero(void* p, size_t len) {
  volatile uint8_t* v = (volatile uint8_t*)p;
  for (size_t i = 0; i < len; i++) v[i] = 0;
#if defined(__GNUC__) || defined(__clang__) || defined(__CUDA_ARCH__)
  asm volatile("" ::: "memory");
#endif
}

/* --------------------------------------------------- modular arithmetic */
namespace kyber {

/* floor(2^32 / q) */
enum : uint32_t { BARRETT_M = 1290167u };
/* ceil(2^40 / q): exact floor(N/q) for every N < floor(2^40/q) = 330282856;
 * the largest N used (compress, d = 11) is below 7e6. */
enum : uint64_t { DIVQ_M = 330282857ull };

KY_HD KY_INLINE uint32_t mulhi32(uint32_t a, uint32_t b) {
#ifdef __CUDA_ARCH__
  return __umulhi(a, b);
#else
  return (uint32_t)(((uint64_t)a * b) >> 32);
#endif
}

/* x in [0, 2q) -> [0, q), constant time. */
KY_HD KY_INLINE uint32_t csubq(uint32_t x) {
  const uint32_t t = x - (uint32_t)Q;
  return t + ((uint32_t)Q & (0u - (t >> 31)));
}

/* Barrett reduction of any 32-bit value to [0, q). Quotient estimate is off by
 * at most one, so a single conditional subtraction suffices. */
KY_HD KY_INLINE uint32_t mod_q(uint32_t x) {
  const uint32_t qest = mulhi32(x, (uint32_t)BARRETT_M);
  return csubq(x - qest * (uint32_t)Q);
}

KY_HD KY_INLINE uint32_t fq_mul(uint32_t a, uint32_t b) { return mod_q(a * b); } /* a,b < 2^16 */
KY_HD KY_INLINE uint32_t fq_add(uint32_t a, uint32_t b) { return csubq(a + b); }
KY_HD KY_INLINE uint32_t fq_sub(uint32_t a, uint32_t b) { return csubq(a + (uint32_t)Q - b); }

/* floor(n / q) for n < 2^28, without a hardware divide. */
KY_HD KY_INLINE uint32_t div_q(uint32_t n) {
  return (uint32_t)(((uint64_t)n * (uint64_t)DIVQ_M) >> 40);
}

/* FIPS 203 Compress_d(x) = round(2^d x / q) mod 2^d, for x in [0,q). */
KY_HD KY_INLINE uint32_t compress_d(uint32_t x, int d) {
  const uint32_t n = (x << d) + (uint32_t)((Q - 1) / 2);
  return div_q(n) & ((1u << d) - 1u);
}

/* FIPS 203 Decompress_d(y) = round(q y / 2^d), for y in [0, 2^d). */
KY_HD KY_INLINE uint32_t decompress_d(uint32_t y, int d) {
  return (((uint32_t)Q * y) + (1u << (d - 1))) >> d;
}

}  // namespace kyber
