/*
 * kyber_ntt.h -- two interchangeable NTT back-ends (both exact, both give the
 * standard FIPS 203 NTT representation, so they can be mixed freely):
 *
 *   ntt_alu / invntt_alu   FIPS 203 Alg. 9/10, radix-2 Cooley-Tukey on CUDA cores.
 *
 *   ntt_gemm_fwd / _inv    The "AI optimisation" of report section 9.5
 *                          (ConvKyber-style): the length-256 NTT is rewritten
 *                          as three 16x16 matrix phases
 *                              G = Z0 x F           (GEMM)        eq. 27
 *                              H = G o Z1           (Hadamard)    eq. 28
 *                              F^ = H x Z2          (GEMM)        eq. 29
 *                          and the two GEMMs run on Tensor Cores (INT8 WMMA,
 *                          INT32 accumulate). 12-bit coefficients/twiddles are
 *                          split into two 6-bit INT8 limbs and multiplied with
 *                          Karatsuba (3 MMAs instead of 4); see gemm_combine().
 *                          Tensor-core arithmetic is data-independent, so this
 *                          path is as constant-time as the ALU path.
 *
 * All functions below are WARP-COLLECTIVE on the device (all 32 lanes of a
 * warp must call with identical arguments; work is split over lanes with
 * KY_PAR_FOR and ordered with __syncwarp). On the host the same code runs
 * sequentially, which is how the test-suite validates the arithmetic.
 *
 * Not implemented (needs raw PTX mma.sync + fragment-layout knowledge that I
 * could not validate without a GPU): the register-level permutation matrix P /
 * pre-compensated twiddles of section 9.5.2. Here the accumulators round-trip
 * through shared memory between phases instead.
 */
#pragma once
#include "kyber_poly.h"

#ifdef __CUDACC__
#include <mma.h>
#endif

#if defined(__CUDA_ARCH__)
#define KY_LANE (threadIdx.x & 31)
#define KY_NLANES 32
#define KY_SYNCWARP() __syncwarp()
#elif defined(KY_CUDA_EMU)
/* tests/emu/cuda_runtime.h: kernels run on CPU threads; code called from the
 * host (not inside an emulated kernel) must behave sequentially. */
#define KY_LANE (cuda_emu::in_kernel() ? (int)(threadIdx.x & 31) : 0)
#define KY_NLANES (cuda_emu::in_kernel() ? 32 : 1)
#define KY_SYNCWARP() cuda_emu::syncwarp()
#else
#define KY_LANE 0
#define KY_NLANES 1
#define KY_SYNCWARP() ((void)0)
#endif
#define KY_PAR_FOR(i, n) for (int i = KY_LANE; i < (n); i += KY_NLANES)

namespace kyber {

/* ------------------------------------------------------------ ALU NTT --- */
KY_HD static void ntt_alu(coef_t* f) {
  for (int layer = 0; layer < 7; layer++) {
    const int sh = 7 - layer, len = 128 >> layer;
    KY_PAR_FOR(b, 128) {
      const int g = b >> sh, o = b & (len - 1);
      const int j = (g << (sh + 1)) + o;
      const uint32_t z = zeta_at((1 << layer) + g);
      const uint32_t t = fq_mul(z, f[j + len]);
      const uint32_t u = f[j];
      f[j + len] = (coef_t)fq_sub(u, t);
      f[j] = (coef_t)fq_add(u, t);
    }
    KY_SYNCWARP();
  }
}

KY_HD static void invntt_alu(coef_t* f) {
  for (int layer = 0; layer < 7; layer++) {
    const int sh = layer + 1, len = 2 << layer;
    KY_PAR_FOR(b, 128) {
      const int g = b >> sh, o = b & (len - 1);
      const int j = (g << (sh + 1)) + o;
      const uint32_t z = zeta_at((256 >> sh) - 1 - g);
      const uint32_t t = f[j], u = f[j + len];
      f[j] = (coef_t)fq_add(t, u);
      f[j + len] = (coef_t)fq_mul(z, fq_sub(u, t));
    }
    KY_SYNCWARP();
  }
  KY_PAR_FOR(i, 256) f[i] = (coef_t)fq_mul(f[i], 3303); /* 128^-1 mod q */
  KY_SYNCWARP();
}

/* ------------------------------------------------------- Tensor-core NTT */
/* Per-warp scratch: three INT8 limb tiles (hi, lo, hi+lo) + three INT32
 * accumulator tiles. 3.8 KB. */
struct GemmScratch {
  alignas(32) int8_t L[3][256];
  alignas(32) int32_t P[3][256];
};

/* C[3] = A[t] x B[t] for t = 0,1,2 (16x16x16 INT8 -> INT32, row-major).
 * Device (sm_72+): one INT8 WMMA per limb pair. Otherwise: plain loops with
 * identical results (host test path / pre-Turing fallback). */
KY_HD static void gemm3_s8(const int8_t (*A)[256], const int8_t (*B)[256], int32_t (*C)[256]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 720) && !defined(KYBER_NO_WMMA)
  using namespace nvcuda;
  for (int t = 0; t < 3; t++) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::row_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, int> fc;
    wmma::load_matrix_sync(fa, (const signed char*)A[t], 16);
    wmma::load_matrix_sync(fb, (const signed char*)B[t], 16);
    wmma::fill_fragment(fc, 0);
    wmma::mma_sync(fc, fa, fb, fc);
    wmma::store_matrix_sync((int*)C[t], fc, 16, wmma::mem_row_major);
  }
#else
  for (int t = 0; t < 3; t++) {
    KY_PAR_FOR(m, 256) {
      const int i = m >> 4, j = m & 15;
      int32_t s = 0;
      for (int k = 0; k < 16; k++) s += (int32_t)A[t][i * 16 + k] * (int32_t)B[t][k * 16 + j];
      C[t][m] = s;
    }
  }
#endif
  KY_SYNCWARP();
}

/* Recombine the three Karatsuba partial products of one element and reduce:
 *   a = ah*64 + al,  b = bh*64 + bl                (6-bit limbs)
 *   sum_k a*b = HH*2^12 + (SS - HH - LL)*2^6 + LL   with
 *   HH = sum ah*bh, LL = sum al*bl, SS = sum (ah+al)(bh+bl).
 * Every term is >= 0 and the total is <= 16*3328^2 < 2^28, so mod_q applies. */
KY_HD KY_INLINE uint32_t gemm_combine(const int32_t (*P)[256], int m) {
  const uint32_t hh = (uint32_t)P[0][m], ll = (uint32_t)P[1][m], ss = (uint32_t)P[2][m];
  return mod_q((hh << 12) + ((ss - hh - ll) << 6) + ll);
}

/* Poly index <-> 16x16 matrix position: F[j0][h*8+j1] = f[16*j0 + 2*j1 + h]. */
KY_HD KY_INLINE int gemm_poly_index(int m) {
  const int row = m >> 4, col = m & 15;
  return 16 * row + 2 * (col & 7) + (col >> 3);
}

KY_HD KY_INLINE void gemm_put_limbs(GemmScratch* sc, int m, uint32_t v) {
  const uint32_t hi = v >> 6, lo = v & 63u;
  sc->L[0][m] = (int8_t)hi;
  sc->L[1][m] = (int8_t)lo;
  sc->L[2][m] = (int8_t)(hi + lo);
}

KY_HD static void ntt_gemm_fwd(coef_t* f, const GemmTables* tw, GemmScratch* sc) {
  KY_PAR_FOR(m, 256) gemm_put_limbs(sc, m, f[gemm_poly_index(m)]);
  KY_SYNCWARP();
  gemm3_s8(tw->Z0, sc->L, sc->P);                    /* phase 1: G = Z0 x F  */
  KY_PAR_FOR(m, 256) {                               /* phase 2: H = G o Z1  */
    const uint32_t g = gemm_combine(sc->P, m);
    gemm_put_limbs(sc, m, fq_mul(g, tw->Z1[(m >> 4) * 8 + (m & 7)]));
  }
  KY_SYNCWARP();
  gemm3_s8(sc->L, tw->Z2, sc->P);                    /* phase 3: F^ = H x Z2 */
  KY_PAR_FOR(m, 256) f[gemm_poly_index(m)] = (coef_t)gemm_combine(sc->P, m);
  KY_SYNCWARP();
}

KY_HD static void ntt_gemm_inv(coef_t* f, const GemmTables* tw, GemmScratch* sc) {
  KY_PAR_FOR(m, 256) gemm_put_limbs(sc, m, f[gemm_poly_index(m)]);
  KY_SYNCWARP();
  gemm3_s8(sc->L, tw->Z2i, sc->P);                   /* H' = F^ x Z2^-1      */
  KY_PAR_FOR(m, 256) {                               /* G' = H' o Z1^-1      */
    const uint32_t g = gemm_combine(sc->P, m);
    gemm_put_limbs(sc, m, fq_mul(g, tw->Z1i[(m >> 4) * 8 + (m & 7)]));
  }
  KY_SYNCWARP();
  gemm3_s8(tw->Z0i, sc->L, sc->P);                   /* F = (Z0^-1/128) x G' */
  KY_PAR_FOR(m, 256) f[gemm_poly_index(m)] = (coef_t)gemm_combine(sc->P, m);
  KY_SYNCWARP();
}

}  // namespace kyber
