/*
 * kyber_cpu.h -- sequential driver for the staged pipeline on the host.
 *
 * Runs the *same* stage functions and the same NTT code the GPU kernels run
 * (the GEMM NTT executes its INT8 matrix products with plain loops), so the
 * CPU test-suite validates the arithmetic that ends up on the GPU. It is also
 * a usable reference implementation (not tuned for speed).
 */
#pragma once
#include "kyber_kem.h"

namespace kyber {
namespace cpu {

enum class NttBackend { ALU, GEMM_TENSOR_ALGORITHM };

struct Ctx {
  NttBackend ntt = NttBackend::ALU;
  GemmScratch sc;
};

static void ntt_polys(Ctx& c, coef_t* ws, int first, int count, bool inverse) {
  for (int p = 0; p < count; p++) {
    coef_t* f = ws_poly(ws, first + p);
    if (c.ntt == NttBackend::ALU) {
      inverse ? invntt_alu(f) : ntt_alu(f);
    } else {
      inverse ? ntt_gemm_inv(f, &KY_GEMM_H, &c.sc) : ntt_gemm_fwd(f, &KY_GEMM_H, &c.sc);
    }
  }
}

/* Deterministic ("internal") variants take the random inputs explicitly so
 * they can be checked against known-answer vectors. */
static void keygen_internal(Ctx& c, uint8_t* ek, uint8_t* dk, const uint8_t d[32], const uint8_t z[32]) {
  coef_t ws[WS_POLYS * N];
  kg_stage1(d, ws, ek);
  ntt_polys(c, ws, 0, 2 * K, false);
  kg_stage2(ws, z, ek, dk);
}

static int encaps_internal(Ctx& c, const uint8_t* ek, const uint8_t m[32], uint8_t* ct, uint8_t* ss) {
  coef_t ws[WS_POLYS * N];
  OpState st;
  enc_stage1(ek, m, ws, &st);
  ntt_polys(c, ws, WS_Y, K, false);
  enc_stage2(ek, ws);
  ntt_polys(c, ws, WS_OUT, K + 1, true);
  const int status = (int)st.status;
  enc_finish(ws, &st, ct, ss);
  return status;
}

static int decaps(Ctx& c, const uint8_t* dk, const uint8_t* ct, uint8_t* ss) {
  coef_t ws[WS_POLYS * N];
  OpState st;
  dec_stage1(dk, ct, ws, &st);
  ntt_polys(c, ws, WS_Y, K, false);
  dec_stage2(dk, ws);
  ntt_polys(c, ws, WS_OUT, 1, true);
  dec_stage3(dk, ct, ws, &st);
  ntt_polys(c, ws, WS_Y, K, false);
  enc_stage2(dk + 384 * K, ws);
  ntt_polys(c, ws, WS_OUT, K + 1, true);
  const int status = (int)st.status;
  dec_stage5(ws, ct, &st, ss);
  return status;
}

/* FIPS 203 sec. 7.2 / 7.3 key checks (public-data checks, early exit is fine). */
static bool ek_check(const uint8_t* ek) { return ek_invalid(ek) == 0; }
static bool dk_check(const uint8_t* dk) {
  uint8_t h[32];
  sha3_256(h, dk + 384 * K, EK_BYTES);
  return ct_verify(h, dk + 768 * K + 32, 32) == 0 && ek_invalid(dk + 384 * K) == 0;
}

}  // namespace cpu
}  // namespace kyber
