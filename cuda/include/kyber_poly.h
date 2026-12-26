/*
 * kyber_poly.h -- polynomial arithmetic, sampling, (de)compression, encoding.
 *
 * A polynomial is uint16_t[256] with every coefficient kept canonical in
 * [0, q). Algorithm numbers refer to FIPS 203.
 *
 * Secret-handling: poly_cbd, poly_compress, poly_frommsg/tomsg, add/sub,
 * basemul and the encoders contain no secret-dependent branches or indices.
 * The only data-dependent control flow is rejection sampling of the public
 * matrix A (gen_matrix_poly), whose input rho is public.
 */
#pragma once
#include "keccak.h"
#include "kyber_tables.h"

namespace kyber {

typedef uint16_t coef_t;

KY_HD KY_INLINE uint32_t zeta_at(int i) {
#ifdef __CUDA_ARCH__
  return KY_ZETAS_D[i];
#else
  return KY_ZETAS_H[i];
#endif
}

/* ------------------------------------------------------------- arithmetic */
KY_HD static void poly_add(coef_t* r, const coef_t* a, const coef_t* b) {
  for (int i = 0; i < N; i++) r[i] = (coef_t)fq_add(a[i], b[i]);
}
KY_HD static void poly_sub(coef_t* r, const coef_t* a, const coef_t* b) {
  for (int i = 0; i < N; i++) r[i] = (coef_t)fq_sub(a[i], b[i]);
}
KY_HD static void poly_copy(coef_t* r, const coef_t* a) {
  for (int i = 0; i < N; i++) r[i] = a[i];
}
KY_HD static void poly_zero(coef_t* r) {
  for (int i = 0; i < N; i++) r[i] = 0;
}

/* r += a o b in the NTT domain (FIPS 203 Alg. 11/12, MultiplyNTTs). */
KY_HD static void poly_basemul_acc(coef_t* r, const coef_t* a, const coef_t* b) {
  for (int i = 0; i < 64; i++) {
    const uint32_t g = zeta_at(64 + i);
    for (int h = 0; h < 2; h++) {
      const int o = 4 * i + 2 * h;
      const uint32_t gam = h ? (uint32_t)Q - g : g; /* g != 0, so Q-g in [1,q) */
      const uint32_t a0 = a[o], a1 = a[o + 1], b0 = b[o], b1 = b[o + 1];
      const uint32_t t = fq_mul(fq_mul(a1, b1), gam);
      const uint32_t c0 = fq_add(fq_mul(a0, b0), t);
      const uint32_t c1 = fq_add(fq_mul(a0, b1), fq_mul(a1, b0));
      r[o] = (coef_t)fq_add(r[o], c0);
      r[o + 1] = (coef_t)fq_add(r[o + 1], c1);
    }
  }
}

/* ----------------------------------------------------------- bit packing */
/* ByteEncode_d for d in 1..12 (values must be < 2^d). Control flow depends on
 * i and d only. */
KY_HD static void bytes_encode(uint8_t* out, const coef_t* f, int d) {
  uint32_t acc = 0;
  int bits = 0, idx = 0;
  for (int i = 0; i < N; i++) {
    acc |= (uint32_t)f[i] << bits;
    bits += d;
    while (bits >= 8) {
      out[idx++] = (uint8_t)acc;
      acc >>= 8;
      bits -= 8;
    }
  }
}

/* ByteDecode_d: raw d-bit values, no modular reduction. */
KY_HD static void bytes_decode(coef_t* f, const uint8_t* in, int d) {
  uint32_t acc = 0;
  int bits = 0, idx = 0;
  const uint32_t mask = (1u << d) - 1u;
  for (int i = 0; i < N; i++) {
    while (bits < d) {
      acc |= (uint32_t)in[idx++] << bits;
      bits += 8;
    }
    f[i] = (coef_t)(acc & mask);
    acc >>= d;
    bits -= d;
  }
}

/* ByteEncode_12 / ByteDecode_12 (decode reduces mod q: 12-bit < 2q). */
KY_HD static void poly_tobytes(uint8_t* out, const coef_t* a) { bytes_encode(out, a, 12); }
KY_HD static void poly_frombytes(coef_t* r, const uint8_t* in) {
  bytes_decode(r, in, 12);
  for (int i = 0; i < N; i++) r[i] = (coef_t)csubq(r[i]);
}

/* Modulus check of FIPS 203 sec. 7.2 for one polynomial: returns 1 if some
 * 12-bit field is >= q (i.e. ByteEncode(ByteDecode(x)) != x). Public data. */
KY_HD static uint32_t poly_bytes_invalid(const uint8_t* in) {
  coef_t tmp[N];
  bytes_decode(tmp, in, 12);
  uint32_t bad = 0;
  for (int i = 0; i < N; i++) bad |= (uint32_t)(tmp[i] >= (uint32_t)Q);
  return bad;
}

/* Compress then ByteEncode_d / ByteDecode_d then Decompress. */
KY_HD static void poly_compress(uint8_t* out, const coef_t* a, int d) {
  coef_t t[N];
  for (int i = 0; i < N; i++) t[i] = (coef_t)compress_d(a[i], d);
  bytes_encode(out, t, d);
}
KY_HD static void poly_decompress(coef_t* r, const uint8_t* in, int d) {
  bytes_decode(r, in, d);
  for (int i = 0; i < N; i++) r[i] = (coef_t)decompress_d(r[i], d);
}

/* 32-byte message <-> polynomial (Decompress_1 / Compress_1). */
KY_HD static void poly_frommsg(coef_t* r, const uint8_t m[32]) {
  for (int i = 0; i < N; i++) {
    const uint32_t bit = (m[i >> 3] >> (i & 7)) & 1u;
    r[i] = (coef_t)((0u - bit) & (uint32_t)((Q + 1) / 2)); /* 0 or 1665 */
  }
}
KY_HD static void poly_tomsg(uint8_t m[32], const coef_t* a) {
  for (int i = 0; i < 32; i++) m[i] = 0;
  for (int i = 0; i < N; i++) m[i >> 3] |= (uint8_t)(compress_d(a[i], 1) << (i & 7));
}

/* ------------------------------------------------------------ sampling */
/* Alg. 7 SampleNTT with XOF = SHAKE128(rho || x || y). Rejection sampling over
 * the PUBLIC seed rho: variable running time leaks nothing secret. */
KY_HD static void gen_matrix_poly(coef_t* a, const uint8_t rho[32], uint8_t x, uint8_t y) {
  KeccakState st;
  keccak_init(&st);
  keccak_absorb(&st, SHAKE128_RATE, rho, 32);
  uint8_t xy[2] = {x, y};
  keccak_absorb(&st, SHAKE128_RATE, xy, 2);
  keccak_finalize(&st, SHAKE128_RATE, 0x1F);
  uint8_t buf[SHAKE128_RATE];
  int ctr = 0;
  while (ctr < N) {
    keccak_squeeze(&st, SHAKE128_RATE, buf, SHAKE128_RATE);
    for (int p = 0; p + 3 <= SHAKE128_RATE && ctr < N; p += 3) {
      const uint32_t d1 = buf[p] | ((uint32_t)(buf[p + 1] & 0x0F) << 8);
      const uint32_t d2 = (buf[p + 1] >> 4) | ((uint32_t)buf[p + 2] << 4);
      if (d1 < (uint32_t)Q) a[ctr++] = (coef_t)d1;
      if (d2 < (uint32_t)Q && ctr < N) a[ctr++] = (coef_t)d2;
    }
  }
}

/* Alg. 8 SamplePolyCBD_eta, generic in eta; reads 64*eta bytes. */
KY_HD static void poly_cbd(coef_t* r, const uint8_t* buf, int eta) {
  for (int i = 0; i < N; i++) {
    uint32_t x = 0, y = 0;
    for (int j = 0; j < eta; j++) {
      const int bx = 2 * i * eta + j, by = 2 * i * eta + eta + j;
      x += (buf[bx >> 3] >> (bx & 7)) & 1u;
      y += (buf[by >> 3] >> (by & 7)) & 1u;
    }
    r[i] = (coef_t)csubq(x + (uint32_t)Q - y); /* x - y in [-3,3] */
  }
}

/* PRF_eta(sigma, nonce) = SHAKE256(sigma || nonce, 64 eta), then CBD. */
KY_HD static void poly_getnoise(coef_t* r, const uint8_t seed[32], uint8_t nonce, int eta) {
  uint8_t buf[64 * 3];
  shake256_2(buf, 64 * eta, seed, 32, &nonce, 1);
  poly_cbd(r, buf, eta);
  secure_zero(buf, sizeof buf);
}

}  // namespace kyber
