/*
 * kyber_kem.h -- ML-KEM (FIPS 203) KeyGen / Encaps / Decaps as a pipeline of
 * single-thread "stage" functions separated by batched NTT passes:
 *
 *   KeyGen : kg_stage1 -> NTT(2K polys)        -> kg_stage2
 *   Encaps : enc_stage1-> NTT(K polys)         -> enc_stage2 -> invNTT(K+1) -> enc_stage3
 *   Decaps : dec_stage1-> NTT(K) -> dec_stage2 -> invNTT(1) -> dec_stage3
 *            -> NTT(K) -> enc_stage2 -> invNTT(K+1) -> dec_stage5
 *
 * Each stage is `KY_HD`: on the GPU one thread runs one operation (thousands of
 * independent operations per launch); on the CPU the very same code is run by
 * the test-suite. The NTT passes are warp-per-polynomial kernels (ALU or
 * Tensor-Core, see kyber_ntt.h).
 *
 * Security properties implemented here (details in SECURITY.md):
 *   - FO transform with re-encryption and IMPLICIT REJECTION (Alg. 18): on a
 *     malformed ciphertext the pseudorandom key J(z||c) is returned; the
 *     selection is a constant-time mask (ct_cmov), the comparison is
 *     ct_verify -- no branch, no early exit, no error oracle.
 *   - Input validation of keys (FIPS 203 sec. 7.2 / 7.3).
 *   - Secrets (seeds, sigma, r, noise polys, K-bar, s_hat) are wiped with
 *     secure_zero when no longer needed.
 *   - Rejection sampling only ever runs on the public matrix seed rho.
 */
#pragma once
#include "kyber_ntt.h"

namespace kyber {

/* Per-operation scratch that must survive between kernel launches. */
struct OpState {
  uint8_t m[32];     /* message m (encaps) / recovered m' (decaps)            */
  uint8_t K[32];     /* shared key candidate K / K'                           */
  uint8_t Kbar[32];  /* implicit-rejection key J(z||c)                        */
  uint32_t status;   /* Status                                                */
  uint8_t pad[28];
};
static_assert(sizeof(OpState) == STATE_BYTES, "OpState size");

KY_HD KY_INLINE coef_t* ws_poly(coef_t* ws, int idx) { return ws + (size_t)idx * N; }

/* =============================================================== KeyGen */
/* Alg. 13 steps 1-3: (rho, sigma) = G(d || k); sample s and e (not yet NTT'd)
 * into ws[WS_Y..) and ws[WS_E1..). rho is written to the tail of ek. */
KY_HD static void kg_stage1(const uint8_t d[32], coef_t* ws, uint8_t* ek) {
  uint8_t in[33], g[64];
  for (int i = 0; i < 32; i++) in[i] = d[i];
  in[32] = (uint8_t)K;
  sha3_512(g, in, 33);
  for (int i = 0; i < 32; i++) ek[384 * K + i] = g[i]; /* rho */
  const uint8_t* sigma = g + 32;
  for (int i = 0; i < K; i++) poly_getnoise(ws_poly(ws, WS_Y + i), sigma, (uint8_t)i, ETA1);
  for (int i = 0; i < K; i++) poly_getnoise(ws_poly(ws, WS_E1 + i), sigma, (uint8_t)(K + i), ETA1);
  secure_zero(in, sizeof in);
  secure_zero(g, sizeof g);
}

/* Alg. 13 steps 8-19 and Alg. 16: t_hat = A_hat o s_hat + e_hat; assemble
 * ek = t_hat || rho and dk = s_hat || ek || H(ek) || z. Input: s_hat, e_hat. */
KY_HD static void kg_stage2(coef_t* ws, const uint8_t z[32], uint8_t* ek, uint8_t* dk) {
  coef_t a[N], t[N];
  const uint8_t* rho = ek + 384 * K;
  for (int i = 0; i < K; i++) {
    poly_copy(t, ws_poly(ws, WS_E1 + i));
    for (int j = 0; j < K; j++) {
      gen_matrix_poly(a, rho, (uint8_t)j, (uint8_t)i); /* A_hat[i][j] */
      poly_basemul_acc(t, a, ws_poly(ws, WS_Y + j));
    }
    poly_tobytes(ek + 384 * i, t);
  }
  for (int i = 0; i < K; i++) poly_tobytes(dk + 384 * i, ws_poly(ws, WS_Y + i));
  for (int i = 0; i < EK_BYTES; i++) dk[384 * K + i] = ek[i];
  sha3_256(dk + 768 * K + 32, ek, EK_BYTES);
  for (int i = 0; i < 32; i++) dk[768 * K + 64 + i] = z[i];
  secure_zero(ws, (size_t)2 * K * N * sizeof(coef_t));
  secure_zero(t, sizeof t);
}

/* =============================================================== Encaps */
KY_HD static uint32_t ek_invalid(const uint8_t* ek) {
  uint32_t bad = 0;
  for (int i = 0; i < K; i++) bad |= poly_bytes_invalid(ek + 384 * i);
  return bad;
}

/* y, e1, e2 from the 32-byte coins r (Alg. 14 steps 9-17). */
KY_HD static void enc_sample(const uint8_t r[32], coef_t* ws) {
  for (int i = 0; i < K; i++) poly_getnoise(ws_poly(ws, WS_Y + i), r, (uint8_t)i, ETA1);
  for (int i = 0; i < K; i++) poly_getnoise(ws_poly(ws, WS_E1 + i), r, (uint8_t)(K + i), ETA2);
  poly_getnoise(ws_poly(ws, WS_E2), r, (uint8_t)(2 * K), ETA2);
}

/* Alg. 17 steps 1-3: validate ek, (K, r) = G(m || H(ek)); sample y,e1,e2. */
KY_HD static void enc_stage1(const uint8_t* ek, const uint8_t m[32], coef_t* ws, OpState* st) {
  st->status = ek_invalid(ek) ? (uint32_t)ERR_EK_CHECK : (uint32_t)OK;
  uint8_t in[64], g[64];
  for (int i = 0; i < 32; i++) in[i] = m[i];
  sha3_256(in + 32, ek, EK_BYTES);
  sha3_512(g, in, 64);
  for (int i = 0; i < 32; i++) {
    st->m[i] = m[i];
    st->K[i] = g[i];
  }
  enc_sample(g + 32, ws);
  secure_zero(in, sizeof in);
  secure_zero(g, sizeof g);
}

/* After NTT(y): u_hat = A_hat^T o y_hat, v_hat = t_hat^T o y_hat -> ws[WS_OUT..]
 * `ek` may be a standalone encapsulation key or the copy embedded in dk. */
KY_HD static void enc_stage2(const uint8_t* ek, coef_t* ws) {
  coef_t a[N], acc[N], th[N];
  const uint8_t* rho = ek + 384 * K;
  for (int i = 0; i < K; i++) {
    poly_zero(acc);
    for (int j = 0; j < K; j++) {
      gen_matrix_poly(a, rho, (uint8_t)i, (uint8_t)j); /* A_hat^T[i][j] = A_hat[j][i] */
      poly_basemul_acc(acc, a, ws_poly(ws, WS_Y + j));
    }
    poly_copy(ws_poly(ws, WS_OUT + i), acc);
  }
  poly_zero(acc);
  for (int j = 0; j < K; j++) {
    poly_frombytes(th, ek + 384 * j);
    poly_basemul_acc(acc, th, ws_poly(ws, WS_Y + j));
  }
  poly_copy(ws_poly(ws, WS_OUT + K), acc);
  secure_zero(acc, sizeof acc);
}

/* After invNTT: u = u + e1, v = v + e2 + mu(m); Compress + ByteEncode -> ct. */
KY_HD static void enc_stage3(coef_t* ws, const uint8_t m[32], uint8_t* ct) {
  coef_t tmp[N], mu[N];
  for (int i = 0; i < K; i++) {
    poly_add(tmp, ws_poly(ws, WS_OUT + i), ws_poly(ws, WS_E1 + i));
    poly_compress(ct + 32 * DU * i, tmp, DU);
  }
  poly_frommsg(mu, m);
  poly_add(tmp, ws_poly(ws, WS_OUT + K), ws_poly(ws, WS_E2));
  poly_add(tmp, tmp, mu);
  poly_compress(ct + 32 * DU * K, tmp, DV);
  secure_zero(tmp, sizeof tmp);
  secure_zero(mu, sizeof mu);
}

/* Encaps epilogue: emit ciphertext (via enc_stage3) and shared key; on an
 * invalid ek outputs are zeroised and the status reports the error. */
KY_HD static void enc_finish(coef_t* ws, OpState* st, uint8_t* ct, uint8_t* ss) {
  enc_stage3(ws, st->m, ct);
  const uint32_t bad = st->status;      /* public: depends on ek only */
  for (int i = 0; i < SS_BYTES; i++) ss[i] = bad ? 0 : st->K[i];
  if (bad) for (int i = 0; i < CT_BYTES; i++) ct[i] = 0;
  secure_zero(ws, (size_t)WS_POLYS * N * sizeof(coef_t));
  secure_zero(st->m, sizeof st->m);
  secure_zero(st->K, sizeof st->K);
}

/* =============================================================== Decaps */
/* Alg. 18 prologue: check H(ek) stored in dk, Decompress_du the u-part of c. */
KY_HD static void dec_stage1(const uint8_t* dk, const uint8_t* ct, coef_t* ws, OpState* st) {
  uint8_t h[32];
  sha3_256(h, dk + 384 * K, EK_BYTES);
  st->status = ct_verify(h, dk + 768 * K + 32, 32) ? (uint32_t)ERR_DK_CHECK : (uint32_t)OK;
  for (int i = 0; i < K; i++) poly_decompress(ws_poly(ws, WS_Y + i), ct + 32 * DU * i, DU);
}

/* After NTT(u'): w_hat = s_hat^T o u_hat -> ws[WS_OUT]. */
KY_HD static void dec_stage2(const uint8_t* dk, coef_t* ws) {
  coef_t acc[N], sh[N];
  poly_zero(acc);
  for (int i = 0; i < K; i++) {
    poly_frombytes(sh, dk + 384 * i);
    poly_basemul_acc(acc, sh, ws_poly(ws, WS_Y + i));
  }
  poly_copy(ws_poly(ws, WS_OUT), acc);
  secure_zero(acc, sizeof acc);
  secure_zero(sh, sizeof sh);
}

/* After invNTT(w): m' = Compress_1(v' - w); (K', r') = G(m' || h);
 * K-bar = J(z || c); sample y,e1,e2 from r' for the re-encryption. */
KY_HD static void dec_stage3(const uint8_t* dk, const uint8_t* ct, coef_t* ws, OpState* st) {
  coef_t vp[N], w[N];
  poly_decompress(vp, ct + 32 * DU * K, DV);
  poly_sub(w, vp, ws_poly(ws, WS_OUT));
  uint8_t in[64], g[64];
  poly_tomsg(in, w);                                   /* m' */
  const uint8_t* h = dk + 768 * K + 32;
  const uint8_t* z = dk + 768 * K + 64;
  for (int i = 0; i < 32; i++) in[32 + i] = h[i];
  sha3_512(g, in, 64);
  for (int i = 0; i < 32; i++) {
    st->m[i] = in[i];
    st->K[i] = g[i];
  }
  shake256_2(st->Kbar, 32, z, 32, ct, CT_BYTES);       /* J(z || c) */
  enc_sample(g + 32, ws);
  secure_zero(vp, sizeof vp);
  secure_zero(w, sizeof w);
  secure_zero(in, sizeof in);
  secure_zero(g, sizeof g);
}

/* After enc_stage2 + invNTT: re-encrypt, compare, select key in constant time. */
KY_HD static void dec_stage5(coef_t* ws, const uint8_t* ct, OpState* st, uint8_t* ss) {
  uint8_t cp[CT_BYTES];
  enc_stage3(ws, st->m, cp);
  const uint32_t neq = ct_verify(ct, cp, CT_BYTES);    /* 1 iff c != c'      */
  uint8_t out[SS_BYTES];
  for (int i = 0; i < SS_BYTES; i++) out[i] = st->K[i];
  ct_cmov(out, st->Kbar, SS_BYTES, neq);               /* implicit rejection */
  const uint32_t bad = st->status;                     /* public: dk check   */
  for (int i = 0; i < SS_BYTES; i++) ss[i] = bad ? 0 : out[i];
  secure_zero(out, sizeof out);
  secure_zero(cp, sizeof cp);
  secure_zero(ws, (size_t)WS_POLYS * N * sizeof(coef_t));
  secure_zero(st->m, sizeof st->m);
  secure_zero(st->K, sizeof st->K);
  secure_zero(st->Kbar, sizeof st->Kbar);
}

}  // namespace kyber
