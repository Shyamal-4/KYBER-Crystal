/*
 * keccak.h -- Keccak-f[1600], SHA3-256/512 and SHAKE128/256 (FIPS 202).
 * Single-thread, host/device, no secret-dependent control flow or indexing
 * (the permutation is a fixed sequence of 64-bit XOR/AND/NOT/rotate).
 */
#pragma once
#include "kyber_common.h"

namespace kyber {

enum : int { SHAKE128_RATE = 168, SHAKE256_RATE = 136, SHA3_256_RATE = 136, SHA3_512_RATE = 72 };

struct KeccakState {
  uint64_t s[25];
  uint32_t pos; /* bytes absorbed into / squeezed from the current block */
};

KY_HD KY_INLINE uint64_t rotl64(uint64_t x, int n) { return (x << n) | (x >> (64 - n)); }

KY_HD static void keccak_f1600(uint64_t s[25]) {
  static const uint64_t RC[24] = {
      0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
      0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
      0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
      0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
      0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
      0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL};
  static const int ROTC[24] = {1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14,
                               27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44};
  static const int PILN[24] = {10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4,
                               15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1};
  uint64_t bc[5], t;
  for (int round = 0; round < 24; round++) {
    /* theta */
    KY_UNROLL
    for (int i = 0; i < 5; i++) bc[i] = s[i] ^ s[i + 5] ^ s[i + 10] ^ s[i + 15] ^ s[i + 20];
    KY_UNROLL
    for (int i = 0; i < 5; i++) {
      t = bc[(i + 4) % 5] ^ rotl64(bc[(i + 1) % 5], 1);
      KY_UNROLL
      for (int j = 0; j < 25; j += 5) s[j + i] ^= t;
    }
    /* rho + pi */
    t = s[1];
    KY_UNROLL
    for (int i = 0; i < 24; i++) {
      const int j = PILN[i];
      const uint64_t tmp = s[j];
      s[j] = rotl64(t, ROTC[i]);
      t = tmp;
    }
    /* chi */
    KY_UNROLL
    for (int j = 0; j < 25; j += 5) {
      KY_UNROLL
      for (int i = 0; i < 5; i++) bc[i] = s[j + i];
      KY_UNROLL
      for (int i = 0; i < 5; i++) s[j + i] ^= (~bc[(i + 1) % 5]) & bc[(i + 2) % 5];
    }
    /* iota */
    s[0] ^= RC[round];
  }
}

KY_HD static void keccak_init(KeccakState* st) {
  for (int i = 0; i < 25; i++) st->s[i] = 0;
  st->pos = 0;
}

KY_HD static void keccak_absorb(KeccakState* st, uint32_t rate, const uint8_t* in, size_t len) {
  uint32_t pos = st->pos;
  for (size_t i = 0; i < len; i++) {
    st->s[pos >> 3] ^= (uint64_t)in[i] << (8 * (pos & 7));
    if (++pos == rate) {
      keccak_f1600(st->s);
      pos = 0;
    }
  }
  st->pos = pos;
}

/* Pad (domain-separation byte ds: 0x06 SHA3, 0x1F SHAKE) and switch to squeezing. */
KY_HD static void keccak_finalize(KeccakState* st, uint32_t rate, uint8_t ds) {
  st->s[st->pos >> 3] ^= (uint64_t)ds << (8 * (st->pos & 7));
  st->s[(rate - 1) >> 3] ^= (uint64_t)0x80 << (8 * ((rate - 1) & 7));
  keccak_f1600(st->s);
  st->pos = 0;
}

KY_HD static void keccak_squeeze(KeccakState* st, uint32_t rate, uint8_t* out, size_t len) {
  uint32_t pos = st->pos;
  for (size_t i = 0; i < len; i++) {
    if (pos == rate) {
      keccak_f1600(st->s);
      pos = 0;
    }
    out[i] = (uint8_t)(st->s[pos >> 3] >> (8 * (pos & 7)));
    pos++;
  }
  st->pos = pos;
}

/* ---- one-shot helpers ---------------------------------------------------- */
KY_HD static void sha3_256(uint8_t out[32], const uint8_t* in, size_t len) {
  KeccakState st; keccak_init(&st);
  keccak_absorb(&st, SHA3_256_RATE, in, len);
  keccak_finalize(&st, SHA3_256_RATE, 0x06);
  keccak_squeeze(&st, SHA3_256_RATE, out, 32);
  secure_zero(&st, sizeof st);
}

KY_HD static void sha3_512(uint8_t out[64], const uint8_t* in, size_t len) {
  KeccakState st; keccak_init(&st);
  keccak_absorb(&st, SHA3_512_RATE, in, len);
  keccak_finalize(&st, SHA3_512_RATE, 0x06);
  keccak_squeeze(&st, SHA3_512_RATE, out, 64);
  secure_zero(&st, sizeof st);
}

/* SHAKE256 over (a || b); b may be empty. */
KY_HD static void shake256_2(uint8_t* out, size_t outlen, const uint8_t* a, size_t alen,
                             const uint8_t* b, size_t blen) {
  KeccakState st; keccak_init(&st);
  keccak_absorb(&st, SHAKE256_RATE, a, alen);
  if (blen) keccak_absorb(&st, SHAKE256_RATE, b, blen);
  keccak_finalize(&st, SHAKE256_RATE, 0x1F);
  keccak_squeeze(&st, SHAKE256_RATE, out, outlen);
  secure_zero(&st, sizeof st);
}

KY_HD static void shake256(uint8_t* out, size_t outlen, const uint8_t* in, size_t inlen) {
  shake256_2(out, outlen, in, inlen, 0, 0);
}

}  // namespace kyber
