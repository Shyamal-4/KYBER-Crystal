/*
 * test_cpu.cpp -- host-side verification of everything that does not need a GPU.
 *
 *   build:  make test-cpu            (K=3, ML-KEM-768)   or   make test-cpu-all
 *
 * 1. primitives   : SHA3 / SHAKE vs known values, exhaustive Barrett / div_q /
 *                   Compress / Decompress checks.
 * 2. NTT          : ALU NTT == GEMM (tensor-core algorithm) NTT, round trips,
 *                   and equality with the educational Python NTT (ntt_vectors.txt).
 * 3. KAT          : NIST ACVP + kyber-py vectors (keygen, encaps, decaps incl.
 *                   implicit rejection, ek/dk checks) for BOTH NTT back-ends.
 * 4. behaviour    : tampered ciphertext -> implicit rejection key, wrong dk.
 */
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "kat_util.h"
#include "kyber_cpu.h"

using namespace kyber;

static int g_fail = 0, g_pass = 0;
#define CHECK(cond, ...)                                  \
  do {                                                    \
    if (cond) { g_pass++; }                               \
    else { g_fail++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } \
  } while (0)

/* ------------------------------------------------------------- primitives */
static void test_primitives() {
  uint8_t o[64];
  sha3_256(o, (const uint8_t*)"abc", 3);
  CHECK(hex(o, 32) == "3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532", "sha3-256(abc)");
  sha3_512(o, (const uint8_t*)"abc", 3);
  CHECK(hex(o, 64).substr(0, 32) == "b751850b1a57168a5693cd924b6b096e", "sha3-512(abc)");
  shake256(o, 32, (const uint8_t*)"", 0);
  CHECK(hex(o, 32) == "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f", "shake256('')");
  { KeccakState st; keccak_init(&st); keccak_finalize(&st, SHAKE128_RATE, 0x1F); keccak_squeeze(&st, SHAKE128_RATE, o, 32);
    CHECK(hex(o, 32) == "7f9c2ba4e88f827d616045507605853ed73b8093f6efbc88eb1a6eacfa66ef26", "shake128('')"); }

  /* long multi-block input + incremental squeeze == one-shot */
  std::vector<uint8_t> big(1000);
  for (size_t i = 0; i < big.size(); i++) big[i] = (uint8_t)(i * 7 + 3);
  uint8_t a[400], b[400];
  shake256(a, 400, big.data(), big.size());
  KeccakState st; keccak_init(&st);
  keccak_absorb(&st, SHAKE256_RATE, big.data(), 333);
  keccak_absorb(&st, SHAKE256_RATE, big.data() + 333, 667);
  keccak_finalize(&st, SHAKE256_RATE, 0x1F);
  keccak_squeeze(&st, SHAKE256_RATE, b, 1);
  keccak_squeeze(&st, SHAKE256_RATE, b + 1, 399);
  CHECK(memcmp(a, b, 400) == 0, "incremental absorb/squeeze");

  /* modular arithmetic: exhaustive over the ranges the code relies on */
  bool ok = true;
  for (uint32_t x = 0; x < (1u << 24); x += 1) ok &= (mod_q(x) == x % Q);
  for (uint64_t x = 0xFFFFFFFFull - 2000000; x <= 0xFFFFFFFFull; x++) ok &= (mod_q((uint32_t)x) == x % Q);
  CHECK(ok, "mod_q");
  ok = true;
  for (uint32_t n = 0; n < (3328u << 11) + 2000; n++) ok &= (div_q(n) == n / Q);
  CHECK(ok, "div_q exact");
  ok = true;
  const int ds[] = {1, 4, 5, 10, 11};
  for (int d : ds)
    for (uint32_t x = 0; x < (uint32_t)Q; x++) {
      /* reference: round-half-up of 2^d x / q, in 64-bit integer arithmetic */
      const uint64_t num = ((uint64_t)x << (d + 1)) + Q, den = 2ull * Q;
      ok &= (compress_d(x, d) == (uint32_t)((num / den) & ((1u << d) - 1)));
    }
  CHECK(ok, "compress_d");
  ok = true;
  for (int d : ds)
    for (uint32_t y = 0; y < (1u << d); y++) {
      const uint64_t num = ((uint64_t)Q * y << 1) + (1ull << d), den = 1ull << (d + 1);
      ok &= (decompress_d(y, d) == (uint32_t)(num / den));
    }
  CHECK(ok, "decompress_d");
  /* compress/decompress error bound |x' - x| <= round(q / 2^(d+1)) */
  ok = true;
  for (int d : ds)
    for (uint32_t x = 0; x < (uint32_t)Q; x++) {
      int diff = (int)decompress_d(compress_d(x, d), d) - (int)x;
      if (diff > Q / 2) diff -= Q;
      if (diff < -Q / 2) diff += Q;
      ok &= (std::abs(diff) <= (Q + (1 << (d + 1)) - 1) / (1 << (d + 1)));
    }
  CHECK(ok, "compress error bound");

  /* encode/decode round trip for every d used */
  std::mt19937 rng(1);
  for (int d : {1, 4, 5, 10, 11, 12}) {
    coef_t f[N], g[N]; uint8_t buf[384];
    for (int i = 0; i < N; i++) f[i] = rng() & ((1u << d) - 1);
    bytes_encode(buf, f, d); bytes_decode(g, buf, d);
    CHECK(memcmp(f, g, sizeof f) == 0, "bytes_encode/decode d=%d", d);
  }
  /* tables */
  CHECK(zeta_at(0) == 1 && zeta_at(1) == 1729 && zeta_at(64) == 17, "zeta table anchors");
}

/* -------------------------------------------------------------------- NTT */
static void test_ntt(const char* vecfile) {
  std::mt19937 rng(42);
  cpu::Ctx c;
  int bad_eq = 0, bad_rt = 0, bad_rt2 = 0;
  for (int it = 0; it < 500; it++) {
    coef_t f[N], a[N], b[N];
    for (int i = 0; i < N; i++) f[i] = rng() % Q;
    if (it == 0) for (int i = 0; i < N; i++) f[i] = Q - 1;   /* extreme: all 3328 */
    if (it == 1) for (int i = 0; i < N; i++) f[i] = 0;
    memcpy(a, f, sizeof f); memcpy(b, f, sizeof f);
    ntt_alu(a);
    ntt_gemm_fwd(b, &KY_GEMM_H, &c.sc);
    if (memcmp(a, b, sizeof a)) bad_eq++;
    coef_t a2[N], b2[N]; memcpy(a2, a, sizeof a); memcpy(b2, b, sizeof b);
    invntt_alu(a2); ntt_gemm_inv(b2, &KY_GEMM_H, &c.sc);
    if (memcmp(a2, f, sizeof f)) bad_rt++;       /* alu round trip   */
    if (memcmp(b2, f, sizeof f)) bad_rt2++;      /* gemm round trip  */
    /* cross: gemm forward then ALU inverse, and vice versa */
    coef_t x[N], y[N]; memcpy(x, b, sizeof b); memcpy(y, a, sizeof a);
    invntt_alu(x); ntt_gemm_inv(y, &KY_GEMM_H, &c.sc);
    if (memcmp(x, f, sizeof f) || memcmp(y, f, sizeof f)) bad_rt++;
  }
  CHECK(bad_eq == 0, "ALU NTT != GEMM NTT in %d/500 cases", bad_eq);
  CHECK(bad_rt == 0 && bad_rt2 == 0, "NTT round trip (alu=%d gemm=%d)", bad_rt, bad_rt2);

  /* convolution theorem: NTT-domain basemul == schoolbook negacyclic product */
  for (int it = 0; it < 20; it++) {
    coef_t f[N], g[N], h[N] = {0}, fh[N], gh[N], hh[N] = {0};
    for (int i = 0; i < N; i++) { f[i] = rng() % Q; g[i] = rng() % Q; }
    std::vector<int64_t> prod(2 * N, 0);
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) prod[i + j] += (int64_t)f[i] * g[j];
    for (int i = 0; i < N; i++) { int64_t v = (prod[i] - prod[i + N]) % Q; if (v < 0) v += Q; h[i] = (coef_t)v; }
    memcpy(fh, f, sizeof f); memcpy(gh, g, sizeof g);
    ntt_gemm_fwd(fh, &KY_GEMM_H, &c.sc); ntt_gemm_fwd(gh, &KY_GEMM_H, &c.sc);
    poly_basemul_acc(hh, fh, gh);
    ntt_gemm_inv(hh, &KY_GEMM_H, &c.sc);
    CHECK(memcmp(hh, h, sizeof h) == 0, "negacyclic convolution via GEMM NTT");
  }

  /* vectors produced by the educational Python implementation (reference/) */
  std::ifstream in(vecfile);
  if (!in) { printf("  (skip: %s not found)\n", vecfile); return; }
  std::string line; int n = 0, ok = 0;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ss(line);
    std::vector<int> v; int x;
    while (ss >> x) v.push_back(x);
    if (v.size() != 512) continue;
    coef_t f[N], e[N], a[N], b[N];
    for (int i = 0; i < N; i++) { f[i] = (coef_t)v[i]; e[i] = (coef_t)v[N + i]; }
    memcpy(a, f, sizeof f); memcpy(b, f, sizeof f);
    ntt_alu(a); ntt_gemm_fwd(b, &KY_GEMM_H, &c.sc);
    n++; ok += (!memcmp(a, e, sizeof e) && !memcmp(b, e, sizeof e));
  }
  CHECK(n > 0 && ok == n, "Python (reference/kyber_educational.py) NTT vectors: %d/%d match", ok, n);
  printf("  python NTT vectors matched: %d/%d\n", ok, n);
}

/* -------------------------------------------------------------------- KAT */
static void run_kat(const char* file, cpu::NttBackend be, const char* beName) {
  std::ifstream in(file);
  if (!in) { printf("  KAT file %s missing\n", file); CHECK(false, "missing KAT file"); return; }
  cpu::Ctx c; c.ntt = be;
  std::string line, type;
  int nkg = 0, nenc = 0, ndec = 0, nrej = 0, nek = 0, ndk = 0;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    Rec r = parse_line(line, type);
    if (type == "KEYGEN") {
      std::vector<uint8_t> ek(EK_BYTES), dk(DK_BYTES);
      cpu::keygen_internal(c, ek.data(), dk.data(), r["d"].data(), r["z"].data());
      CHECK(ek == r["ek"] && dk == r["dk"], "[%s] keygen mismatch", beName); nkg++;
    } else if (type == "ENCAPS") {
      std::vector<uint8_t> ct(CT_BYTES), ss(SS_BYTES);
      int st = cpu::encaps_internal(c, r["ek"].data(), r["m"].data(), ct.data(), ss.data());
      CHECK(st == OK && ct == r["c"] && ss == r["k"], "[%s] encaps mismatch (st=%d)", beName, st); nenc++;
    } else if (type == "DECAPS") {
      std::vector<uint8_t> ss(SS_BYTES);
      int st = cpu::decaps(c, r["dk"].data(), r["c"].data(), ss.data());
      CHECK(st == OK && ss == r["k"], "[%s] decaps mismatch (st=%d)", beName, st); ndec++;
    } else if (type == "EKCHECK") {
      CHECK(cpu::ek_check(r["ek"].data()) == (r["ok"][0] != 0), "[%s] ek check", beName); nek++;
    } else if (type == "DKCHECK") {
      CHECK(cpu::dk_check(r["dk"].data()) == (r["ok"][0] != 0), "[%s] dk check", beName); ndk++;
    }
  }
  (void)nrej;
  printf("  %-5s %-28s keygen=%d encaps=%d decaps=%d ekcheck=%d dkcheck=%d\n", beName, file, nkg, nenc, ndec, nek, ndk);
}

/* -------------------------------------------------------------- behaviour */
static void test_behaviour() {
  std::mt19937 rng(7);
  auto rb = [&](uint8_t* p, size_t n) { for (size_t i = 0; i < n; i++) p[i] = (uint8_t)rng(); };
  for (auto be : {cpu::NttBackend::ALU, cpu::NttBackend::GEMM_TENSOR_ALGORITHM}) {
    cpu::Ctx c; c.ntt = be;
    int roundtrip_ok = 0, reject_ok = 0, N_ = 40;
    for (int it = 0; it < N_; it++) {
      uint8_t d[32], z[32], m[32], ek[EK_BYTES], dk[DK_BYTES], ct[CT_BYTES], k1[32], k2[32], k3[32];
      rb(d, 32); rb(z, 32); rb(m, 32);
      cpu::keygen_internal(c, ek, dk, d, z);
      cpu::encaps_internal(c, ek, m, ct, k1);
      cpu::decaps(c, dk, ct, k2);
      roundtrip_ok += (memcmp(k1, k2, 32) == 0);
      /* flip one bit anywhere in the ciphertext -> different, deterministic key */
      uint8_t bad[CT_BYTES]; memcpy(bad, ct, sizeof ct);
      bad[rng() % CT_BYTES] ^= (uint8_t)(1u << (rng() % 8));
      cpu::decaps(c, dk, bad, k3);
      uint8_t k4[32]; cpu::decaps(c, dk, bad, k4);
      reject_ok += (memcmp(k3, k1, 32) != 0 && memcmp(k3, k4, 32) == 0);
    }
    CHECK(roundtrip_ok == N_, "round trip %d/%d", roundtrip_ok, N_);
    CHECK(reject_ok == N_, "implicit rejection %d/%d", reject_ok, N_);
  }
  /* corrupted dk (hash mismatch) must be reported and output zeroed */
  { cpu::Ctx c; uint8_t d[32] = {1}, z[32] = {2}, m[32] = {3}, ek[EK_BYTES], dk[DK_BYTES], ct[CT_BYTES], k[32];
    cpu::keygen_internal(c, ek, dk, d, z); cpu::encaps_internal(c, ek, m, ct, k);
    dk[DK_BYTES / 2] ^= 1;
    int st = cpu::decaps(c, dk, ct, k);
    uint8_t zero[32] = {0};
    CHECK(st == ERR_DK_CHECK && memcmp(k, zero, 32) == 0, "corrupt dk rejected (st=%d)", st);
    /* ek with a coefficient >= q must be rejected */
    uint8_t ek2[EK_BYTES]; memcpy(ek2, ek, sizeof ek);
    ek2[0] = 0xFF; ek2[1] |= 0x0F;  /* first 12-bit field = 4095 */
    int st2 = cpu::encaps_internal(c, ek2, m, ct, k);
    CHECK(st2 == ERR_EK_CHECK && memcmp(k, zero, 32) == 0, "invalid ek rejected (st=%d)", st2);
  }
}

int main(int argc, char** argv) {
  const char* kat = argc > 1 ? argv[1] : "tests/kat/mlkem768.txt";
  const char* nttv = argc > 2 ? argv[2] : "tests/kat/ntt_vectors.txt";
  printf("ML-KEM K=%d  ek=%d dk=%d ct=%d bytes\n", K, EK_BYTES, DK_BYTES, CT_BYTES);
  printf("[1] primitives\n"); test_primitives();
  printf("[2] NTT\n"); test_ntt(nttv);
  printf("[3] known-answer tests\n");
  run_kat(kat, cpu::NttBackend::ALU, "ALU");
  run_kat(kat, cpu::NttBackend::GEMM_TENSOR_ALGORITHM, "GEMM");
  printf("[4] behaviour\n"); test_behaviour();
  printf("\n%d checks passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
