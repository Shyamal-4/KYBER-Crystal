/*
 * test_cuda.cu -- GPU verification. Needs an NVIDIA GPU (compute >= 7.2 for the
 * Tensor-Core mode). Exit code 0 = all passed, 77 = no usable GPU (skipped).
 *
 *   make test-cuda
 *
 * For BOTH NTT modes it checks that the GPU pipeline
 *   (a) reproduces the NIST ACVP / kyber-py known answers (files in tests/kat/),
 *   (b) is bit-identical to the CPU reference on random batches,
 *   (c) round-trips and applies implicit rejection to tampered ciphertexts,
 *   (d) rejects invalid keys, and
 *   (e) behaves identically when a batch is split into chunks.
 */
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>

#include "kat_util.h"
#include "kyber_cpu.h"
#include "kyber_cuda.h"

using namespace kyber_cuda;

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...)                                                       \
  do {                                                                         \
    if (cond) g_pass++;                                                        \
    else { g_fail++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } \
  } while (0)

static void run_kat_gpu(Context* c, const char* file, const char* name) {
  std::ifstream in(file);
  if (!in) { CHECK(false, "missing %s", file); return; }
  std::string line, type;
  int nk = 0, ne = 0, nd = 0;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    Rec r = parse_line(line, type);
    if (type == "KEYGEN") {
      std::vector<uint8_t> dz(64), ek(EK_BYTES), dk(DK_BYTES);
      memcpy(dz.data(), r["d"].data(), 32); memcpy(dz.data() + 32, r["z"].data(), 32);
      int s = keygen_derand(c, 1, dz.data(), ek.data(), dk.data());
      CHECK(s == 0 && ek == r["ek"] && dk == r["dk"], "[%s] GPU keygen != KAT", name); nk++;
    } else if (type == "ENCAPS") {
      std::vector<uint8_t> ct(CT_BYTES), ss(SS_BYTES);
      int s = encaps_derand(c, 1, r["ek"].data(), 0, r["m"].data(), ct.data(), ss.data());
      CHECK(s == 0 && ct == r["c"] && ss == r["k"], "[%s] GPU encaps != KAT", name); ne++;
    } else if (type == "DECAPS") {
      std::vector<uint8_t> ss(SS_BYTES);
      int s = decaps(c, 1, r["dk"].data(), 0, r["c"].data(), ss.data());
      CHECK(s == 0 && ss == r["k"], "[%s] GPU decaps != KAT", name); nd++;
    }
  }
  printf("  [%s] KAT on GPU: keygen=%d encaps=%d decaps=%d\n", name, nk, ne, nd);
}

static void run_batch_tests(Context* c, const char* name, size_t n) {
  std::mt19937_64 rng(99);
  auto rb = [&](std::vector<uint8_t>& v) { for (auto& b : v) b = (uint8_t)rng(); };
  std::vector<uint8_t> dz(n * 64), m(n * 32);
  rb(dz); rb(m);
  std::vector<uint8_t> ek(n * EK_BYTES), dk(n * DK_BYTES), ct(n * CT_BYTES), k_enc(n * 32), k_dec(n * 32);

  CHECK(keygen_derand(c, n, dz.data(), ek.data(), dk.data()) == 0, "[%s] batch keygen status", name);
  CHECK(encaps_derand(c, n, ek.data(), EK_BYTES, m.data(), ct.data(), k_enc.data()) == 0, "[%s] batch encaps status", name);
  CHECK(decaps(c, n, dk.data(), DK_BYTES, ct.data(), k_dec.data()) == 0, "[%s] batch decaps status", name);
  CHECK(k_enc == k_dec, "[%s] GPU encaps/decaps shared keys differ", name);

  /* bit-identical to the CPU reference (spot-check every 7th op to bound runtime) */
  kyber::cpu::Ctx cc;
  size_t mism = 0, checked = 0;
  for (size_t i = 0; i < n; i += 7) {
    std::vector<uint8_t> e(EK_BYTES), d(DK_BYTES), t(CT_BYTES), k(32);
    kyber::cpu::keygen_internal(cc, e.data(), d.data(), &dz[i * 64], &dz[i * 64 + 32]);
    kyber::cpu::encaps_internal(cc, e.data(), &m[i * 32], t.data(), k.data());
    mism += (memcmp(e.data(), &ek[i * EK_BYTES], EK_BYTES) != 0) + (memcmp(d.data(), &dk[i * DK_BYTES], DK_BYTES) != 0) +
            (memcmp(t.data(), &ct[i * CT_BYTES], CT_BYTES) != 0) + (memcmp(k.data(), &k_enc[i * 32], 32) != 0);
    checked++;
  }
  CHECK(mism == 0, "[%s] GPU != CPU reference in %zu of %zu spot checks", name, mism, checked);

  /* tamper every ciphertext; GPU must return the CPU's implicit-rejection key */
  std::vector<uint8_t> bad = ct, k_rej(n * 32);
  for (size_t i = 0; i < n; i++) bad[i * CT_BYTES + (rng() % CT_BYTES)] ^= (uint8_t)(1u << (rng() % 8));
  CHECK(decaps(c, n, dk.data(), DK_BYTES, bad.data(), k_rej.data()) == 0, "[%s] tampered decaps status", name);
  size_t same_as_real = 0, cpu_mism = 0;
  for (size_t i = 0; i < n; i++) {
    same_as_real += memcmp(&k_rej[i * 32], &k_enc[i * 32], 32) == 0;
    if (i % 7 == 0) {
      uint8_t k[32];
      kyber::cpu::decaps(cc, &dk[i * DK_BYTES], &bad[i * CT_BYTES], k);
      cpu_mism += memcmp(k, &k_rej[i * 32], 32) != 0;
    }
  }
  CHECK(same_as_real == 0, "[%s] tampered ct leaked real key (%zu)", name, same_as_real);
  CHECK(cpu_mism == 0, "[%s] implicit-rejection key differs from CPU in %zu ops", name, cpu_mism);

  /* one key for the whole batch (stride 0) */
  std::vector<uint8_t> ct1(n * CT_BYTES), k1(n * 32), k2(n * 32);
  CHECK(encaps(c, n, ek.data(), 0, ct1.data(), k1.data()) == 0, "[%s] shared-ek encaps", name);
  CHECK(decaps(c, n, dk.data(), 0, ct1.data(), k2.data()) == 0, "[%s] shared-dk decaps", name);
  CHECK(k1 == k2, "[%s] shared key batch round trip", name);

  /* invalid ek in the middle of a batch is flagged and zeroed, others unaffected */
  if (n >= 3) {
    std::vector<uint8_t> ekb = ek; ekb[EK_BYTES + 0] = 0xFF; ekb[EK_BYTES + 1] |= 0x0F;
    std::vector<int> st(n); std::vector<uint8_t> t2(n * CT_BYTES), k3(n * 32);
    int rc = encaps_derand(c, n, ekb.data(), EK_BYTES, m.data(), t2.data(), k3.data(), st.data());
    uint8_t zero[32] = {0};
    CHECK(rc == kyber::ERR_EK_CHECK && st[1] == kyber::ERR_EK_CHECK && st[0] == 0 && st[2] == 0 &&
          memcmp(&k3[32], zero, 32) == 0 && memcmp(&k3[0], &k_enc[0], 32) == 0,
          "[%s] invalid ek handling (rc=%d)", name, rc);
  }
}

#ifdef KY_CUDA_EMU
static const size_t kBatch = 40, kCap = 16;     /* CPU emulation: keep it quick, still > 2 chunks */
#else
static const size_t kBatch = 2500, kCap = 1000; /* real GPU: kCap < kBatch exercises chunking */
#endif

int main() {
  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
    printf("SKIP: no CUDA device available\n");
    return 77;
  }
  cudaDeviceProp p; cudaGetDeviceProperties(&p, 0);
  printf("device: %s (sm_%d%d)  ML-KEM K=%d\n", p.name, p.major, p.minor, kyber::K);
  const char* kat = kyber::K == 2 ? "tests/kat/mlkem512.txt" : kyber::K == 3 ? "tests/kat/mlkem768.txt" : "tests/kat/mlkem1024.txt";

  struct M { NttMode m; const char* name; } modes[] = {{NttMode::CudaCores, "cuda-cores"}, {NttMode::TensorCores, "tensor-cores"}};
  for (auto& md : modes) {
    if (md.m == NttMode::TensorCores && !tensor_cores_available(0)) { printf("  [%s] skipped: needs compute >= 7.2\n", md.name); continue; }
    int st = 0;
    Context* c = create(kCap, md.m, 0, &st);
    if (!c) { printf("create failed: %s\n", status_string(st)); return 1; }
    run_kat_gpu(c, kat, md.name);
    run_batch_tests(c, md.name, kBatch);
    destroy(c);
  }
  printf("\n%d checks passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
