// timing_gpu.cu -- dudect-style timing test of the GPU decapsulation path.
//
//   make timing-gpu            (needs an NVIDIA GPU)          ./build/timing_gpu [N]
//
// Each measurement times one synchronous call decaps(batch of B ciphertexts) -- kernels, copies, wipes.
// Two input classes are interleaved at random; Welch's t-test compares their timing distributions:
//   test 1  all-valid batch                 vs  all-tampered batch   (implicit-rejection path vs normal path)
//   test 2  fixed ciphertext x B            vs  random valid ciphertexts
//   test 3  all-valid batch                 vs  half valid / half tampered, interleaved so that every warp
//                                              contains both kinds (would expose warp divergence on the FO compare)
// |t| < 4.5 for every test means no timing difference was detected at this sample size and resolution.
// This is end-to-end wall-clock timing: host/driver jitter dominates, so only gross leaks (a branch that skips
// real work for one class) can be seen. It does NOT prove constant time. See SECURITY.md.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "kyber_cuda.h"

using namespace kyber_cuda;
using clk = std::chrono::steady_clock;

struct Welch {
  double n = 0, mean = 0, m2 = 0;
  void add(double x) { n++; double d = x - mean; mean += d / n; m2 += d * (x - mean); }
  double var() const { return n > 1 ? m2 / (n - 1) : 0; }
};
static double t_stat(std::vector<double> a, std::vector<double> b, double crop) {
  auto prep = [&](std::vector<double>& v) { std::sort(v.begin(), v.end()); v.resize((size_t)(v.size() * (1.0 - crop))); };
  prep(a); prep(b);
  Welch wa, wb;
  for (double x : a) wa.add(x);
  for (double x : b) wb.add(x);
  return (wa.mean - wb.mean) / std::sqrt(wa.var() / wa.n + wb.var() / wb.n);
}

int main(int argc, char** argv) {
  const int N = argc > 1 ? atoi(argv[1]) : 4000;      // measurements per class and test
  const size_t B = argc > 2 ? (size_t)atoi(argv[2]) : 256;
  std::mt19937_64 rng(2026);
  int st = 0;
  const NttMode mode = tensor_cores_available(0) ? NttMode::TensorCores : NttMode::CudaCores;
  Context* ctx = create(B, mode, 0, &st);
  if (!ctx) { fprintf(stderr, "no usable GPU: %s\n", status_string(st)); return 77; }
  printf("GPU timing test, batch %zu, NTT %s, %d measurements per class\n", B,
         mode == NttMode::TensorCores ? "tensor" : "cuda-core", N);

  std::vector<uint8_t> ek(EK_BYTES), dk(DK_BYTES);
  if (keygen(ctx, 1, ek.data(), dk.data())) { fprintf(stderr, "keygen failed\n"); return 1; }

  const int POOL = 8;
  std::vector<std::vector<uint8_t>> valid(POOL, std::vector<uint8_t>(B * CT_BYTES)), bad = valid, mixed = valid;
  std::vector<uint8_t> ss(B * SS_BYTES);
  for (int p = 0; p < POOL; p++) {
    if (encaps(ctx, B, ek.data(), 0, valid[p].data(), ss.data())) { fprintf(stderr, "encaps failed\n"); return 1; }
    bad[p] = valid[p];
    for (size_t i = 0; i < B; i++) bad[p][i * CT_BYTES + rng() % CT_BYTES] ^= (uint8_t)(1u << (rng() % 8));
    mixed[p] = valid[p];
    for (size_t i = 1; i < B; i += 2) mixed[p][i * CT_BYTES + rng() % CT_BYTES] ^= (uint8_t)(1u << (rng() % 8));
  }
  std::vector<uint8_t> fixed(B * CT_BYTES);
  for (size_t i = 0; i < B; i++) memcpy(&fixed[i * CT_BYTES], &valid[0][0], CT_BYTES);   // same ct in every slot

  auto measure = [&](const uint8_t* ct) {
    const auto t0 = clk::now();
    const int rc = decaps(ctx, B, dk.data(), 0, ct, ss.data());
    const auto t1 = clk::now();
    if (rc) { fprintf(stderr, "decaps failed: %s\n", status_string(rc)); exit(1); }
    return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
  };
  for (int i = 0; i < 50; i++) measure(valid[0].data());   // warm-up (clocks, JIT, caches)

  const char* names[] = {"", "all-valid vs all-tampered", "fixed vs random valid ct", "all-valid vs half-tampered (warp-mixed)"};
  bool worst_ok = true;
  for (int test = 1; test <= 3; test++) {
    std::vector<double> A, Bv;
    for (int i = 0; i < 2 * N; i++) {
      const bool cls = rng() & 1;
      const int k = (int)(rng() % POOL);
      const uint8_t* ct;
      if (test == 1) ct = cls ? bad[k].data() : valid[k].data();
      else if (test == 2) ct = cls ? valid[k].data() : fixed.data();
      else ct = cls ? mixed[k].data() : valid[k].data();
      (cls ? Bv : A).push_back(measure(ct));
    }
    std::vector<double> s = A; std::sort(s.begin(), s.end());
    const double t0 = t_stat(A, Bv, 0), t5 = t_stat(A, Bv, 0.05), t20 = t_stat(A, Bv, 0.20);
    const double worst = std::max({std::fabs(t0), std::fabs(t5), std::fabs(t20)});
    if (worst >= 4.5) worst_ok = false;
    printf("test %d (%s): median %.1f us/call (%.2f us/op) | Welch t: raw %+.2f, crop5%% %+.2f, crop20%% %+.2f  %s\n", test,
           names[test], s[s.size() / 2] / 1e3, s[s.size() / 2] / 1e3 / (double)B, t0, t5, t20, worst < 4.5 ? "ok" : "<-- DIFFERENCE");
  }
  destroy(ctx);
  printf("%s\n", worst_ok ? "RESULT: no timing difference detected (|t| < 4.5 in all tests)"
                          : "RESULT: timing difference detected -- investigate (rerun first: GPU clocks/other tenants add noise)");
  return worst_ok ? 0 : 2;
}
