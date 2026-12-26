/*
 * timing_ct.cpp -- dudect-style statistical timing check (CPU build of the same
 * source the GPU runs). Compares decapsulation time between two input classes
 * with Welch's t-test; |t| > ~4.5 after many samples is a red flag.
 *
 *   class test 1 : valid ciphertext      vs  tampered ciphertext   (implicit rejection)
 *   class test 2 : one fixed ciphertext  vs  fresh random valid ciphertexts
 *
 * This is a smoke test, not a proof: it runs on the host CPU (not the GPU), on
 * whatever noisy machine you have, and cannot see leaks smaller than its noise.
 * A "pass" means no gross secret-dependent timing (e.g. a branch on the FO
 * comparison); a "fail" on a busy shared VM can be noise -- re-run on an idle box.
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "kyber_cpu.h"

using namespace kyber;
using clk = std::chrono::steady_clock;

struct Welch {
  double n = 0, mean = 0, m2 = 0;
  void add(double x) { n++; double d = x - mean; mean += d / n; m2 += d * (x - mean); }
  double var() const { return n > 1 ? m2 / (n - 1) : 0; }
};
static double t_stat(const std::vector<double>& a, const std::vector<double>& b, double crop_pct) {
  auto crop = [&](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    if (crop_pct > 0) v.resize((size_t)(v.size() * (1.0 - crop_pct)));  /* drop slow outliers (preemption etc.) */
    return v;
  };
  Welch wa, wb;
  for (double x : crop(a)) wa.add(x);
  for (double x : crop(b)) wb.add(x);
  return (wa.mean - wb.mean) / std::sqrt(wa.var() / wa.n + wb.var() / wb.n);
}

int main(int argc, char** argv) {
  const int N = argc > 1 ? atoi(argv[1]) : 6000;  /* measurements per class */
  std::mt19937_64 rng(2026);
  cpu::Ctx ctx;
  uint8_t d[32], z[32], ek[EK_BYTES], dk[DK_BYTES];
  for (auto* p : {d, z}) for (int i = 0; i < 32; i++) p[i] = (uint8_t)rng();
  cpu::keygen_internal(ctx, ek, dk, d, z);

  auto make_ct = [&](uint8_t* ct) { uint8_t m[32], k[32]; for (auto& b : m) b = (uint8_t)rng(); cpu::encaps_internal(ctx, ek, m, ct, k); };
  uint8_t fixed[CT_BYTES]; make_ct(fixed);

  /* pre-generate pools so ciphertext construction is outside the timed region */
  const int POOL = 256;
  std::vector<std::vector<uint8_t>> valid(POOL, std::vector<uint8_t>(CT_BYTES)), bad = valid;
  for (int i = 0; i < POOL; i++) {
    make_ct(valid[i].data());
    bad[i] = valid[i];
    bad[i][rng() % CT_BYTES] ^= (uint8_t)(1u << (rng() % 8));
  }

  auto measure = [&](const uint8_t* ct) {
    uint8_t ss[32];
    const auto t0 = clk::now();
    cpu::decaps(ctx, dk, ct, ss);
    const auto t1 = clk::now();
    asm volatile("" : : "r"(ss[0]) : "memory");
    return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
  };

  for (int test = 1; test <= 2; test++) {
    std::vector<double> A, B;
    A.reserve(N); B.reserve(N);
    for (int i = 0; i < 2 * N; i++) {                 /* interleave classes at random */
      const bool cls = rng() & 1;
      const int k = (int)(rng() % POOL);
      const uint8_t* ct = test == 1 ? (cls ? bad[k].data() : valid[k].data())
                                    : (cls ? valid[k].data() : fixed);
      (cls ? B : A).push_back(measure(ct));
    }
    const char* names[] = {"", "valid vs tampered ct", "fixed vs random valid ct"};
    double med = A[A.size() / 2];
    std::vector<double> sa = A; std::sort(sa.begin(), sa.end()); med = sa[sa.size() / 2];
    printf("test %d (%s): %zu/%zu samples, median %.1f us | Welch t: raw %+.2f, crop5%% %+.2f, crop20%% %+.2f\n",
           test, names[test], A.size(), B.size(), med / 1000.0, t_stat(A, B, 0), t_stat(A, B, 0.05), t_stat(A, B, 0.20));
  }
  printf("(|t| well below 4.5 => no gross timing difference between the classes)\n");
  return 0;
}
