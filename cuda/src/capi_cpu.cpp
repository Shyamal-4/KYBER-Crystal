/*
 * capi_cpu.cpp -- multi-threaded CPU implementation behind the same C interface.
 * It runs exactly the stage functions the GPU kernels run (include/kyber_kem.h),
 * one operation per thread-loop iteration, so it doubles as a fair CPU baseline
 * and as the reference the GPU output is compared with.
 */
#include <algorithm>
#include <atomic>
#include <cstring>
#include <thread>
#include <vector>

#include "mlkem_capi.h"
#include "kyber_cpu.h"

#if defined(_WIN32)
#include <windows.h>
#include <bcrypt.h>
#else
#include <fcntl.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/random.h>
#endif
#endif

using namespace kyber;

namespace {
bool os_random(uint8_t* buf, size_t len) {
#if defined(_WIN32)
  return BCryptGenRandom(NULL, buf, (ULONG)len, BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0;
#else
  size_t off = 0;
#if defined(__linux__)
  while (off < len) {
    ssize_t r = getrandom(buf + off, len - off, 0);
    if (r < 0) break;
    off += (size_t)r;
  }
  if (off == len) return true;
#endif
  int fd = open("/dev/urandom", O_RDONLY);
  if (fd < 0) return false;
  while (off < len) {
    ssize_t r = read(fd, buf + off, len - off);
    if (r <= 0) { close(fd); return false; }
    off += (size_t)r;
  }
  close(fd);
  return true;
#endif
}

struct Handle {
  int threads;
  cpu::NttBackend backend;
};

template <class F>
void parallel_for(const Handle* h, size_t n, F fn) {
  const size_t t = std::min<size_t>((size_t)h->threads, n ? n : 1);
  if (t <= 1) {
    cpu::Ctx c;
    c.ntt = h->backend;
    for (size_t i = 0; i < n; i++) fn(c, i);
    return;
  }
  std::atomic<size_t> next(0);
  std::vector<std::thread> pool;
  for (size_t k = 0; k < t; k++)
    pool.emplace_back([&] {
      cpu::Ctx c;
      c.ntt = h->backend;
      for (;;) {
        const size_t i = next.fetch_add(16);
        if (i >= n) break;
        for (size_t j = i; j < std::min(n, i + 16); j++) fn(c, j);
      }
    });
  for (auto& th : pool) th.join();
}

int worst(const int* st, size_t n, int base) {
  for (size_t i = 0; i < n; i++)
    if (st[i]) return st[i];
  return base;
}
}  // namespace

extern "C" {
MLKEM_API int mlkem_api_version(void) { return 1; }
MLKEM_API void mlkem_cpu_sizes(int* ek, int* dk, int* ct, int* ss) {
  if (ek) *ek = EK_BYTES;
  if (dk) *dk = DK_BYTES;
  if (ct) *ct = CT_BYTES;
  if (ss) *ss = SS_BYTES;
}
MLKEM_API void* mlkem_cpu_create(size_t, int flags, int threads, int* status) {
  Handle* h = new Handle;
  unsigned hw = std::thread::hardware_concurrency();
  h->threads = threads > 0 ? threads : (hw ? (int)hw : 1);
  h->backend = (flags & 2) ? cpu::NttBackend::GEMM_TENSOR_ALGORITHM : cpu::NttBackend::ALU;
  if (status) *status = OK;
  return h;
}
MLKEM_API void mlkem_cpu_destroy(void* h) { delete (Handle*)h; }

MLKEM_API int mlkem_cpu_keygen_derand(void* hp, size_t n, const uint8_t* dz, uint8_t* ek, uint8_t* dk) {
  if (!hp || (n && (!dz || !ek || !dk))) return ERR_ARG;
  parallel_for((Handle*)hp, n, [&](cpu::Ctx& c, size_t i) {
    cpu::keygen_internal(c, ek + i * EK_BYTES, dk + i * DK_BYTES, dz + i * 64, dz + i * 64 + 32);
  });
  return OK;
}
MLKEM_API int mlkem_cpu_keygen(void* hp, size_t n, uint8_t* ek, uint8_t* dk) {
  if (!hp || (n && (!ek || !dk))) return ERR_ARG;
  std::vector<uint8_t> dz(n * 64);
  if (n && !os_random(dz.data(), dz.size())) return ERR_RNG;
  const int r = mlkem_cpu_keygen_derand(hp, n, dz.data(), ek, dk);
  volatile uint8_t* p = dz.data();
  for (size_t i = 0; i < dz.size(); i++) p[i] = 0;
  return r;
}
MLKEM_API int mlkem_cpu_encaps_derand(void* hp, size_t n, const uint8_t* ek, size_t es, const uint8_t* m, uint8_t* ct,
                                      uint8_t* ss, int* per_op) {
  if (!hp || (n && (!ek || !m || !ct || !ss)) || (es != 0 && es != (size_t)EK_BYTES)) return ERR_ARG;
  std::vector<int> st(n, 0);
  parallel_for((Handle*)hp, n, [&](cpu::Ctx& c, size_t i) {
    st[i] = cpu::encaps_internal(c, ek + (es ? i * es : 0), m + i * 32, ct + i * CT_BYTES, ss + i * SS_BYTES);
  });
  if (per_op) std::memcpy(per_op, st.data(), n * sizeof(int));
  return worst(st.data(), n, OK);
}
MLKEM_API int mlkem_cpu_encaps(void* hp, size_t n, const uint8_t* ek, size_t es, uint8_t* ct, uint8_t* ss, int* per_op) {
  if (!hp) return ERR_ARG;
  std::vector<uint8_t> m(n * 32);
  if (n && !os_random(m.data(), m.size())) return ERR_RNG;
  const int r = mlkem_cpu_encaps_derand(hp, n, ek, es, m.data(), ct, ss, per_op);
  volatile uint8_t* p = m.data();
  for (size_t i = 0; i < m.size(); i++) p[i] = 0;
  return r;
}
MLKEM_API int mlkem_cpu_decaps(void* hp, size_t n, const uint8_t* dk, size_t ds, const uint8_t* ct, uint8_t* ss, int* per_op) {
  if (!hp || (n && (!dk || !ct || !ss)) || (ds != 0 && ds != (size_t)DK_BYTES)) return ERR_ARG;
  std::vector<int> st(n, 0);
  parallel_for((Handle*)hp, n, [&](cpu::Ctx& c, size_t i) {
    st[i] = cpu::decaps(c, dk + (ds ? i * ds : 0), ct + i * CT_BYTES, ss + i * SS_BYTES);
  });
  if (per_op) std::memcpy(per_op, st.data(), n * sizeof(int));
  return worst(st.data(), n, OK);
}
MLKEM_API const char* mlkem_cpu_status_string(int s) {
  switch (s) {
    case OK: return "ok";
    case ERR_EK_CHECK: return "invalid encapsulation key (FIPS 203 sec. 7.2 check failed)";
    case ERR_DK_CHECK: return "invalid decapsulation key (FIPS 203 sec. 7.3 check failed)";
    case ERR_RNG: return "operating-system random number generator failed";
    case ERR_ARG: return "invalid argument";
    default: return "unknown error";
  }
}
}
