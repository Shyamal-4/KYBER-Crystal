// demo.cu -- minimal use of the batched ML-KEM GPU library.
//   make build/demo && ./build/demo
#include <cstdio>
#include <cstring>
#include <vector>

#include "kyber_cuda.h"

using namespace kyber_cuda;

static void show(const char* label, const uint8_t* p, size_t n) {
  printf("%-22s", label);
  for (size_t i = 0; i < n; i++) printf("%02x", p[i]);
  printf("...\n");
}

int main() {
  const NttMode mode = tensor_cores_available(0) ? NttMode::TensorCores : NttMode::CudaCores;
  printf("NTT back-end: %s\n", mode == NttMode::TensorCores ? "Tensor Cores (INT8 WMMA)" : "CUDA cores");
  int st = 0;
  Context* ctx = create(/*max_batch=*/256, mode, 0, &st);
  if (!ctx) { fprintf(stderr, "create: %s\n", status_string(st)); return 1; }

  const size_t n = 4;  // four independent key exchanges in one launch
  std::vector<uint8_t> ek(n * EK_BYTES), dk(n * DK_BYTES), ct(n * CT_BYTES), ss_a(n * SS_BYTES), ss_b(n * SS_BYTES);

  // Alice side: keygen (randomness comes from the OS CSPRNG, not the GPU)
  if (keygen(ctx, n, ek.data(), dk.data())) { fprintf(stderr, "keygen failed\n"); return 1; }
  // Bob side: encapsulate against each public key -> ciphertext + shared secret
  if (encaps(ctx, n, ek.data(), EK_BYTES, ct.data(), ss_b.data())) { fprintf(stderr, "encaps failed\n"); return 1; }
  // Alice side: decapsulate
  if (decaps(ctx, n, dk.data(), DK_BYTES, ct.data(), ss_a.data())) { fprintf(stderr, "decaps failed\n"); return 1; }

  for (size_t i = 0; i < n; i++) {
    printf("-- exchange %zu --\n", i);
    show("  Bob   shared secret", &ss_b[i * SS_BYTES], 16);
    show("  Alice shared secret", &ss_a[i * SS_BYTES], 16);
    printf("  match: %s\n", memcmp(&ss_a[i * SS_BYTES], &ss_b[i * SS_BYTES], SS_BYTES) == 0 ? "yes" : "NO");
  }

  // Tamper with a ciphertext: decapsulation does NOT fail, it returns an
  // unrelated pseudorandom key (implicit rejection), so an attacker learns nothing.
  ct[5] ^= 0x01;
  decaps(ctx, 1, dk.data(), DK_BYTES, ct.data(), ss_a.data());
  printf("tampered ciphertext -> key %s the honest one (expected: differs)\n",
         memcmp(ss_a.data(), ss_b.data(), SS_BYTES) == 0 ? "EQUALS" : "differs from");

  destroy(ctx);  // wipes all device buffers first
  return 0;
}
