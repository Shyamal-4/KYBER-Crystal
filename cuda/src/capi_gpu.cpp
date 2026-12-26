/* C interface of the GPU library (see include/mlkem_capi.h). Plain C++, no CUDA types. */
#include "mlkem_capi.h"
#include "kyber_cuda.h"

using namespace kyber_cuda;

extern "C" {
MLKEM_API int mlkem_api_version(void) { return 1; }
MLKEM_API void mlkem_gpu_sizes(int* ek, int* dk, int* ct, int* ss) {
  if (ek) *ek = EK_BYTES;
  if (dk) *dk = DK_BYTES;
  if (ct) *ct = CT_BYTES;
  if (ss) *ss = SS_BYTES;
}
MLKEM_API void* mlkem_gpu_create(size_t max_batch, int flags, int device, int* status) {
  return create(max_batch, (flags & 1) ? NttMode::TensorCores : NttMode::CudaCores, device, status);
}
MLKEM_API void mlkem_gpu_destroy(void* h) { destroy((Context*)h); }
MLKEM_API int mlkem_gpu_keygen(void* h, size_t n, uint8_t* ek, uint8_t* dk) { return keygen((Context*)h, n, ek, dk); }
MLKEM_API int mlkem_gpu_encaps(void* h, size_t n, const uint8_t* ek, size_t s, uint8_t* ct, uint8_t* ss, int* st) {
  return encaps((Context*)h, n, ek, s, ct, ss, st);
}
MLKEM_API int mlkem_gpu_decaps(void* h, size_t n, const uint8_t* dk, size_t s, const uint8_t* ct, uint8_t* ss, int* st) {
  return decaps((Context*)h, n, dk, s, ct, ss, st);
}
MLKEM_API int mlkem_gpu_keygen_derand(void* h, size_t n, const uint8_t* dz, uint8_t* ek, uint8_t* dk) {
  return keygen_derand((Context*)h, n, dz, ek, dk);
}
MLKEM_API int mlkem_gpu_encaps_derand(void* h, size_t n, const uint8_t* ek, size_t s, const uint8_t* m, uint8_t* ct,
                                      uint8_t* ss, int* st) {
  return encaps_derand((Context*)h, n, ek, s, m, ct, ss, st);
}
MLKEM_API const char* mlkem_gpu_status_string(int s) { return status_string(s); }
MLKEM_API int mlkem_gpu_tensor_cores_available(int device) { return tensor_cores_available(device) ? 1 : 0; }
}
