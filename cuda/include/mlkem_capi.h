/*
 * mlkem_capi.h -- flat C interface of the two shared libraries
 *
 *   libmlkem_gpu.so   batched CUDA implementation   (symbols mlkem_gpu_*)
 *   libmlkem_cpu.so   multi-threaded C++ reference  (symbols mlkem_cpu_*)
 *
 * Both expose the same functions, so a language binding (see python/) can
 * load either one. Arrays are packed back to back: operation i lives at
 * offset i*SIZE. Every function returns 0 on success, otherwise a status code
 * (mlkem_*_status_string() turns it into text). Per-operation failures
 * (invalid key) additionally appear in per_op_status[i] when it is non-NULL.
 *
 * Replace `PFX` by mlkem_gpu or mlkem_cpu.
 *
 *   PFX_sizes(&ek,&dk,&ct,&ss)              parameter-set sizes in bytes
 *   PFX_create(max_batch, flags, device)    -> handle (NULL on failure)
 *   PFX_destroy(handle)                     wipes and frees everything
 *   PFX_keygen(h, n, ek, dk)
 *   PFX_encaps(h, n, ek, ek_stride, ct, ss, per_op_status)
 *   PFX_decaps(h, n, dk, dk_stride, ct, ss, per_op_status)
 *   PFX_keygen_derand / PFX_encaps_derand   known-answer tests ONLY
 *   PFX_status_string(code)
 *
 * flags: bit 0 (GPU only) = use Tensor-Core NTT. CPU: bit 1 = GEMM NTT
 * (algorithm check only, slower). device: GPU index; CPU: thread count (0=all).
 * ek_stride/dk_stride: 0 = one key reused for all n ops, else EK/DK bytes.
 */
#ifndef MLKEM_CAPI_H
#define MLKEM_CAPI_H
#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#define MLKEM_API __declspec(dllexport)
#else
#define MLKEM_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define MLKEM_DECLARE(PFX)                                                                           \
  MLKEM_API void PFX##_sizes(int* ek, int* dk, int* ct, int* ss);                                    \
  MLKEM_API void* PFX##_create(size_t max_batch, int flags, int device, int* status);                \
  MLKEM_API void PFX##_destroy(void* h);                                                             \
  MLKEM_API int PFX##_keygen(void* h, size_t n, uint8_t* ek, uint8_t* dk);                           \
  MLKEM_API int PFX##_encaps(void* h, size_t n, const uint8_t* ek, size_t ek_stride, uint8_t* ct,    \
                             uint8_t* ss, int* per_op_status);                                       \
  MLKEM_API int PFX##_decaps(void* h, size_t n, const uint8_t* dk, size_t dk_stride,                 \
                             const uint8_t* ct, uint8_t* ss, int* per_op_status);                    \
  MLKEM_API int PFX##_keygen_derand(void* h, size_t n, const uint8_t* dz, uint8_t* ek, uint8_t* dk); \
  MLKEM_API int PFX##_encaps_derand(void* h, size_t n, const uint8_t* ek, size_t ek_stride,          \
                                    const uint8_t* m, uint8_t* ct, uint8_t* ss, int* per_op_status); \
  MLKEM_API const char* PFX##_status_string(int status);

MLKEM_DECLARE(mlkem_gpu)
MLKEM_DECLARE(mlkem_cpu)
MLKEM_API int mlkem_gpu_tensor_cores_available(int device);
MLKEM_API int mlkem_api_version(void);

#ifdef __cplusplus
}
#endif
#endif
