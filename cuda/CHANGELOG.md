# Changelog

## 1.0.0
- Batched ML-KEM-512/768/1024 (FIPS 203) in CUDA with CUDA-core and INT8 Tensor-Core (report sec. 9.5) NTT back-ends.
- Multi-threaded C++ CPU backend running the same stage functions (reference + baseline).
- Flat C interface (`include/mlkem_capi.h`) and Python package `mlkem_cuda` (ctypes).
- Verified on NVIDIA Tesla T4 (sm_75, CUDA 13.0): 120/120 GPU tests, both NTT modes.
- Three-way benchmark `benchmarks/compare.py` (original Python vs C++ CPU vs CUDA GPU).
- CI: CPU KATs, sanitizers, CUDA-emulation, Python binding tests, nvcc compile check.
