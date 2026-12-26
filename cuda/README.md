# mlkem-cuda (the `cuda/` folder of KYBER-Crystal) — batched ML-KEM (Kyber, FIPS 203) on NVIDIA GPUs, with a Python API

[![cuda-ci](https://github.com/Shyamal-4/KYBER-Crystal/actions/workflows/cuda-ci.yml/badge.svg?branch=cuda)](https://github.com/Shyamal-4/KYBER-Crystal/actions/workflows/cuda-ci.yml)

ML-KEM / FIPS 203 (KeyGen, Encaps, Decaps with the Fujisaki–Okamoto transform and implicit rejection) in CUDA,
built from the report *"ML-KEM in Practice: from Mathematical Foundations to GPU Acceleration, and Cryptanalysis"*.
Three ways to use it: **C++/CUDA API**, **Python package** (`mlkem_cuda`), or a **multi-threaded CPU fallback**
running the very same code. Parameter set is a compile-time switch (`-DKYBER_K=3` = ML-KEM-768 default, `2` = 512, `4` = 1024).

Two interchangeable NTT back-ends:

| back-end | what it is |
|---|---|
| CUDA cores | FIPS 203 Alg. 9/10 radix-2 NTT on the integer ALUs |
| Tensor cores | **report §9.5 "AI optimisation"**: the 256-point NTT as three 16×16 matrix phases (GEMM → Hadamard → GEMM), INT8 WMMA with a 6-bit limb split + Karatsuba |

## Performance: Python vs C++ CPU vs CUDA GPU

ML-KEM-768, operations per second (higher is better).

| Implementation | KeyGen/s | Encaps/s | Decaps/s | Encaps vs Python |
|---|--:|--:|--:|--:|
| Python `reference/kyber_educational.py` (1 core) | ~180 | ~160 | ~100 | 1× |
| C++ on CPU, 1 thread | 9,500 | 13,700 | 10,700 | ~85× |
| C++ on CPU, 2 threads | 9,600–10,200 | 17,000–21,000 | 16,000–18,000 | ~120× |
| **CUDA, Tesla T4, CUDA-core NTT**, batch 16384 | **410,000** | **489,000** | **391,000** | **~3,000×** |
| CUDA, Tesla T4, Tensor-core NTT, batch 16384 | 402,000 | 471,000 | 373,000 | ~2,900× |

How to read this honestly:

- **Mixed hardware.** GPU rows were measured on a Colab T4 (`benchmarks/results/t4_colab_2026-12-25.md`); Python and CPU rows on a
  2-core 2.3 GHz Xeon VM (`benchmarks/results/sandbox_cpu.md`). Run `benchmarks/compare.py` (or the Colab notebook) to get all rows on one machine.
  The Python figure moves by about ±30 % between runs on a shared VM (range over 8 runs: 120–200 / 118–166 / 77–107 ops/s); treat the ratios as orders of magnitude.
- **Throughput, not latency.** The GPU numbers are for thousands of operations submitted together. One operation alone is not faster on a GPU.
  The GPU pays off for servers/batches (many handshakes, key-generation farms), not for a single TLS connection.
- **Not the same scheme.** The Python file is a simplified Kyber (no compression, non-constant-time compare); C++/CUDA are full FIPS 203, which is
  slightly more work per operation.
- **Tensor cores did not win on the T4.** On this Turing card the Tensor-Core NTT is 2–4 % *slower* end-to-end than the CUDA-core NTT.
  The report's §9.5.3 speed-ups are not reproduced: Keccak and sampling dominate the pipeline, the register-permutation trick is not implemented,
  and Turing's INT8 tensor cores are weak. A kernel-only NTT benchmark on Ampere/Ada hardware would be the next experiment.
- A tuned multi-core CPU library (e.g. liboqs with AVX2) is much faster than the single-core C++ row and was **not** measured.

## What has been verified

| check | status |
|---|---|
| Output equals **NIST ACVP** vectors and the independent `kyber-py` for ML-KEM-512/768/1024 with both NTT back-ends | ✅ 174 checks × 3 sets (`make test-cpu-all`) |
| **Real GPU**: Tesla T4 (sm_75, CUDA 13.0), including the INT8 WMMA instructions, KATs + GPU-vs-CPU + tamper + invalid keys + chunking, both NTT modes | ✅ 120/120 (`make test-cuda`, run by the repository owner on Colab) |
| Python binding vs the same NIST vectors: CPU library and the CUDA kernels on a CPU emulator | ✅ 19 tests (`make test-python`) |
| Python binding on a real GPU | ⚠️ not yet run — use `notebooks/colab_quickstart.ipynb` |
| Both NTTs equal the educational Python `ntt()` on 64 vectors | ✅ |
| AddressSanitizer + UBSan | ✅ clean (`make test-asan`) |
| Mutation checks (broken implicit rejection, corrupted twiddle, missing `__syncwarp`, wrong launch geometry) are detected | ✅ |
| `ptxas`: no register spills (sm_80) | ✅ (`make check-cuda`) |
| Timing smoke test (CPU build, dudect-style) | ✅ \|t\| < 1, coarse sensitivity (see `SECURITY.md`) |
| Compiled GPU code has no branch on loaded data inside secret-handling functions (static SASS taint check, mutation-validated) | ✅ sm_75/80/86 (`make check-sass`); also in CI |
| GPU timing test (valid vs tampered, fixed vs random, warp-mixed) | ⚠️ program written and run only on the CPU emulator — run `make timing-gpu` on Colab |
| Constant-time on GPU hardware | ❌ not proven (the two rows above are evidence, not proof) |
| Independent security audit / FIPS validation | ❌ none; cannot be obtained by code alone, see `SECURITY.md` |

## Install & quick start

```bash
git clone -b cuda https://github.com/Shyamal-4/KYBER-Crystal.git && cd KYBER-Crystal/cuda

# CPU only (g++ and make) -- also the way to try the Python API without a GPU
make lib-cpu && make test-python && python3 examples/python_demo.py
make test-cpu-all                       # NIST KATs, 512/768/1024

# NVIDIA GPU (CUDA toolkit; Turing/sm_75 or newer for Tensor Cores)
make lib CUDA_ARCHS="75"                # your card's compute capability: T4=75, A100=80, RTX30=86, L4/RTX40=89, H100=90
make test-cuda                          # run this first on new hardware
python3 benchmarks/compare.py           # Python vs C++ vs CUDA on this machine
```

No local GPU? Open `notebooks/colab_quickstart.ipynb` in Google Colab (free T4).

### Python

```python
from mlkem_cuda import MLKEM

with MLKEM(backend="auto") as kem:          # "gpu", "cpu" or "auto"; ntt="tensor"|"cuda"|"auto"
    eks, dks = kem.keygen(1000)             # 1000 independent key pairs
    cts, ss_sender = kem.encaps(eks)        # ciphertext + shared secret for each key
    ss_receiver = kem.decaps(dks, cts)
    assert ss_sender == ss_receiver
```

Invalid public keys raise `InvalidKeyError`; tampered ciphertexts do **not** raise (FIPS 203 implicit rejection returns a pseudo-random key).
Python `bytes` cannot be wiped from memory, so secret keys you hold in Python live until garbage-collected; see `SECURITY.md`.
The shared libraries are found in `./build`, next to the package, or via `MLKEM_LIB_DIR`.

### C++

```cpp
#include "kyber_cuda.h"
using namespace kyber_cuda;

Context* ctx = create(/*max_batch=*/4096, NttMode::TensorCores);   // wipes+frees on destroy()
std::vector<uint8_t> ek(n*EK_BYTES), dk(n*DK_BYTES), ct(n*CT_BYTES), ss(n*SS_BYTES), ss2(n*SS_BYTES);
keygen(ctx, n, ek.data(), dk.data());                                 // randomness: OS CSPRNG
encaps(ctx, n, ek.data(), EK_BYTES, ct.data(), ss.data());            // stride 0 = one key for all
decaps(ctx, n, dk.data(), DK_BYTES, ct.data(), ss2.data());           // ss2 == ss
destroy(ctx);
```

A flat C interface for other languages is in `include/mlkem_capi.h`.

## Run it in VS Code

Open the **`cuda/`** folder (File → Open Folder) so that `Makefile` is at the top. VS Code will offer the recommended extensions
(Python, C/C++, Makefile Tools). Run any task with **Terminal → Run Task…**; the commands behind them are listed below if you prefer the terminal
(**Terminal → New Terminal**). The project is developed on Linux; on Windows use **WSL 2** (below), which VS Code supports directly.

### A. No NVIDIA GPU (laptop with Intel/AMD/"built-in" graphics, Apple silicon, or a PC without a graphics card)

CUDA only runs on **NVIDIA** GPUs; an integrated Intel/AMD GPU cannot run it. You can still run everything that matters, on the CPU:

1. Install the tools. **Linux/WSL:** `sudo apt install build-essential python3`. **macOS:** `xcode-select --install` (CPU path only; not tested on macOS).
2. In the VS Code terminal:
   ```bash
   make lib-cpu                    # builds build/libmlkem_cpu.so
   make test-cpu-all               # NIST test vectors, ML-KEM-512/768/1024
   make test-python                # Python binding tests
   python3 examples/python_demo.py # key exchange with the CPU backend
   make test-cuda-emu              # runs the real CUDA kernel code on CPU threads (slow but needs no GPU)
   python3 benchmarks/compare.py   # Python vs C++ (the GPU rows are skipped automatically)
   ```
   Or use the task **"CPU: build + test (no GPU needed)"**.
3. In your own Python code `MLKEM(backend="auto")` falls back to the CPU by itself when no GPU is found.

For GPU numbers without owning a GPU, use the free Google Colab notebook `notebooks/colab_quickstart.ipynb`.

### B. With an NVIDIA GPU

1. **Linux:** install the NVIDIA driver and the CUDA toolkit (`nvcc --version` and `nvidia-smi` must both work).
   **Windows:** install the current NVIDIA Windows driver, then use **WSL 2**: in PowerShell run `wsl --install -d Ubuntu`, install the VS Code
   **WSL** extension, click the green corner button → *Connect to WSL*, open this folder there, and install the **CUDA toolkit for WSL-Ubuntu**
   inside Ubuntu (do not install a Linux driver inside WSL). Native Windows builds (Visual Studio Build Tools + `nvcc`) are not set up or tested.
2. Find your card's compute capability: `nvidia-smi --query-gpu=name,compute_cap --format=csv` (8.6 means `86`).
3. Build and test:
   ```bash
   make lib cuda CUDA_ARCHS="86"   # use your number
   make test-cuda CUDA_ARCHS="86"  # GPU vs NIST vectors; run this first
   make test-python
   ./build/demo
   python3 benchmarks/compare.py   # Python vs C++ vs CUDA on your machine
   ```
   Or use the task **"GPU: build + test"**, which asks for the number.
4. In Python, `MLKEM(backend="gpu")` (or `"auto"`) now uses the GPU; `kem.ntt_mode` tells you whether the Tensor-Core or CUDA-core NTT was chosen.

Typical problems: `nvcc: command not found` (toolkit not installed or not on `PATH`); `CUDA runtime error` (no usable NVIDIA GPU or driver in this
environment, so `backend="auto"` quietly uses the CPU); `libmlkem_gpu.so not found` (run `make lib-gpu`).

## Layout

```
include/kyber_common.h   params, constant-time primitives (ct_verify, ct_cmov, secure_zero), Barrett, div-free Compress
include/keccak.h         Keccak-f[1600], SHA3-256/512, SHAKE128/256
include/kyber_poly.h     CBD, SampleNTT, (de)compression, ByteEncode/Decode, basemul
include/kyber_ntt.h      CUDA-core NTT + Tensor-Core GEMM NTT (report §9.5)
include/kyber_tables.h   generated twiddles (tools/gen_tables.py): zetas and INT8-limb GEMM tiles
include/kyber_kem.h      FIPS 203 KeyGen/Encaps/Decaps as single-thread stage functions
include/kyber_cpu.h      sequential driver of the same stages (reference + tests)
include/kyber_cuda.h     public C++ host API      src/kyber_kernels.cu   kernels + orchestration
include/mlkem_capi.h     flat C interface         src/capi_gpu.cpp, src/capi_cpu.cpp   (libmlkem_gpu / libmlkem_cpu)
python/mlkem_cuda/       Python package (ctypes)  python/tests/   binding tests
benchmarks/compare.py    Python vs C++ vs CUDA    benchmarks/results/   recorded runs
notebooks/               Colab quick start
tests/                   test_cpu.cpp, test_cuda.cu, timing_ct.cpp, kat/ (NIST ACVP + kyber-py), emu/ (CUDA-on-CPU)
reference/               the original educational kyber.py (unchanged) + script that exports its NTT as test vectors
examples/                demo.cu, bench.cu, python_demo.py
```

All of `include/` is host+device code compiled by both `nvcc` and `g++`; that is
why the CPU tests exercise exactly the arithmetic the GPU runs.

## Report §9.5 → code

| report | code |
|---|---|
| eq. 19–22 index split `i = 8i₀+i₁`, `j = 8j₀+j₁` | `gemm_poly_index()`; even/odd halves side by side in one 16×16 tile |
| eq. 23–25 twiddles ζ₀ (16×16), ζ₁ (16×8), ζ₂ (8×8) | `tools/gen_tables.py` → `GemmTables::Z0, Z1, Z2` |
| eq. 27 phase 1 `G = Z₀ × F` | `gemm3_s8(tw->Z0, sc->L, …)` (INT8 WMMA 16×16×16) |
| eq. 28 phase 2 `H = G ⊙ Z₁` | elementwise `fq_mul` in `ntt_gemm_fwd` |
| eq. 29 phase 3 `F̂ = H × Z₂`, `Z₂ = diag(ζ₂, ζ₂)` | `gemm3_s8(sc->L, tw->Z2, …)` |
| §9.5.2 INT8 decomposition + Karatsuba | 6-bit limbs, 3 MMAs instead of 4 (`gemm_combine`) |
| inverse NTT (not spelled out in the report) | same factorisation with negated exponents and 128⁻¹ folded into `Z0i` |
| §9.5.2 register permutation **P** and pre-compensated Z₂ | **not implemented**: it needs raw PTX `mma.sync` and exact fragment layouts. Accumulators round-trip through shared memory instead (likely one reason the Tensor-Core mode is not faster on the T4) |

## Differences from the educational Python `kyber.py` (why this is not a line-by-line port)

The educational code is a simplified Kyber; this one is the standard. If you compare outputs they will not match byte-for-byte.

- Ciphertexts are **compressed** (`d_u=10`, `d_v=4` → 1088 B); the Python code encodes 12-bit coefficients.
- `m` is a uniformly random 32-byte value (FIPS 203). The Python demo feeds the user's text in as `m`, which is outside what the FO proof assumes.
- Keygen uses `G(d ‖ k)` (final FIPS 203), not `G(d)`.
- Decapsulation compares in constant time and selects the key with a mask. The Python version branches on `c == c_prime`, logs a warning and returns `None`, which is an observable decryption-failure oracle.
- Public/secret keys are validated (FIPS 203 §7.2/7.3).

## Limitations

- Not audited, not FIPS-validated. See `SECURITY.md` before using it for real secrets.
- One KEM operation per GPU thread (stage kernels) and one polynomial per warp (NTT): it is built for throughput over many operations, not latency of a single one.
- Keys in a batch must be packed (`stride ∈ {0, EK_BYTES}` / `{0, DK_BYTES}`).
- Test vectors in `tests/kat/` are public NIST ACVP data plus kyber-py output; regenerate with `tools/gen_kats.py`.

## License

MIT (see `LICENSE`). Test vectors in `tests/kat/` come from NIST's public ACVP server and from `kyber-py` (MIT) output.
