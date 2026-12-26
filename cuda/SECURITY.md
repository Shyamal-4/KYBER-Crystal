# Security notes

**Not audited and not FIPS-validated (see "Audit and FIPS status" below). Treat it as a carefully written research
implementation, not as a drop-in replacement for a vetted library.** The code was
checked for functional correctness against NIST ACVP vectors; its side-channel
properties are by construction and by a coarse CPU timing test, not by
measurement on GPU hardware.

## What is defended, and how

| threat | measure in this code | residual risk / caveat |
|---|---|---|
| Chosen-ciphertext attacks, decryption-failure oracles | FIPS 203 FO transform: re-encrypt and compare, **implicit rejection** returns `J(z‖c)` for any malformed ciphertext (`dec_stage5`). Comparison is `ct_verify` (no early exit), selection is `ct_cmov` (mask, no branch). No logging, no error codes on this path | The only branch near it is on `OpState::status`, which depends on the *decapsulation key's* integrity (public/local), not on the ciphertext |
| Timing side channels | No branch or memory index depends on a secret: CBD, compress, message encode/decode, add/sub/basemul, NTT (fixed butterfly schedule), Keccak (fixed rounds). Division by q replaced by multiply-shift (exhaustively tested); Barrett reduction; masks wrapped in an empty-asm barrier. All table lookups (zetas, twiddle tiles, Keccak constants) use public indices | **Not verified on a GPU**. `ptxas`/driver JIT may in principle turn masks into branches; inspect SASS (`cuobjdump -sass`) and run a GPU timing test (dudect, ctgrind-style) before relying on it |
| Tensor-Core path | INT8 MMA has data-independent latency; limb split and Karatsuba recombination are straight arithmetic | No claim for power/EM |
| Rejection sampling | Only the public matrix **A** (from public ρ) is rejection-sampled, so its data-dependent length leaks nothing. Secrets use CBD, which has no rejection | — |
| Malformed keys | `ek` modulus check (§7.2) and `dk` embedded-hash check (§7.3) on every Encaps/Decaps; failing ops return a status and **zeroed** outputs | A `dk` check failure reveals only that the local key file is corrupt |
| Weak / predictable randomness | `d`, `z`, `m` come only from the OS CSPRNG on the host (`getrandom`, `/dev/urandom`, `BCryptGenRandom`); the GPU never produces randomness. `*_derand` APIs exist for known-answer tests only | Do not call `*_derand` with anything but test data |
| Secrets left in memory | `secure_zero` (volatile + compiler barrier) of seeds, σ, r, noise polynomials, ŝ, K̄, intermediate keys in every stage; after every chunk the library `cudaMemset`s the workspace, state, seed/message buffers, uploaded `dk` and shared-key buffers; `destroy()` wipes everything before `cudaFree`; host staging buffers holding randomness are wiped on every exit path (RAII) | The caller owns the `dk`/`ss` buffers it receives and must wipe them. GPU registers, local and shared memory and driver-level copies are outside our control; `cudaFree` does not scrub by itself |
| Multi-tenant GPUs | — | GPUs offer weaker isolation than CPUs. On shared/time-sliced GPUs another process may observe timing or residual memory. Prefer a dedicated GPU/MIG slice, or keep `dk` off the GPU and use the GPU for Encaps (public key only) |
| Python binding | Randomness is still drawn by the C library from the OS CSPRNG, never by Python; inputs are length-checked before the call; the engine is a context manager that zeroises the library's buffers on close | Python `bytes` are immutable and may be copied by the interpreter, so secret keys and shared secrets held in Python cannot be wiped and may linger in memory. Python itself is not constant-time: do not compare secrets with `==`, use `hmac.compare_digest` |
| Power, EM, fault injection | None implemented (no masking, no redundancy). The FO re-encryption check detects some faults after the fact | Out of scope; see report §11.4–11.6 |
| Memory safety | ASan/UBSan clean on the CPU test-suite; all sizes are compile-time constants; batch strides validated | GPU kernels have no bounds checking beyond the `i >= n` guard |

## How strong is the timing test?

`make timing` runs a dudect-style Welch t-test on the **CPU build** of the same
sources (valid vs tampered ciphertext; fixed vs random ciphertext). Result on the
development machine: |t| < 1 in both tests. To measure its resolution I inserted
deliberate leaks into a scratch copy: one extra SHA3-512 on the rejection path
(~1.8 µs, <1 % of the ~200 µs operation) was **not** flagged; ten extra
(~8 %) were flagged with |t| > 100. So it excludes gross leaks such as a branch
that skips real work on rejection, and nothing finer. It says nothing about the GPU.

## Checks available for the GPU code

| check | command | what it shows | what it cannot show |
|---|---|---|---|
| Static SASS check | `make check-sass SASS_ARCH=80` | Disassembles the compiled kernels, builds the control-flow graph and runs a taint analysis (sources: every memory load). Reports any conditional branch whose condition depends on loaded data inside a secret-handling function (compare/select, CBD, compression, message encode, modular arithmetic, NTT, bit-packing). Passes for sm_75/80/86 with ~99.7 % of instructions reached by the control-flow graph (the remainder is analysed pessimistically). Validated by mutation (`make test-sass-checker`): a planted early exit in `ct_verify` and a planted data-dependent loop in `poly_cbd` are both reported. | Data-dependent memory addresses, instruction-level latency differences, what the scheduler/driver does, ptxas versions other than the one used (re-run after upgrading the toolkit). The analysis over-approximates: remaining flagged lines in public code (matrix sampling from public rho, ek/status handling, one staging loop) were read by hand as public or loop control, not proven. |
| GPU timing test | `make timing-gpu` | End-to-end Welch t-test on `decaps` wall time: valid vs tampered batch, fixed vs random ciphertext, and a batch where every warp mixes valid and tampered ciphertexts (would expose divergence on the FO compare). | Anything below host/driver jitter (microseconds); power/EM; multi-tenant effects. A pass is the absence of a detected difference, not proof. |

## Audit and FIPS status

- **Independent security audit: none.** Nobody outside this project has reviewed the code. An audit is done by people, not by a tool or by the
  author, and the checks above do not replace one. Treat the code as research/educational.
- **FIPS validation: none, and not something code alone can earn.** Passing NIST's published ACVP test vectors (this code does, for
  ML-KEM-512/768/1024) is a necessary step, not a validation. Formal status comes from NIST's programs: algorithm validation (CAVP, via the ACVP
  protocol run through an accredited lab/ACVTS) and, for a deployable module, a CMVP certificate for a defined cryptographic boundary. Both involve
  accredited labs, fees and months; a GPU library running on shared drivers/hardware is not a typical validated boundary. If you need compliance,
  use a module that already holds a certificate instead of this one.

## Things worth doing before production use

1. Run `make test-cuda` on your target GPU. It has passed on a Tesla T4 (sm_75, CUDA 13.0); other architectures (Ampere, Ada, Hopper) have only been compile-checked.
2. Run `make check-sass` and `make timing-gpu` on your target GPU and toolkit, and keep the output (see above for their limits).
3. Pin the toolkit/driver version you validated; re-run the KATs after every upgrade.
4. Decide where `dk` should live (see multi-tenant row) and wipe the host copies you receive.
5. Get an independent review; consider FIPS-validated modules if compliance matters.
