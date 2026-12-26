# KYBER-Crystal

[![CI](https://github.com/Shyamal-4/KYBER-Crystal/actions/workflows/ci.yml/badge.svg)](https://github.com/Shyamal-4/KYBER-Crystal/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An educational, zero-dependency pure-Python implementation of **CRYSTALS-Kyber-512** (round 3, v3.02), the lattice-based Key Encapsulation Mechanism (KEM) that NIST developed into **ML-KEM** (**FIPS 203**).

> **Not FIPS 203 compatible:** this is not an ML-KEM implementation and does not interoperate with one.

> **Educational Use Only:** Do **not** use this code to protect production or sensitive data. Pure-Python implementations are not hardened against timing or side-channel attacks. For production use, rely on a vetted cryptographic library.

## Overview

Kyber is a post-quantum Key Encapsulation Mechanism based on the **Module Learning With Errors (Module-LWE)** problem, designed to resist both classical and quantum attacks. It applies the **Fujisaki-Okamoto (FO) transform** to turn an IND-CPA-secure Public Key Encryption scheme (`CPAPKE`) into an IND-CCA2-secure KEM (`CCAKEM`) with implicit rejection on tampered ciphertexts.

### Parameters (Kyber-512)

| Parameter | Value | Description |
|---|---|---|
| `n` | `256` | Polynomial ring degree ($X^{256} + 1$) |
| `k` | `2` | Module rank |
| `q` | `3329` | Prime modulus |
| `eta1`, `eta2` | `3`, `2` | Centered Binomial Distribution (CBD) noise widths |
| `du`, `dv` | `10`, `4` | Ciphertext compression bit widths |
| Public key | `800` bytes | Encoded `t_hat` + seed `rho` |
| CPA secret key | `768` bytes | Encoded `s_hat` |
| KEM secret key | `1632` bytes | `sk_cpa \|\| pk \|\| H(pk) \|\| z` |
| Ciphertext | `768` bytes | Compressed `u` and `v` |
| Shared key | `32` bytes | Derived symmetric key |

> **Spec note:** This code follows the round-3 **CRYSTALS-Kyber v3.02** spec (matching its original `Algorithm 1`–`9` structure). Compared to finalized **FIPS 203 (ML-KEM-512)**, v3.02 pre-hashes `m` in encapsulation and derives the shared key via `KDF(K_bar || H(c))` (or `KDF(z || H(c))` on implicit rejection) rather than FIPS 203's direct `K` / `J(z || c)`. FIPS 203 also adds `k` to the key-generation hash and requires input checks on keys, which this code does not perform.

## What's Included

- **Full NTT arithmetic:** Forward Cooley-Tukey `NTT`, inverse Gentleman-Sande `NTT_inv`, and degree-1 pairwise `poly_mul_ntt` modulo $X^2 - \gamma$ in $\mathbb{Z}_{3329}$.
- **Core algorithms:** Rejection sampling (`Parse` over `SHAKE-128`), `CBD`, bit-packed `Encode`/`Decode`, exact integer `Compress`/`Decompress`, `CPAPKE_KeyGen`/`Enc`/`Dec`, and `CCAKEM_KeyGen`/`Encaps`/`Decaps`.
- **Noise terms:** Samples real Module-LWE secret and error polynomials (`s`, `e`, `r`, `e1`, `e2`).
- **Automated tests:** `unittest` suite checking NTT round-trips and schoolbook equivalence, compression rounding, encoding, deterministic seeding, exact byte sizes, KEM implicit rejection, and invalid-length errors.

## Usage

Requires only Python 3.10+ (standard library only — no external packages).

### Interactive demo

```bash
python kyber.py
```

Or pass the message directly as an argument (up to 32 UTF-8 bytes):

```bash
python kyber.py "Keep exploring and stay curious!"
```

### Example output

```text
--- Results (Kyber-512 / v3.02 educational demo) ---
Original: Keep exploring and stay curious!
PKE Ciphertext (768 bytes, hex prefix): 9f0907352aa39218ff2d315fc1a19118708f7d8e8f96204e89d56dc9f1c308b0...
Decrypted: Keep exploring and stay curious!
KEM Ciphertext (768 bytes, hex prefix): 97538e3987f4b32811c3a8d9e7b739c4332e1c39900d1aff965c9e22be763604...
Sender Shared Key:   d713939930d688e9db3655a0d09d1b626a28108a07b0f597153175e08fb263aa
Receiver Shared Key: d713939930d688e9db3655a0d09d1b626a28108a07b0f597153175e08fb263aa
KEM Success: shared keys match
PKE Success: decrypted matches original
```

### Run tests

```bash
python -m unittest discover -s tests -v
```


## GPU / CUDA version (branch `cuda`)

The [`cuda/`](cuda/) folder holds `mlkem-cuda`: a batched **FIPS 203 ML-KEM** implementation in CUDA (with the report's INT8 Tensor-Core NTT),
a multi-threaded C++ CPU backend and a Python package. It is a separate, standards-compliant code base, not a port of `kyber.py`.
Verified on a Tesla T4 (NIST ACVP vectors); about 400k KeyGen/Encaps/Decaps per second there versus a few hundred for pure Python.
See [`cuda/README.md`](cuda/README.md) for results, the honest caveats and a Colab notebook.

## License

This project is licensed under the [MIT License](LICENSE).
