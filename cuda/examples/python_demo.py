#!/usr/bin/env python3
"""Minimal use of the Python binding.   make lib-cpu   (or `make lib` with CUDA)   then run this file."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from mlkem_cuda import MLKEM

with MLKEM(backend="auto") as kem:               # GPU if the CUDA library loads, else CPU threads
    print(kem)
    eks, dks = kem.keygen(4)                     # 4 independent key pairs (Alice side)
    cts, ss_bob = kem.encaps(eks)                # Bob: ciphertext + shared secret per key
    ss_alice = kem.decaps(dks, cts)              # Alice recovers the same secrets
    for i, (a, b) in enumerate(zip(ss_alice, ss_bob)):
        print(f"exchange {i}: {a.hex()[:32]}...  match={a == b}")

    bad = bytearray(cts[0]); bad[0] ^= 1          # tamper -> implicit rejection, no exception, different key
    print("tampered ciphertext gives a different key:", kem.decaps(dks[0], [bytes(bad)])[0] != ss_bob[0])
