#!/usr/bin/env python3
"""
Writes tests/kat/ntt_vectors.txt: random polynomials f and NTT(f) as computed by
YOUR educational implementation (reference/kyber_educational.py, ntt()).
tests/test_cpu.cpp then checks that both CUDA-side NTTs (CUDA-core and the
tensor-core GEMM formulation) reproduce them exactly.
"""
import os, random, sys
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("KYBER_LOG_LEVEL", "ERROR")
import kyber_educational as ky

rng = random.Random(1234)
out = os.path.join(os.path.dirname(__file__), "..", "tests", "kat", "ntt_vectors.txt")
with open(out, "w") as fh:
    fh.write("# f[256] then NTT(f)[256], from reference/kyber_educational.py\n")
    cases = [[0] * 256, [3328] * 256, [1] + [0] * 255, [0, 1] + [0] * 254]
    cases += [[rng.randrange(ky.KYBER_Q) for _ in range(256)] for _ in range(60)]
    for f in cases:
        fh.write(" ".join(map(str, f + ky.ntt(f))) + "\n")
print("wrote", out, len(cases), "vectors")
