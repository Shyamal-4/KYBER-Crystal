#!/usr/bin/env python3
"""
Builds tests/kat/*.txt, the known-answer files used by tests/test_cpu.cpp.

Sources
  1. NIST ACVP-Server ML-KEM (FIPS 203) vectors  (keyGen, encapsulation,
     decapsulation incl. implicit-rejection cases, encaps/decaps key checks)
       https://github.com/usnistgov/ACVP-Server/tree/master/gen-val/json-files
     Pass the downloaded *-prompt.json / *-expectedResults.json via --acvp DIR.
  2. kyber-py (independent pure-Python FIPS 203 implementation): extra random
     keygen/encaps cases plus tampered ciphertexts, which exercise implicit
     rejection:   pip install kyber-py

Line format (one record per line, space separated key=hex):
  KEYGEN d= z= ek= dk=
  ENCAPS ek= m= c= k=
  DECAPS dk= c= k=
  EKCHECK ek= ok=0|1
  DKCHECK dk= ok=0|1
"""
import argparse, json, os, random

ap = argparse.ArgumentParser()
ap.add_argument("--acvp", default=None, help="dir with ACVP json files")
ap.add_argument("--out", default="tests/kat")
ap.add_argument("--n", type=int, default=8, help="max ACVP cases per kind")
args = ap.parse_args()

from kyber_py.ml_kem import ML_KEM_512, ML_KEM_768, ML_KEM_1024
SETS = {"ML-KEM-512": ML_KEM_512, "ML-KEM-768": ML_KEM_768, "ML-KEM-1024": ML_KEM_1024}
os.makedirs(args.out, exist_ok=True)
rng = random.Random(20261226)
H = lambda b: b.hex()
rb = lambda n: bytes(rng.getrandbits(8) for _ in range(n))

lines = {name: [] for name in SETS}

# ---------------------------------------------------------------- ACVP ------
if args.acvp:
    def load(n):
        return json.load(open(os.path.join(args.acvp, n)))
    kgp, kge = load("ML-KEM-keyGen-FIPS203-prompt.json"), load("ML-KEM-keyGen-FIPS203-expectedResults.json")
    edp, ede = load("ML-KEM-encapDecap-FIPS203-prompt.json"), load("ML-KEM-encapDecap-FIPS203-expectedResults.json")
    for tg, te in zip(kgp["testGroups"], kge["testGroups"]):
        for t, e in list(zip(tg["tests"], te["tests"]))[: args.n]:
            lines[tg["parameterSet"]].append(f"KEYGEN d={t['d'].lower()} z={t['z'].lower()} ek={e['ek'].lower()} dk={e['dk'].lower()}")
    for tg, te in zip(edp["testGroups"], ede["testGroups"]):
        ps, fn = tg["parameterSet"], tg["function"]
        for t, e in list(zip(tg["tests"], te["tests"]))[: args.n]:
            if fn == "encapsulation":
                lines[ps].append(f"ENCAPS ek={t['ek'].lower()} m={t['m'].lower()} c={e['c'].lower()} k={e['k'].lower()}")
            elif fn == "decapsulation":
                lines[ps].append(f"DECAPS dk={t['dk'].lower()} c={t['c'].lower()} k={e['k'].lower()}")
            elif fn == "encapsulationKeyCheck":
                lines[ps].append(f"EKCHECK ek={t['ek'].lower()} ok={int(e['testPassed'])}")
            elif fn == "decapsulationKeyCheck":
                lines[ps].append(f"DKCHECK dk={t['dk'].lower()} ok={int(e['testPassed'])}")

# ------------------------------------------------------------ kyber-py ------
for name, kem in SETS.items():
    for _ in range(4):
        d, z, m = rb(32), rb(32), rb(32)
        ek, dk = kem._keygen_internal(d, z)
        k, c = kem._encaps_internal(ek, m)
        lines[name].append(f"KEYGEN d={H(d)} z={H(z)} ek={H(ek)} dk={H(dk)}")
        lines[name].append(f"ENCAPS ek={H(ek)} m={H(m)} c={H(c)} k={H(k)}")
        lines[name].append(f"DECAPS dk={H(dk)} c={H(c)} k={H(kem._decaps_internal(dk, c))}")
        # tampered ciphertexts -> implicit rejection key must match the reference
        for pos in (0, len(c) // 2, len(c) - 1):
            bad = bytearray(c); bad[pos] ^= 1 << (pos % 8)
            lines[name].append(f"DECAPS dk={H(dk)} c={H(bytes(bad))} k={H(kem._decaps_internal(dk, bytes(bad)))}")

for name in SETS:
    fn = os.path.join(args.out, name.lower().replace("-", "") + ".txt")
    with open(fn, "w") as f:
        f.write("# " + name + " known-answer tests (see tools/gen_kats.py)\n")
        f.write("\n".join(lines[name]) + "\n")
    print(fn, len(lines[name]), "records")
