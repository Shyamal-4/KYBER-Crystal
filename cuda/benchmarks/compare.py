#!/usr/bin/env python3
"""Three-way throughput comparison: original Python  vs  C++ on CPU  vs  CUDA on GPU.

    python3 benchmarks/compare.py                 # everything that is available
    python3 benchmarks/compare.py --quick         # fewer repetitions
    python3 benchmarks/compare.py --json out.json --markdown out.md

All three run ML-KEM-768 style KeyGen / Encaps / Decaps. NOTE: reference/kyber_educational.py is the
simplified educational scheme (no compression, non-constant-time compare); the C++/CUDA code is full
FIPS 203. Python is measured one operation at a time (that is all it can do); C++ and CUDA are measured
on batches. Throughput = operations per second, wall clock including host<->device copies and the OS RNG.
"""
import argparse
import json
import logging
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "reference"))
from mlkem_cuda import MLKEM, MLKEMError  # noqa: E402


def timed(fn, reps, warm=1):
    for _ in range(warm):
        fn()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t) / reps


def bench_python(reps):
    import kyber_educational as k
    logging.disable(logging.CRITICAL)
    pk, sk = k.ccakem_key_gen()
    c, _ = k.ccakem_encaps(pk)
    return {
        "keygen": 1 / timed(k.ccakem_key_gen, reps),
        "encaps": 1 / timed(lambda: k.ccakem_encaps(pk), reps),
        "decaps": 1 / timed(lambda: k.ccakem_decaps(c, sk), reps),
    }


def bench_engine(kem, batch, reps):
    eks, dks = kem.keygen_packed(batch)
    ek_list = [eks[i * kem.ek_size:(i + 1) * kem.ek_size] for i in range(batch)]
    dk_list = [dks[i * kem.dk_size:(i + 1) * kem.dk_size] for i in range(batch)]
    cts, _ = kem.encaps(ek_list)
    return {
        "keygen": batch / timed(lambda: kem.keygen_packed(batch), reps),
        "encaps": batch / timed(lambda: kem.encaps(ek_list), reps),
        "decaps": batch / timed(lambda: kem.decaps(dk_list, cts), reps),
    }


def cpu_name():
    try:
        for l in open("/proc/cpuinfo"):
            if l.startswith("model name"):
                return l.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def gpu_name():
    try:
        import subprocess
        return subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                       text=True, timeout=10).strip().splitlines()[0]
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--batch", type=int, default=0, help="batch size for C++/CUDA (default 4096 CPU, 16384 GPU)")
    ap.add_argument("--json")
    ap.add_argument("--markdown")
    ap.add_argument("--no-python", action="store_true")
    a = ap.parse_args()
    reps_py = 10 if a.quick else 40
    reps = 2 if a.quick else 5
    ncpu = os.cpu_count() or 1

    rows = []  # (label, dict)
    if not a.no_python:
        print("Python (original kyber.py), 1 op at a time ...", flush=True)
        rows.append(("Python (kyber.py, 1 core)", bench_python(reps_py)))

    for threads, label in ((1, "C++ CPU, 1 thread"), (0, f"C++ CPU, {ncpu} threads")):
        if threads == 0 and ncpu == 1:
            continue
        try:
            with MLKEM(backend="cpu", threads=threads) as kem:
                print(f"{label} ...", flush=True)
                rows.append((label, bench_engine(kem, a.batch or 2048, reps)))
                pset = kem.parameter_set
        except MLKEMError as e:
            print(f"skip {label}: {e}")
            pset = "?"

    gpu = gpu_name()
    for ntt, label in (("cuda", "CUDA GPU, CUDA-core NTT"), ("tensor", "CUDA GPU, Tensor-core NTT")):
        try:
            with MLKEM(backend="gpu", ntt=ntt, max_batch=16384) as kem:
                for b in ([a.batch] if a.batch else [1024, 16384]):
                    print(f"{label} batch={b} ...", flush=True)
                    rows.append((f"{label} (batch {b})", bench_engine(kem, b, reps)))
        except MLKEMError as e:
            print(f"skip {label}: {str(e)[:160]!r}")
            break

    base = rows[0][1] if rows and rows[0][0].startswith("Python") else None
    hdr = f"{'implementation':<44}{'KeyGen/s':>12}{'Encaps/s':>12}{'Decaps/s':>12}" + (f"{'vs Python (enc)':>18}" if base else "")
    lines = [hdr, "-" * len(hdr)]
    for lab, r in rows:
        s = f"{lab:<44}{r['keygen']:>12,.0f}{r['encaps']:>12,.0f}{r['decaps']:>12,.0f}"
        if base:
            s += f"{r['encaps'] / base['encaps']:>17,.0f}x"
        lines.append(s)
    env = f"CPU: {cpu_name()} ({ncpu} cores) | GPU: {gpu or 'none detected'} | {pset if rows else ''} | Python {platform.python_version()}"
    print("\n" + env + "\n" + "\n".join(lines))

    if a.json:
        Path(a.json).write_text(json.dumps({"env": env, "rows": [{"impl": l, **r} for l, r in rows]}, indent=2))
    if a.markdown:
        md = [f"_{env}_", "", "| Implementation | KeyGen/s | Encaps/s | Decaps/s |" + (" Encaps vs Python |" if base else ""),
              "|---|--:|--:|--:|" + ("--:|" if base else "")]
        for lab, r in rows:
            md.append(f"| {lab} | {r['keygen']:,.0f} | {r['encaps']:,.0f} | {r['decaps']:,.0f} |" +
                      (f" {r['encaps'] / base['encaps']:,.0f}x |" if base else ""))
        Path(a.markdown).write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
