#!/usr/bin/env python3
"""Proves that tools/check_sass.py can fail: plants two deliberate timing leaks in a scratch copy of the
sources, compiles them with nvcc and requires the checker to flag each one (and to pass the unmodified copy).

    python3 tools/test_check_sass.py [sm_arch_number, default 80]       (needs nvcc + nvdisasm, no GPU)
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCH = sys.argv[1] if len(sys.argv) > 1 else "80"


def build_and_check(work: Path):
    subprocess.run(["nvcc", "-std=c++17", "-O3", "-lineinfo", "-Iinclude", f"-arch=sm_{ARCH}", "-cubin",
                    "src/kyber_kernels.cu", "-o", "k.cubin"], cwd=work, check=True)
    dis = subprocess.run(["nvdisasm", "-g", "-c", "k.cubin"], cwd=work, check=True, capture_output=True, text=True).stdout
    (work / "k.dis").write_text(dis)
    r = subprocess.run([sys.executable, "tools/check_sass.py", "k.dis"], cwd=work, capture_output=True, text=True)
    return r.returncode, r.stdout


def mutate_ct_verify(w):
    p = w / "include/kyber_common.h"
    s = p.read_text()
    old = "for (size_t i = 0; i < len; i++) acc |= (uint32_t)(a[i] ^ b[i]);"
    assert old in s
    p.write_text(s.replace(old, "for (size_t i = 0; i < len; i++) { acc |= (uint32_t)(a[i] ^ b[i]); if (acc) return 1u; }"))


def mutate_cbd(w):
    p = w / "include/kyber_poly.h"
    s = p.read_text()
    i = s.index("KY_HD static void poly_cbd(")
    j = s.index("{", i) + 1
    p.write_text(s[:j] + "\n  { volatile uint32_t sink = 0; for (int k = 0; k < (int)(buf[0] & 7); k++) sink += (uint32_t)buf[k + 1]; (void)sink; }\n" + s[j:])


ok = True
for name, mut, expect_fail in (("unmodified sources", None, False), ("early exit in ct_verify", mutate_ct_verify, True),
                               ("data-dependent loop in poly_cbd", mutate_cbd, True)):
    with tempfile.TemporaryDirectory() as t:
        w = Path(t)
        for d in ("include", "src", "tools"):
            shutil.copytree(ROOT / d, w / d)
        # the checker locates the sources relative to its own folder, so it analyses the scratch copy
        if mut:
            mut(w)
        rc, out = build_and_check(w)
        good = (rc != 0) == expect_fail
        ok &= good
        print(f"[{'ok' if good else 'WRONG'}] {name}: checker {'FAILED' if rc else 'passed'} (expected {'fail' if expect_fail else 'pass'})")
sys.exit(0 if ok else 1)
