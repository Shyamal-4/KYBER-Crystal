"""Binding tests: NIST ACVP / kyber-py known answers + behaviour, on whichever backends are available.

  make test-python                       CPU library only
  MLKEM_TEST_GPU_EMU=1 make lib-gpu-emu && ...   also runs the CUDA kernels on the CPU emulator
  (on a machine with a GPU: make lib && make test-python  -> also tests the real GPU library)
"""
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from mlkem_cuda import MLKEM, InvalidKeyError, LibraryNotFound, MLKEMError  # noqa: E402

KAT = {800: "mlkem512.txt", 1184: "mlkem768.txt", 1568: "mlkem1024.txt"}


def load_kat(ek_size):
    rows = {}
    for line in (ROOT / "tests" / "kat" / KAT[ek_size]).read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        t, *kv = line.split()
        rec = {k: v for k, v in (x.split("=") for x in kv)}
        rows.setdefault(t, []).append(rec)
    return rows


def backends():
    out = [("cpu", dict(backend="cpu", threads=2))]
    lib = ROOT / "build"
    if (lib / "libmlkem_gpu.so").exists() or (lib / "libmlkem_gpu.dylib").exists():
        out.append(("gpu-tensor", dict(backend="gpu", ntt="tensor", max_batch=64)))
        out.append(("gpu-cuda", dict(backend="gpu", ntt="cuda", max_batch=64)))
    if os.environ.get("MLKEM_TEST_GPU_EMU"):
        out.append(("gpu-emu", dict(backend="gpu", ntt="cuda", max_batch=8, _lib_name="libmlkem_gpu_emu.so")))
    return out


class Base:
    kw = {}

    @classmethod
    def setUpClass(cls):
        try:
            cls.kem = MLKEM(**cls.kw)
        except MLKEMError as e:
            raise unittest.SkipTest(str(e))
        cls.kat = load_kat(cls.kem.ek_size)

    @classmethod
    def tearDownClass(cls):
        cls.kem.close()

    def test_keygen_kat(self):
        rows = self.kat["KEYGEN"]
        ek, dk = self.kem.keygen_derand([bytes.fromhex(r["d"] + r["z"]) for r in rows])
        for i, r in enumerate(rows):
            self.assertEqual(ek[i].hex(), r["ek"])
            self.assertEqual(dk[i].hex(), r["dk"])

    def test_encaps_kat(self):
        rows = self.kat["ENCAPS"]
        ct, ss = self.kem.encaps_derand([bytes.fromhex(r["ek"]) for r in rows], [bytes.fromhex(r["m"]) for r in rows])
        for i, r in enumerate(rows):
            self.assertEqual(ct[i].hex(), r["c"])
            self.assertEqual(ss[i].hex(), r["k"])

    def test_decaps_kat_including_implicit_rejection(self):
        rows = self.kat["DECAPS"]
        ss = self.kem.decaps([bytes.fromhex(r["dk"]) for r in rows], [bytes.fromhex(r["c"]) for r in rows])
        for i, r in enumerate(rows):
            self.assertEqual(ss[i].hex(), r["k"])

    def test_roundtrip_batch_larger_than_chunk(self):
        n = 21
        eks, dks = self.kem.keygen(n)
        self.assertEqual(len(set(eks)), n)  # fresh randomness per key
        cts, a = self.kem.encaps(eks)
        b = self.kem.decaps(dks, cts)
        self.assertEqual(a, b)
        self.assertEqual(len(set(a)), n)

    def test_one_key_many_ops(self):
        eks, dks = self.kem.keygen(1)
        cts, a = self.kem.encaps(eks[0], n=5)
        self.assertEqual(len(set(cts)), 5)
        self.assertEqual(self.kem.decaps(dks[0], cts), a)

    def test_tampered_ciphertext_rejected_implicitly(self):
        eks, dks = self.kem.keygen(1)
        cts, a = self.kem.encaps(eks)
        bad = bytearray(cts[0]); bad[3] ^= 1
        r = self.kem.decaps(dks, [bytes(bad)])[0]
        self.assertNotEqual(r, a[0])
        self.assertEqual(len(r), 32)
        self.assertEqual(r, self.kem.decaps(dks, [bytes(bad)])[0])  # deterministic

    def test_invalid_encapsulation_key(self):
        bad = bytes.fromhex(self.kat["EKCHECK"][0]["ek"])
        self.assertEqual(self.kat["EKCHECK"][0]["ok"], "0")
        with self.assertRaises(InvalidKeyError) as cm:
            self.kem.encaps([bad])
        self.assertTrue(any(cm.exception.statuses))

    def test_bad_argument_sizes(self):
        with self.assertRaises(ValueError):
            self.kem.encaps([b"short"])
        with self.assertRaises(ValueError):
            self.kem.decaps(b"x" * 10, [b"y"])

    def test_closed_engine(self):
        k = MLKEM(**self.kw); k.close()
        with self.assertRaises(MLKEMError):
            k.keygen(1)


for name, kw in backends():
    globals()["Test_" + name.replace("-", "_")] = type("Test_" + name.replace("-", "_"), (Base, unittest.TestCase), {"kw": kw})


class TestLoader(unittest.TestCase):
    def test_missing_library_message(self):
        with self.assertRaises(MLKEMError) as cm:
            MLKEM(backend="gpu", lib_dir="/nonexistent", _lib_name="nope.so")
        self.assertIn("make lib-gpu", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
