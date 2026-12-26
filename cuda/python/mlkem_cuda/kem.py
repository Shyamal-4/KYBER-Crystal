"""ctypes binding of libmlkem_gpu / libmlkem_cpu (see include/mlkem_capi.h)."""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

__version__ = "1.0.0"

_PARAM_SETS = {800: "ML-KEM-512", 1184: "ML-KEM-768", 1568: "ML-KEM-1024"}  # keyed by ek size


class MLKEMError(RuntimeError):
    """Raised when a library call fails (RNG failure, CUDA error, bad argument)."""


class InvalidKeyError(MLKEMError):
    """A key in the batch failed the FIPS 203 input check. `statuses[i]` != 0 marks the bad entries."""

    def __init__(self, message: str, statuses: List[int]):
        super().__init__(message)
        self.statuses = statuses


class LibraryNotFound(MLKEMError):
    pass


def _ext() -> str:
    return {"win32": "dll", "darwin": "dylib"}.get(sys.platform, "so")


def _search_dirs(extra: Optional[str]) -> List[Path]:
    here = Path(__file__).resolve().parent
    dirs: List[Path] = []
    if extra:
        dirs.append(Path(extra))
    if os.environ.get("MLKEM_LIB_DIR"):
        dirs.append(Path(os.environ["MLKEM_LIB_DIR"]))
    dirs += [here, here / "lib", here.parent.parent / "build", Path.cwd() / "build", Path.cwd()]
    return dirs


def _load(prefix: str, lib_dir: Optional[str], name: Optional[str] = None) -> ctypes.CDLL:
    fname = name or f"libmlkem_{prefix}.{_ext()}"
    tried = []
    for d in _search_dirs(lib_dir):
        p = d / fname
        tried.append(str(p))
        if p.exists():
            lib = ctypes.CDLL(str(p))
            _declare(lib, f"mlkem_{prefix}")
            return lib
    raise LibraryNotFound(
        f"{fname} not found. Build it with `make lib-{prefix}` (needs {'nvcc' if prefix == 'gpu' else 'g++'}) "
        f"or set MLKEM_LIB_DIR. Looked in:\n  " + "\n  ".join(tried)
    )


def _declare(lib: ctypes.CDLL, p: str) -> None:
    u8p, sz = ctypes.c_char_p, ctypes.c_size_t
    ip = ctypes.POINTER(ctypes.c_int)
    getattr(lib, p + "_sizes").argtypes = [ip, ip, ip, ip]
    getattr(lib, p + "_sizes").restype = None
    getattr(lib, p + "_create").argtypes = [sz, ctypes.c_int, ctypes.c_int, ip]
    getattr(lib, p + "_create").restype = ctypes.c_void_p
    getattr(lib, p + "_destroy").argtypes = [ctypes.c_void_p]
    getattr(lib, p + "_destroy").restype = None
    vp = ctypes.c_void_p
    getattr(lib, p + "_keygen").argtypes = [vp, sz, vp, vp]
    getattr(lib, p + "_encaps").argtypes = [vp, sz, u8p, sz, vp, vp, ip]
    getattr(lib, p + "_decaps").argtypes = [vp, sz, u8p, sz, u8p, vp, ip]
    getattr(lib, p + "_keygen_derand").argtypes = [vp, sz, u8p, vp, vp]
    getattr(lib, p + "_encaps_derand").argtypes = [vp, sz, u8p, sz, u8p, vp, vp, ip]
    for f in ("keygen", "encaps", "decaps", "keygen_derand", "encaps_derand"):
        getattr(lib, f"{p}_{f}").restype = ctypes.c_int
    getattr(lib, p + "_status_string").argtypes = [ctypes.c_int]
    getattr(lib, p + "_status_string").restype = ctypes.c_char_p


BytesOrList = Union[bytes, Sequence[bytes]]


class MLKEM:
    """Batched ML-KEM engine.

    backend    "gpu" | "cpu" | "auto" (GPU when the CUDA library loads and a device is present).
    ntt        GPU only: "tensor" (INT8 Tensor-Core NTT, report sec. 9.5), "cuda" (integer ALU NTT) or
               "auto" (tensor when the card supports it).
    max_batch  GPU: operations per kernel launch (device memory ~10.5 KB each); larger calls are chunked.
    threads    CPU backend: worker threads (0 = all cores).

    The parameter set (512/768/1024) is fixed when the shared library is compiled
    (make lib-cpu K=2|3|4); `parameter_set` reports which one was loaded.
    """

    def __init__(self, backend: str = "auto", ntt: str = "auto", max_batch: int = 16384,
                 threads: int = 0, device: int = 0, lib_dir: Optional[str] = None,
                 _lib_name: Optional[str] = None):
        if backend not in ("auto", "gpu", "cpu"):
            raise ValueError("backend must be 'auto', 'gpu' or 'cpu'")
        if ntt not in ("auto", "tensor", "cuda"):
            raise ValueError("ntt must be 'auto', 'tensor' or 'cuda'")
        self._h = None
        self._lib = None
        errors: List[str] = []
        order = ["gpu", "cpu"] if backend == "auto" else [backend]
        for b in order:
            try:
                self._open(b, ntt, max_batch, threads, device, lib_dir, _lib_name if b == "gpu" else None)
                break
            except MLKEMError as e:
                errors.append(f"{b}: {e}")
        else:
            raise MLKEMError("no usable backend:\n" + "\n".join(errors))

    # ------------------------------------------------------------------ setup
    def _open(self, b, ntt, max_batch, threads, device, lib_dir, lib_name):
        lib = _load(b, lib_dir, lib_name)
        p = f"mlkem_{b}"
        if b == "gpu":
            tc = bool(lib.mlkem_gpu_tensor_cores_available(device)) if hasattr(lib, "mlkem_gpu_tensor_cores_available") else False
            if ntt == "tensor" and not tc:
                raise MLKEMError("Tensor-Core NTT requested but this GPU has no INT8 WMMA support (needs sm_72+)")
            use_tc = tc if ntt == "auto" else (ntt == "tensor")
            flags, dev = int(use_tc), device
            self.ntt_mode = "tensor" if use_tc else "cuda"
        else:
            flags, dev = 0, threads
            self.ntt_mode = "alu"
        st = ctypes.c_int(0)
        h = getattr(lib, p + "_create")(max_batch, flags, dev, ctypes.byref(st))
        if not h:
            lib.__dict__  # keep lib alive until here
            raise MLKEMError(getattr(lib, p + "_status_string")(st.value).decode())
        self._lib, self._p, self._h, self.backend = lib, p, h, b
        a = [ctypes.c_int() for _ in range(4)]
        getattr(lib, p + "_sizes")(*[ctypes.byref(x) for x in a])
        self.ek_size, self.dk_size, self.ct_size, self.ss_size = (x.value for x in a)
        self.parameter_set = _PARAM_SETS.get(self.ek_size, f"unknown({self.ek_size})")

    def close(self) -> None:
        if self._h:
            getattr(self._lib, self._p + "_destroy")(self._h)  # library zeroises its buffers
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __repr__(self):
        return f"<MLKEM {self.parameter_set} backend={self.backend} ntt={self.ntt_mode}>"

    # ---------------------------------------------------------------- helpers
    def _fn(self, name):
        if not self._h:
            raise MLKEMError("engine is closed")
        return getattr(self._lib, f"{self._p}_{name}")

    def _check(self, rc: int) -> None:
        if rc:
            raise MLKEMError(f"{self._fn('status_string')(rc).decode()} (code {rc})")

    @staticmethod
    def _pack(items: BytesOrList, size: int, what: str) -> Tuple[bytes, int, int]:
        """-> (blob, stride, count). A single bytes object means 'one key reused' (stride 0)."""
        if isinstance(items, (bytes, bytearray, memoryview)):
            b = bytes(items)
            if len(b) != size:
                raise ValueError(f"{what} must be {size} bytes, got {len(b)}")
            return b, 0, 1
        for x in items:
            if len(x) != size:
                raise ValueError(f"every {what} must be {size} bytes, got {len(x)}")
        return b"".join(items), size, len(items)

    def _split(self, buf: bytearray, size: int, n: int) -> List[bytes]:
        mv = bytes(buf)
        return [mv[i * size:(i + 1) * size] for i in range(n)]

    def _outbuf(self, nbytes: int):
        b = bytearray(nbytes)
        return b, (ctypes.c_char * max(nbytes, 1)).from_buffer(b)

    def _statuses(self, n: int):
        arr = (ctypes.c_int * max(n, 1))()
        return arr

    # ------------------------------------------------------------- operations
    def keygen_packed(self, n: int) -> Tuple[bytes, bytes]:
        """n key pairs as two contiguous blobs (ek[i] at i*ek_size, dk[i] at i*dk_size). Fastest path."""
        if n < 0:
            raise ValueError("n must be >= 0")
        eb, ep = self._outbuf(n * self.ek_size)
        db, dp = self._outbuf(n * self.dk_size)
        try:
            self._check(self._fn("keygen")(self._h, n, ep, dp))
            return bytes(eb), bytes(db)
        finally:
            for i in range(len(db)):  # best-effort wipe of the bytearray copy
                db[i] = 0

    def keygen(self, n: int = 1) -> Tuple[List[bytes], List[bytes]]:
        """-> (encapsulation_keys, decapsulation_keys), each a list of n byte strings."""
        e, d = self.keygen_packed(n)
        return ([e[i * self.ek_size:(i + 1) * self.ek_size] for i in range(n)],
                [d[i * self.dk_size:(i + 1) * self.dk_size] for i in range(n)])

    def encaps(self, ek: BytesOrList, n: Optional[int] = None) -> Tuple[List[bytes], List[bytes]]:
        """Encapsulate to a list of keys, or to one key `n` times.

        Returns (ciphertexts, shared_secrets). Raises InvalidKeyError if any key fails the FIPS 203
        modulus check (outputs for those entries are zero and are not returned).
        """
        blob, stride, cnt = self._pack(ek, self.ek_size, "encapsulation key")
        if stride == 0:
            cnt = 1 if n is None else n
        elif n is not None and n != cnt:
            raise ValueError("n does not match the number of keys")
        cb, cp = self._outbuf(cnt * self.ct_size)
        sb, sp = self._outbuf(cnt * self.ss_size)
        st = self._statuses(cnt)
        rc = self._fn("encaps")(self._h, cnt, blob, stride, cp, sp, st)
        bad = [st[i] for i in range(cnt)]
        if any(bad):
            raise InvalidKeyError(f"{sum(1 for x in bad if x)} of {cnt} encapsulation keys are invalid", bad)
        self._check(rc)
        return self._split(cb, self.ct_size, cnt), self._split(sb, self.ss_size, cnt)

    def decaps(self, dk: BytesOrList, ct: Sequence[bytes]) -> List[bytes]:
        """Decapsulate each ciphertext with its key (or with one key if `dk` is a single bytes object).

        Implicit rejection: a tampered ciphertext does NOT raise -- it yields a pseudo-random secret
        that differs from the sender's, exactly as FIPS 203 requires.
        """
        cnt = len(ct)
        cblob, _, _ = self._pack(list(ct), self.ct_size, "ciphertext")
        blob, stride, kc = self._pack(dk, self.dk_size, "decapsulation key")
        if stride and kc != cnt:
            raise ValueError("number of keys and ciphertexts differ")
        sb, sp = self._outbuf(cnt * self.ss_size)
        st = self._statuses(cnt)
        rc = self._fn("decaps")(self._h, cnt, blob, stride, cblob, sp, st)
        bad = [st[i] for i in range(cnt)]
        if any(bad):
            raise InvalidKeyError(f"{sum(1 for x in bad if x)} of {cnt} decapsulation keys are invalid", bad)
        self._check(rc)
        return self._split(sb, self.ss_size, cnt)

    # ---- deterministic variants: known-answer tests only ----
    def keygen_derand(self, d_z: Sequence[bytes]) -> Tuple[List[bytes], List[bytes]]:
        """TEST ONLY. d_z[i] = d||z (64 bytes). Never use predictable randomness in production."""
        blob = b"".join(d_z)
        n = len(d_z)
        eb, ep = self._outbuf(n * self.ek_size)
        db, dp = self._outbuf(n * self.dk_size)
        self._check(self._fn("keygen_derand")(self._h, n, blob, ep, dp))
        return self._split(eb, self.ek_size, n), self._split(db, self.dk_size, n)

    def encaps_derand(self, ek: Sequence[bytes], m: Sequence[bytes]) -> Tuple[List[bytes], List[bytes]]:
        """TEST ONLY. m[i] is the 32-byte message."""
        blob, stride, cnt = self._pack(list(ek), self.ek_size, "encapsulation key")
        cb, cp = self._outbuf(cnt * self.ct_size)
        sb, sp = self._outbuf(cnt * self.ss_size)
        self._check(self._fn("encaps_derand")(self._h, cnt, blob, stride, b"".join(m), cp, sp, None))
        return self._split(cb, self.ct_size, cnt), self._split(sb, self.ss_size, cnt)
