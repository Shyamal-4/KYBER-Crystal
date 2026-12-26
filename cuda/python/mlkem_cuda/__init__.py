"""mlkem_cuda -- batched ML-KEM (FIPS 203, Kyber) for Python, on NVIDIA GPUs or CPU threads.

    from mlkem_cuda import MLKEM
    with MLKEM(backend="auto") as kem:          # GPU if available, else CPU
        eks, dks = kem.keygen(1000)             # 1000 independent key pairs
        cts, ss_sender = kem.encaps(eks)        # one ciphertext + secret per key
        ss_receiver = kem.decaps(dks, cts)
        assert ss_sender == ss_receiver
"""
from .kem import MLKEM, MLKEMError, InvalidKeyError, LibraryNotFound, __version__

__all__ = ["MLKEM", "MLKEMError", "InvalidKeyError", "LibraryNotFound", "__version__"]
