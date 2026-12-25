"""Educational pure-Python implementation of CRYSTALS-Kyber-512 (v3.02).

This module implements Kyber-512 (the round-3 specification that preceded
ML-KEM-512; it is not FIPS 203 compatible). It is intended strictly for learning and
experimentation and MUST NOT be used to protect production data because pure
Python is not hardened against timing or side-channel attacks.
"""

import hashlib
import hmac
import os
import sys

# Kyber-512 Parameters
n = 256
k = 2
q = 3329
eta1 = 3
eta2 = 2
du = 10
dv = 4

# Derived byte lengths (Kyber-512)
POLY_BYTES = 12 * n // 8                    # 384 bytes
CPA_SK_BYTES = k * POLY_BYTES               # 768 bytes
PK_BYTES = CPA_SK_BYTES + 32                # 800 bytes
KEM_SK_BYTES = CPA_SK_BYTES + PK_BYTES + 64 # 1632 bytes
CIPHERTEXT_BYTES = (du * k + dv) * n // 8   # 768 bytes
SHARED_KEY_BYTES = 32


def _bit_rev_7(value: int) -> int:
    """Reverse the lowest 7 bits of value."""
    result = 0
    for _ in range(7):
        result = (result << 1) | (value & 1)
        value >>= 1
    return result


# Precomputed roots of unity in bit-reversed order for NTT (zeta = 17 mod 3329)
ZETAS = [pow(17, _bit_rev_7(i), q) for i in range(128)]
INV_128 = pow(128, -1, q)  # 3303 mod 3329


# --- Helper & Arithmetic Functions ---

def BytesToBits(B):
    """Convert a byte sequence into a little-endian bit list."""
    bits = []
    for byte in B:
        for i in range(8):
            bits.append((byte >> i) & 1)
    return bits


def Compress(x, d):
    """Compress polynomial coefficients in Z_q to d bits using exact integer math."""
    modulus = 1 << d
    return [(((xi % q) << d) + q // 2) // q % modulus for xi in x]


def Decompress(x, d):
    """Decompress d-bit polynomial coefficients back into Z_q."""
    if d < 1:
        raise ValueError("Compression bit width d must be >= 1.")
    half = 1 << (d - 1)
    modulus = 1 << d
    return [(((xi % modulus) * q) + half) >> d for xi in x]


def Encode(f, l):
    """Encode a polynomial with l-bit coefficients into a byte string."""
    if len(f) != n:
        raise ValueError(f"Expected polynomial of length {n}, got {len(f)}.")
    if l < 1 or l > 12:
        raise ValueError(f"Encoding bit width l must be in 1..12, got {l}.")
    mask = (1 << l) - 1
    bits = []
    for x in f:
        val = (x % q) if l == 12 else (x & mask)
        for i in range(l):
            bits.append((val >> i) & 1)

    bytes_out = bytearray()
    for i in range(0, len(bits), 8):
        byte_val = 0
        for j in range(8):
            byte_val |= bits[i + j] << j
        bytes_out.append(byte_val)
    return bytes(bytes_out)


def XOF(rho, i, j, length=840):
    """Extendable Output Function (SHAKE-128) producing `length` bytes."""
    return hashlib.shake_128(rho + bytes([i, j])).digest(length)


def PRF(key, nonce, eta=eta1):
    """Pseudorandom Function (SHAKE-256) sized for CBD with parameter `eta`."""
    return hashlib.shake_256(key + nonce).digest(64 * eta)


def H(data):
    """Hash function H (SHA3-256)."""
    return hashlib.sha3_256(data).digest()


def G(data):
    """Hash function G (SHA3-512). Returns a tuple (K_bar, r)."""
    h = hashlib.sha3_512(data).digest()
    return h[:32], h[32:]


def KDF(data):
    """Key Derivation Function (SHAKE-256 -> 32 bytes)."""
    return hashlib.shake_256(data).digest(SHARED_KEY_BYTES)


def poly_add(a, b):
    """Add two polynomials in R_q."""
    return [(x + y) % q for x, y in zip(a, b)]


def poly_sub(a, b):
    """Subtract polynomial b from a in R_q."""
    return [(x - y) % q for x, y in zip(a, b)]


def NTT(f):
    """Compute the forward Number Theoretic Transform (Cooley-Tukey)."""
    if len(f) != n:
        raise ValueError(f"Expected polynomial of length {n}, got {len(f)}.")
    f_hat = [x % q for x in f]
    k_idx = 1
    length = 128
    while length >= 2:
        start = 0
        while start < n:
            zeta = ZETAS[k_idx]
            k_idx += 1
            for j in range(start, start + length):
                t = (zeta * f_hat[j + length]) % q
                f_hat[j + length] = (f_hat[j] - t) % q
                f_hat[j] = (f_hat[j] + t) % q
            start += 2 * length
        length //= 2
    return f_hat


def NTT_inv(f_hat):
    """Compute the inverse Number Theoretic Transform (Gentleman-Sande)."""
    if len(f_hat) != n:
        raise ValueError(f"Expected polynomial of length {n}, got {len(f_hat)}.")
    f = [x % q for x in f_hat]
    k_idx = 127
    length = 2
    while length <= 128:
        start = 0
        while start < n:
            zeta = ZETAS[k_idx]
            k_idx -= 1
            for j in range(start, start + length):
                t = f[j]
                f[j] = (t + f[j + length]) % q
                f[j + length] = (zeta * (f[j + length] - t)) % q
            start += 2 * length
        length *= 2
    return [(x * INV_128) % q for x in f]


def _base_case_multiply(a0, a1, b0, b1, gamma):
    """Multiply two degree-1 polynomials modulo (X^2 - gamma, q)."""
    c0 = (a0 * b0 + a1 * b1 * gamma) % q
    c1 = (a0 * b1 + a1 * b0) % q
    return c0, c1


def poly_mul_ntt(a_hat, b_hat):
    """Multiply two polynomials in the Kyber NTT domain (T_q)."""
    if len(a_hat) != n or len(b_hat) != n:
        raise ValueError(f"Expected polynomials of length {n}.")
    c_hat = [0] * n
    for i in range(64):
        gamma = ZETAS[64 + i]
        idx = 4 * i
        c_hat[idx], c_hat[idx + 1] = _base_case_multiply(
            a_hat[idx], a_hat[idx + 1], b_hat[idx], b_hat[idx + 1], gamma
        )
        c_hat[idx + 2], c_hat[idx + 3] = _base_case_multiply(
            a_hat[idx + 2], a_hat[idx + 3], b_hat[idx + 2], b_hat[idx + 3], q - gamma
        )
    return c_hat


# Backward-compatible alias for the NTT multiplication function
poly_mul_pointwise = poly_mul_ntt


# --- Core Sampling & Serialization Algorithms ---

def Parse(B):
    """
    Algorithm 1: Parse
    Rejection-sample a byte stream into an NTT-domain polynomial in T_q.
    """
    i = 0
    j = 0
    a_hat = [0] * n

    while j < n and i + 2 < len(B):
        d1 = B[i] + 256 * (B[i + 1] & 0x0F)
        d2 = (B[i + 1] >> 4) + 16 * B[i + 2]

        if d1 < q:
            a_hat[j] = d1
            j += 1
        if d2 < q and j < n:
            a_hat[j] = d2
            j += 1
        i += 3

    if j < n:
        raise ValueError(f"Input byte stream too short for Parse: filled {j}/{n} coefficients.")
    return a_hat


def _sample_ntt(rho, i, j):
    """Sample a full uniform NTT polynomial, expanding XOF output if needed."""
    length = 840
    while True:
        try:
            return Parse(XOF(rho, i, j, length=length))
        except ValueError:
            length *= 2


def CBD(B, eta):
    """
    Algorithm 2: Centered Binomial Distribution
    Deterministically sample a small polynomial from 64 * eta bytes.
    """
    expected_bytes = 64 * eta
    if len(B) < expected_bytes:
        raise ValueError(f"CBD requires at least {expected_bytes} bytes, got {len(B)}.")
    beta = BytesToBits(B[:expected_bytes])
    f = [0] * n

    for i in range(n):
        a = sum(beta[2 * i * eta + j] for j in range(eta))
        b = sum(beta[2 * i * eta + eta + j] for j in range(eta))
        f[i] = (a - b) % q

    return f


def Decode(B, l):
    """
    Algorithm 3: Decode
    Deserialize a byte string of length 32 * l into a polynomial.
    """
    expected_bytes = 32 * l
    if len(B) != expected_bytes:
        raise ValueError(f"Decode with l={l} expects {expected_bytes} bytes, got {len(B)}.")
    beta = BytesToBits(B)
    f = [0] * n

    for i in range(n):
        f[i] = sum(beta[i * l + j] << j for j in range(l))

    return f


# --- IND-CPA-PKE ---

def CPAPKE_KeyGen(d=None):
    """
    Algorithm 4: Kyber.CPAPKE.KeyGen()
    Output public key pk (800 bytes) and secret key sk (768 bytes).
    """
    if d is None:
        d = os.urandom(32)
    elif len(d) != 32:
        raise ValueError("Seed d must be 32 bytes.")
    rho, sigma = G(d)
    N = 0

    # Generate matrix A_hat in NTT domain (transposed indexing matches Kyber spec)
    A_hat = [[_sample_ntt(rho, j, i) for j in range(k)] for i in range(k)]

    # Sample secret vector s and error vector e
    s = []
    for _ in range(k):
        s.append(CBD(PRF(sigma, bytes([N]), eta1), eta1))
        N += 1

    e = []
    for _ in range(k):
        e.append(CBD(PRF(sigma, bytes([N]), eta1), eta1))
        N += 1

    s_hat = [NTT(s_i) for s_i in s]
    e_hat = [NTT(e_i) for e_i in e]

    # t_hat = A_hat o s_hat + e_hat
    t_hat = []
    for i in range(k):
        acc = e_hat[i]
        for j in range(k):
            acc = poly_add(acc, poly_mul_ntt(A_hat[i][j], s_hat[j]))
        t_hat.append(acc)

    pk = b"".join(Encode(t_i, 12) for t_i in t_hat) + rho
    sk = b"".join(Encode(s_i, 12) for s_i in s_hat)
    return pk, sk


def CPAPKE_Enc(pk, m, r):
    """
    Algorithm 5: Kyber.CPAPKE.Enc(pk, m, r)
    Encrypt 32-byte message m using public key pk and 32-byte coins r.
    """
    if len(pk) != PK_BYTES:
        raise ValueError(f"Expected {PK_BYTES}-byte public key, got {len(pk)}.")
    if len(m) != 32:
        raise ValueError(f"Expected 32-byte message, got {len(m)}.")
    if len(r) != 32:
        raise ValueError(f"Expected 32-byte randomness r, got {len(r)}.")

    N = 0
    t_hat_bytes = pk[:CPA_SK_BYTES]
    rho = pk[CPA_SK_BYTES:]
    t_hat = [
        Decode(t_hat_bytes[i * POLY_BYTES : (i + 1) * POLY_BYTES], 12)
        for i in range(k)
    ]

    # Regenerate transposed matrix A_hat_T in NTT domain
    A_hat_T = [[_sample_ntt(rho, i, j) for j in range(k)] for i in range(k)]

    # Sample randomness vector r_vec and noise terms e1, e2
    r_vec = []
    for _ in range(k):
        r_vec.append(CBD(PRF(r, bytes([N]), eta1), eta1))
        N += 1

    e1 = []
    for _ in range(k):
        e1.append(CBD(PRF(r, bytes([N]), eta2), eta2))
        N += 1

    e2 = CBD(PRF(r, bytes([N]), eta2), eta2)
    r_hat = [NTT(r_i) for r_i in r_vec]

    # u = NTT^-1(A_hat_T o r_hat) + e1
    u = []
    for i in range(k):
        acc = [0] * n
        for j in range(k):
            acc = poly_add(acc, poly_mul_ntt(A_hat_T[i][j], r_hat[j]))
        u.append(poly_add(NTT_inv(acc), e1[i]))

    # v = NTT^-1(t_hat^T o r_hat) + e2 + Decompress_1(Decode_1(m))
    acc_v = [0] * n
    for j in range(k):
        acc_v = poly_add(acc_v, poly_mul_ntt(t_hat[j], r_hat[j]))
    m_poly = Decompress(Decode(m, 1), 1)
    v = poly_add(poly_add(NTT_inv(acc_v), e2), m_poly)

    c1 = b"".join(Encode(Compress(u_i, du), du) for u_i in u)
    c2 = Encode(Compress(v, dv), dv)
    return c1 + c2


def CPAPKE_Dec(sk, c):
    """
    Algorithm 6: Kyber.CPAPKE.Dec(sk, c)
    Decrypt ciphertext c (768 bytes) using secret key sk (768 bytes).
    """
    if len(sk) != CPA_SK_BYTES:
        raise ValueError(f"Expected {CPA_SK_BYTES}-byte CPA secret key, got {len(sk)}.")
    if len(c) != CIPHERTEXT_BYTES:
        raise ValueError(f"Expected {CIPHERTEXT_BYTES}-byte ciphertext, got {len(c)}.")

    u_chunk_bytes = 32 * du
    c1_len = k * u_chunk_bytes
    c1 = c[:c1_len]
    c2 = c[c1_len:]

    u = [
        Decompress(Decode(c1[i * u_chunk_bytes : (i + 1) * u_chunk_bytes], du), du)
        for i in range(k)
    ]
    v = Decompress(Decode(c2, dv), dv)
    s_hat = [
        Decode(sk[i * POLY_BYTES : (i + 1) * POLY_BYTES], 12)
        for i in range(k)
    ]

    acc = [0] * n
    for i in range(k):
        acc = poly_add(acc, poly_mul_ntt(s_hat[i], NTT(u[i])))

    m_poly = poly_sub(v, NTT_inv(acc))
    return Encode(Compress(m_poly, 1), 1)


# --- IND-CCA-KEM ---

def CCAKEM_KeyGen(d=None, z=None):
    """
    Algorithm 7: Kyber.CCAKEM.KeyGen()
    Output CCA-secure public key pk (800 bytes) and secret key sk (1632 bytes).
    """
    if z is None:
        z = os.urandom(32)
    elif len(z) != 32:
        raise ValueError("Seed z must be 32 bytes.")
    pk, sk_prime = CPAPKE_KeyGen(d=d)
    sk = sk_prime + pk + H(pk) + z
    return pk, sk


def CCAKEM_Encaps(pk, m=None):
    """
    Algorithm 8: Kyber.CCAKEM.Enc(pk)
    Generate a ciphertext (768 bytes) and 32-byte shared secret K.
    """
    if m is None:
        m = os.urandom(32)
    elif len(m) != 32:
        raise ValueError("Message m must be 32 bytes.")
    m = H(m)

    K_bar, r = G(m + H(pk))
    c = CPAPKE_Enc(pk, m, r)
    K = KDF(K_bar + H(c))
    return c, K


def CCAKEM_DecapsWithCiphertext(c, sk):
    """Decapsulate c and return (recomputed_ciphertext_or_None, shared_key)."""
    if len(c) != CIPHERTEXT_BYTES:
        raise ValueError(f"Expected {CIPHERTEXT_BYTES}-byte ciphertext, got {len(c)}.")
    if len(sk) != KEM_SK_BYTES:
        raise ValueError(f"Expected {KEM_SK_BYTES}-byte KEM secret key, got {len(sk)}.")

    sk_prime = sk[:CPA_SK_BYTES]
    pk = sk[CPA_SK_BYTES : CPA_SK_BYTES + PK_BYTES]
    h = sk[CPA_SK_BYTES + PK_BYTES : CPA_SK_BYTES + PK_BYTES + 32]
    z = sk[CPA_SK_BYTES + PK_BYTES + 32 : KEM_SK_BYTES]

    m_prime = CPAPKE_Dec(sk_prime, c)
    K_bar_prime, r_prime = G(m_prime + h)
    c_prime = CPAPKE_Enc(pk, m_prime, r_prime)

    if hmac.compare_digest(c, c_prime):
        return c_prime, KDF(K_bar_prime + H(c))
    # Implicit rejection upon re-encryption mismatch
    return None, KDF(z + H(c))


def CCAKEM_Decaps(c, sk):
    """
    Algorithm 9: Kyber.CCAKEM.Dec(c, sk)
    Decapsulate the 32-byte shared secret from ciphertext c.
    """
    _, shared_key = CCAKEM_DecapsWithCiphertext(c, sk)
    return shared_key


# --- Demo Workflow ---

def run_full_flow(message_str: str):
    """Run full IND-CPA PKE and IND-CCA2 KEM round-trips for a <=32-byte message."""
    message = message_str.encode("utf-8")[:32].ljust(32, b"\x00")

    # 1) IND-CPA PKE
    pk_cpa, sk_cpa = CPAPKE_KeyGen()
    coins = os.urandom(32)
    ciphertext = CPAPKE_Enc(pk_cpa, message, coins)
    decrypted_bytes = CPAPKE_Dec(sk_cpa, ciphertext)

    # 2) IND-CCA2 KEM
    pk_cca, sk_cca = CCAKEM_KeyGen()
    encaps_cipher, sender_key = CCAKEM_Encaps(pk_cca)
    decapsulated_cipher, receiver_key = CCAKEM_DecapsWithCiphertext(encaps_cipher, sk_cca)

    original = message.rstrip(b"\x00").decode("utf-8", errors="ignore")
    decrypted = decrypted_bytes.rstrip(b"\x00").decode("utf-8", errors="ignore")

    return {
        "original": original,
        "ciphertext_hex": ciphertext.hex(),
        "decrypted": decrypted,
        "encapsulated_cipher_hex": encaps_cipher.hex(),
        "decapsulated_cipher_hex": (
            decapsulated_cipher.hex() if decapsulated_cipher is not None else None
        ),
        "sender_shared_key_hex": sender_key.hex(),
        "receiver_shared_key_hex": receiver_key.hex(),
        "pke_match": original == decrypted,
        "kem_match": sender_key == receiver_key,
    }


if __name__ == "__main__":
    if len(sys.argv) > 1:
        user_msg = " ".join(sys.argv[1:])
    else:
        user_msg = input("Enter a message to encrypt/encapsulate (up to 32 bytes): ")

    results = run_full_flow(user_msg)

    print("\n--- Results (Kyber-512 / v3.02 educational demo) ---")
    print(f"Original: {results['original']}")
    print(f"PKE Ciphertext ({CIPHERTEXT_BYTES} bytes, hex prefix): {results['ciphertext_hex'][:64]}...")
    print(f"Decrypted: {results['decrypted']}")
    print(f"KEM Ciphertext ({CIPHERTEXT_BYTES} bytes, hex prefix): {results['encapsulated_cipher_hex'][:64]}...")
    print(f"Sender Shared Key:   {results['sender_shared_key_hex']}")
    print(f"Receiver Shared Key: {results['receiver_shared_key_hex']}")

    if results["kem_match"]:
        print("KEM Success: shared keys match")
    else:
        print("KEM Warning: shared keys differ")

    if results["pke_match"]:
        print("PKE Success: decrypted matches original")
    else:
        print("PKE Warning: decrypted differs from original")
