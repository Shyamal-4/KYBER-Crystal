"""
Kyber786 Cryptographic Module
A production-ready implementation of a simplified Kyber786 
Post-Quantum Cryptography algorithm.
"""
import os
import hashlib
import logging
from typing import List, Tuple, Optional

# --- Configuration & Environment ---
# Standard algorithm parameters are strictly defined mathematically.
# Modifying them via environment variables compromises cryptographic integrity,
# but operational configs (like log level) are loaded from the environment.
LOG_LEVEL = os.getenv("KYBER_LOG_LEVEL", "INFO").upper()

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# --- Domain Constants ---
KYBER_N = 256
KYBER_K = 3
KYBER_Q = 3329
KYBER_ETA1 = 2
KYBER_ETA2 = 2
KYBER_DU = 10
KYBER_DV = 4
ZETA = 17  # First primitive 256th root of unity modulo 3329
MAX_MESSAGE_LENGTH = 32

# --- Custom Exceptions ---
class KyberCryptoError(Exception):
    """Base class for exceptions in this module."""
    pass

class InvalidInputError(KyberCryptoError):
    """Raised when provided input is invalid or out of bounds."""
    pass

class CryptographicOperationError(KyberCryptoError):
    """Raised when a core cryptographic computation fails."""
    pass


# --- Helper Functions ---

def _bit_rev_7(i: int) -> int:
    """Computes the 7-bit reversal of an integer i."""
    res = 0
    for _ in range(7):
        res = (res << 1) | (i & 1)
        i >>= 1
    return res

def _bytes_to_bits(byte_array: bytes) -> List[int]:
    """Converts a byte array into a bit array."""
    try:
        bits = []
        for byte in byte_array:
            for i in range(8):
                bits.append((byte >> i) & 1)
        return bits
    except Exception as e:
        logger.error("Failed to convert bytes to bits.")
        raise CryptographicOperationError(f"Byte conversion error: {e}")

# --- Core Transformations ---

def ntt(f: List[int]) -> List[int]:
    """
    Computes the Number-Theoretic Transform (NTT) representation of f in R_q.
    
    Args:
        f: A polynomial represented as a list of integers.
        
    Returns:
        The NTT representation as a list of integers.
    """
    try:
        f_hat = f.copy()
        i = 1
        length = 128
        while length >= 2:
            start = 0
            while start < 256:
                zeta_val = pow(ZETA, _bit_rev_7(i), KYBER_Q)
                i += 1
                for j in range(start, start + length):
                    t = (zeta_val * f_hat[j + length]) % KYBER_Q
                    f_hat[j + length] = (f_hat[j] - t) % KYBER_Q
                    f_hat[j] = (f_hat[j] + t) % KYBER_Q
                start += 2 * length
            length //= 2
        return f_hat
    except Exception as e:
        raise CryptographicOperationError(f"NTT computation failed: {e}")

def intt(f_hat: List[int]) -> List[int]:
    """Computes the Inverse Number-Theoretic Transform."""
    try:
        f = f_hat.copy()
        i = 127
        length = 2
        while length <= 128:
            start = 0
            while start < 256:
                zeta_val = pow(ZETA, _bit_rev_7(i), KYBER_Q)
                i -= 1
                for j in range(start, start + length):
                    t = f[j]
                    f[j] = (t + f[j + length]) % KYBER_Q
                    f[j + length] = (zeta_val * (f[j + length] - t)) % KYBER_Q
                start += 2 * length
            length *= 2
        
        # Scale by 128^-1 mod 3329 (= 3303)
        return [(x * 3303) % KYBER_Q for x in f]
    except Exception as e:
        raise CryptographicOperationError(f"INTT computation failed: {e}")

def basemul(a0: int, a1: int, b0: int, b1: int, zeta_val: int) -> Tuple[int, int]:
    """Base case multiplication for Kyber's 2-degree sub-rings."""
    r0 = (a0 * b0 + a1 * b1 * zeta_val) % KYBER_Q
    r1 = (a0 * b1 + a1 * b0) % KYBER_Q
    return r0, r1

def encode(f: List[int], l: int) -> bytes:
    """Encodes a polynomial to a byte array."""
    try:
        bits = []
        for x in f:
            val = x % KYBER_Q
            for i in range(l):
                bits.append((val >> i) & 1)
        
        bytes_out = bytearray()
        for i in range(0, len(bits), 8):
            byte_val = 0
            for j in range(8):
                if i + j < len(bits):
                    byte_val |= (bits[i + j] << j)
            bytes_out.append(byte_val)
        return bytes(bytes_out)
    except Exception as e:
        raise CryptographicOperationError(f"Encoding failed: {e}")

def decode(byte_data: bytes, l: int) -> List[int]:
    """Decodes a byte array to a polynomial."""
    try:
        beta = _bytes_to_bits(byte_data)
        f = [0] * KYBER_N
        for i in range(KYBER_N):
            f[i] = sum(beta[i * l + j] * (2**j) for j in range(l))
        return f
    except Exception as e:
        raise CryptographicOperationError(f"Decoding failed: {e}")

# --- Cryptographic Hash Functions ---

def xof(rho: bytes, i: int, j: int) -> bytes:
    """Extendable Output Function (SHAKE-128)."""
    return hashlib.shake_128(rho + bytes([i, j])).digest(384)

def prf(key: bytes, nonce: bytes) -> bytes:
    """Pseudorandom Function (SHAKE-256)."""
    return hashlib.shake_256(key + nonce).digest(64 * KYBER_ETA1)

def hash_h(data: bytes) -> bytes:
    """Hash function H (SHA3-256)."""
    return hashlib.sha3_256(data).digest()

def hash_g(data: bytes) -> Tuple[bytes, bytes]:
    """Hash function G (SHA3-512). Returns (K_bar, r)."""
    h = hashlib.sha3_512(data).digest()
    return h[:32], h[32:]

def kdf(data: bytes) -> bytes:
    """Key Derivation Function (SHAKE-256)."""
    return hashlib.shake_256(data).digest(32)

# --- Polynomial Arithmetic ---

def poly_add(a: List[int], b: List[int]) -> List[int]:
    """Adds two polynomials in R_q."""
    return [(x + y) % KYBER_Q for x, y in zip(a, b)]

def poly_sub(a: List[int], b: List[int]) -> List[int]:
    """Subtracts polynomial b from a in R_q."""
    return [(x - y) % KYBER_Q for x, y in zip(a, b)]

def poly_mul_pointwise(a_hat: List[int], b_hat: List[int]) -> List[int]:
    """Pointwise multiplication in NTT domain."""
    c_hat = [0] * KYBER_N
    for i in range(64):
        zeta_val = pow(ZETA, _bit_rev_7(64 + i), KYBER_Q)
        c_hat[4*i], c_hat[4*i+1] = basemul(
            a_hat[4*i], a_hat[4*i+1], b_hat[4*i], b_hat[4*i+1], zeta_val
        )
        c_hat[4*i+2], c_hat[4*i+3] = basemul(
            a_hat[4*i+2], a_hat[4*i+3], b_hat[4*i+2], b_hat[4*i+3], (-zeta_val) % KYBER_Q
        )
    return c_hat

def parse_bytes(byte_data: bytes) -> List[int]:
    """Algorithm 1: Parse byte stream into polynomial."""
    i = 0
    j = 0
    a_hat = [0] * KYBER_N
    
    while j < KYBER_N and i + 2 < len(byte_data):
        d1 = byte_data[i] + 256 * (byte_data[i+1] % 16)
        d2 = (byte_data[i+1] // 16) + 16 * byte_data[i+2]
        
        if d1 < KYBER_Q:
            a_hat[j] = d1
            j += 1
        if d2 < KYBER_Q and j < KYBER_N:
            a_hat[j] = d2
            j += 1
        i += 3
    return a_hat

def cbd(byte_data: bytes, eta: int) -> List[int]:
    """Algorithm 2: Centered Binomial Distribution."""
    beta = _bytes_to_bits(byte_data)
    f = [0] * KYBER_N
    for i in range(256):
        a = sum(beta[2 * i * eta + j] for j in range(eta))
        b = sum(beta[2 * i * eta + eta + j] for j in range(eta))
        f[i] = (a - b) % KYBER_Q
    return f

def poly_from_bytes(m: bytes, length: int = 32) -> List[int]:
    """Encodes a message into polynomial coefficients."""
    if len(m) > length:
        raise InvalidInputError(f"Message exceeds maximum length of {length} bytes.")
    
    padded_m = m.ljust(length, b'\x00')
    bits = _bytes_to_bits(padded_m)
    half_q = (KYBER_Q + 1) // 2 
    return [half_q * b for b in bits]

def poly_to_bytes(poly: List[int], length: int = 32) -> bytes:
    """Extracts message bytes from polynomial by rounding coefficients."""
    bits = []
    for x in poly[:length * 8]:
        bit = round((2 * (x % KYBER_Q)) / KYBER_Q) % 2
        bits.append(bit)
    
    bytes_out = bytearray()
    for i in range(0, len(bits), 8):
        byte_val = 0
        for j in range(8):
            if i + j < len(bits):
                byte_val |= (bits[i + j] << j)
        bytes_out.append(byte_val)
    return bytes(bytes_out)


# --- IND-CPA-PKE ---

def cpapke_key_gen() -> Tuple[bytes, bytes]:
    """Algorithm 4: Generates IND-CPA public and secret keys."""
    try:
        d = os.urandom(32)
        rho, sigma = hash_g(d)
        n_counter = 0
        
        a_hat = [[None for _ in range(KYBER_K)] for _ in range(KYBER_K)]
        for i in range(KYBER_K):
            for j in range(KYBER_K):
                a_hat[i][j] = parse_bytes(xof(rho, j, i))
                
        s = [None] * KYBER_K
        for i in range(KYBER_K):
            s[i] = cbd(prf(sigma, bytes([n_counter])), KYBER_ETA1)
            n_counter += 1
            
        e = [None] * KYBER_K
        for i in range(KYBER_K):
            e[i] = cbd(prf(sigma, bytes([n_counter])), KYBER_ETA1)
            n_counter += 1

        s_hat = [ntt(s_i) for s_i in s]
        e_hat = [ntt(e_i) for e_i in e]
        
        t_hat = [None] * KYBER_K
        for i in range(KYBER_K):
            t_hat[i] = e_hat[i]
            for j in range(KYBER_K):
                t_hat[i] = poly_add(t_hat[i], poly_mul_pointwise(a_hat[i][j], s_hat[j]))
                
        pk = b''.join(encode(t_i, 12) for t_i in t_hat) + rho
        sk = b''.join(encode([x % KYBER_Q for x in s_i], 12) for s_i in s_hat)
        
        logger.debug("CPA-PKE Keys generated successfully.")
        return pk, sk
    except Exception as e:
        logger.error("Failed during CPA-PKE Key Generation")
        raise CryptographicOperationError(f"Keygen error: {e}")

def cpapke_enc(pk: bytes, m: bytes, r: bytes) -> bytes:
    """Algorithm 5: Encrypts a message."""
    try:
        n_counter = 0
        encoded_t_hat_len = 12 * KYBER_K * KYBER_N // 8
        t_hat_bytes = pk[:encoded_t_hat_len]
        rho = pk[encoded_t_hat_len:]
        
        t_hat = [decode(t_hat_bytes[i * (12 * KYBER_N // 8) : (i+1) * (12 * KYBER_N // 8)], 12) 
                 for i in range(KYBER_K)]
        
        a_hat_t = [[None for _ in range(KYBER_K)] for _ in range(KYBER_K)]
        for i in range(KYBER_K):
            for j in range(KYBER_K):
                a_hat_t[i][j] = parse_bytes(xof(rho, i, j))
                
        r_vec = [None] * KYBER_K
        for i in range(KYBER_K):
            r_vec[i] = cbd(prf(r, bytes([n_counter])), KYBER_ETA1)
            n_counter += 1
            
        e1 = [None] * KYBER_K
        for i in range(KYBER_K):
            e1[i] = cbd(prf(r, bytes([n_counter])), KYBER_ETA2)
            n_counter += 1
            
        e2 = cbd(prf(r, bytes([n_counter])), KYBER_ETA2)
        r_hat = [ntt(r_i) for r_i in r_vec]
        
        u = [None] * KYBER_K
        for i in range(KYBER_K):
            tmp = [0] * KYBER_N
            for j in range(KYBER_K):
                tmp = poly_add(tmp, poly_mul_pointwise(a_hat_t[i][j], r_hat[j]))
            u[i] = poly_add(intt(tmp), e1[i])
            
        tmp_v = [0] * KYBER_N
        for j in range(KYBER_K):
            tmp_v = poly_add(tmp_v, poly_mul_pointwise(t_hat[j], r_hat[j]))
        
        m_poly = poly_from_bytes(m, 32)
        v = poly_add(poly_add(intt(tmp_v), e2), m_poly)
        c1 = b''.join(encode(u_i, 12) for u_i in u)
        c2 = encode(v, 12)
        
        return c1 + c2
    except InvalidInputError:
        raise
    except Exception as e:
        logger.error("Failed during CPA-PKE Encryption")
        raise CryptographicOperationError(f"Encryption error: {e}")

def cpapke_dec(sk: bytes, c: bytes) -> bytes:
    """Algorithm 6: Decrypts a ciphertext."""
    try:
        c1_len = int(12 * KYBER_K * KYBER_N // 8)
        c1 = c[:c1_len]
        c2 = c[c1_len:]
        
        u = [decode(c1[i * int(12 * KYBER_N // 8) : (i+1) * int(12 * KYBER_N // 8)], 12) 
             for i in range(KYBER_K)]
        v = decode(c2, 12)
        
        s_hat = [decode(sk[i * int(12 * KYBER_N // 8) : (i+1) * int(12 * KYBER_N // 8)], 12) 
                 for i in range(KYBER_K)]
        
        tmp = [0] * KYBER_N
        for i in range(KYBER_K):
            tmp = poly_add(tmp, poly_mul_pointwise(s_hat[i], ntt(u[i])))
            
        m_poly = poly_sub(v, intt(tmp))
        return poly_to_bytes(m_poly, 32)
    except Exception as e:
        logger.error("Failed during CPA-PKE Decryption")
        raise CryptographicOperationError(f"Decryption error: {e}")

# ... (Keep all constants and helper functions the same until IND-CCA-KEM) ...

# --- IND-CCA-KEM ---

def ccakem_key_gen() -> Tuple[bytes, bytes]:
    """Algorithm 7: Generates CCA-KEM keys."""
    try:
        z = os.urandom(32)
        pk, sk_prime = cpapke_key_gen()
        # sk = sk_prime (poly) + pk + h + z
        sk = sk_prime + pk + hash_h(pk) + z
        return pk, sk
    except Exception as e:
        logger.error("Failed during CCA-KEM Key Generation")
        raise CryptographicOperationError(f"KEM Keygen error: {e}")

def ccakem_encaps(pk: bytes, m: Optional[bytes] = None) -> Tuple[bytes, bytes]:
    """Algorithm 8: Encapsulate shared secret (Modified to accept optional message)."""
    try:
        # If no message provided, generate random (standard behavior)
        if m is None:
            m = os.urandom(32)
        
        # Ensure m is exactly 32 bytes for the poly conversion
        m = m.ljust(32, b'\x00')
        
        # Note: In standard Kyber, m is hashed here. To keep text readable, 
        # we use the message directly in the PKE layer.
        k_bar, r = hash_g(m + hash_h(pk))
        
        c = cpapke_enc(pk, m, r)
        k_shared = kdf(k_bar + hash_h(c))
        return c, k_shared
    except Exception as e:
        logger.error("Failed during CCA-KEM Encapsulation")
        raise CryptographicOperationError(f"KEM Encapsulation error: {e}")

def ccakem_decaps(c: bytes, sk: bytes) -> Tuple[bytes, Optional[bytes]]:
    """Decapsulate and return (Shared_Key, Decrypted_Message)."""
    try:
        # Correctly slice the secret key components
        sk_poly_len = int(12 * KYBER_K * KYBER_N // 8)
        pk_len = sk_poly_len + 32
        
        sk_prime = sk[:sk_poly_len]
        pk = sk[sk_poly_len : sk_poly_len + pk_len]
        h = sk[sk_poly_len + pk_len : sk_poly_len + pk_len + 32]
        z = sk[sk_poly_len + pk_len + 32 : sk_poly_len + pk_len + 64]
        
        # 1. Decrypt the internal message
        m_prime = cpapke_dec(sk_prime, c)
        
        # 2. Re-derive parameters to verify ciphertext integrity
        k_bar_prime, r_prime = hash_g(m_prime + h)
        c_prime = cpapke_enc(pk, m_prime, r_prime)
        
        if c == c_prime:
            # Success: Return the real shared key and the decrypted message
            return kdf(k_bar_prime + hash_h(c)), m_prime
        else:
            # Failure: Return "fooled" key and None for message
            logger.warning("Ciphertext mismatch detected.")
            return kdf(z + hash_h(c)), None
            
    except Exception as e:
        logger.error("Failed during CCA-KEM Decapsulation")
        raise CryptographicOperationError(f"KEM Decapsulation error: {e}")


def run_full_flow(message_str: str) -> dict:
    """End-to-end cryptographic flow runner."""
    if not message_str:
        raise InvalidInputError("Message string cannot be empty.")
        
    message = message_str.encode('utf-8')
    if len(message) > MAX_MESSAGE_LENGTH:
        raise InvalidInputError(f"Message exceeds {MAX_MESSAGE_LENGTH} bytes.")
        
    logger.info("Starting complete Kyber flow...")

    try:
        # 1) IND-CPA PKE Flow
        pk_cpa, sk_cpa = cpapke_key_gen()
        coins = os.urandom(32)
        ciphertext_pke = cpapke_enc(pk_cpa, message, coins)
        decrypted_pke_bytes = cpapke_dec(sk_cpa, ciphertext_pke)
        pke_text = decrypted_pke_bytes.rstrip(b'\x00').decode('utf-8', errors='ignore')

        # 2) IND-CCA KEM Flow (Passing the same message to see it on the other side)
        pk_cca, sk_cca = ccakem_key_gen()
        encaps_cipher, sender_shared_key = ccakem_encaps(pk_cca, message)
        
        receiver_shared_key, decapsulated_m_bytes = ccakem_decaps(encaps_cipher, sk_cca)

        # Convert the decapsulated message bytes back to string
        kem_text = ""
        if decapsulated_m_bytes:
            kem_text = decapsulated_m_bytes.rstrip(b'\x00').decode('utf-8', errors='ignore')

        return {
            'original': message_str,
            'pke_decrypted': pke_text,
            'kem_decapsulated_text': kem_text,
            'kem_sender_key_hex': sender_shared_key.hex(),
            'kem_receiver_key_hex': receiver_shared_key.hex(),
            'pke_ciphertext_hex': ciphertext_pke.hex(),
            'kem_ciphertext_hex': encaps_cipher.hex()
        }
    except Exception as e:
        logger.error(f"Full flow execution failed: {e}")
        raise CryptographicOperationError(f"Workflow error: {e}")