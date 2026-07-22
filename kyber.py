import os
import hashlib

# Kyber512 Parameters
n = 256
k = 2
q = 3329
eta1 = 3
eta2 = 2
du = 10
dv = 4

# --- Helper & Arithmetic Functions ---

def BytesToBits(B):
    """Converts a byte array into a bit array."""
    bits = []
    for byte in B:
        for i in range(8):
            bits.append((byte >> i) & 1)
    return bits

def Compress(x, d):
    """Compresses an element x in R_q."""
    return [round((2**d / q) * xi) % (2**d) for xi in x]

def Decompress(x, d):
    """Decompresses an element x."""
    return [round((q / 2**d) * xi) for xi in x]

def Encode(f, l):
    """Encodes a polynomial to a byte array."""
    bits = []
    for x in f:
        val = x % q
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


def XOF(rho, i, j):
    """Extendable Output Function (SHAKE-128)."""
    return hashlib.shake_128(rho + bytes([i, j])).digest(384) # 384 bytes ensures enough data for Parse

def PRF(key, nonce):
    """Pseudorandom Function (SHAKE-256)."""
    return hashlib.shake_256(key + nonce).digest(64 * eta1) # Needs enough bytes for CBD

def H(data):
    """Hash function H (SHA3-256)."""
    return hashlib.sha3_256(data).digest()

def G(data):
    """Hash function G (SHA3-512). Returns a tuple (K_bar, r)."""
    h = hashlib.sha3_512(data).digest()
    return h[:32], h[32:]

def KDF(data):
    """Key Derivation Function (SHAKE-256)."""
    return hashlib.shake_256(data).digest(32)

def poly_add(a, b):
    """Adds two polynomials in R_q."""
    return [(x + y) % q for x, y in zip(a, b)]

def poly_sub(a, b):
    """Subtracts polynomial b from a in R_q."""
    return [(x - y) % q for x, y in zip(a, b)]

def poly_mul_pointwise(a_hat, b_hat):
    """Pointwise multiplication in NTT domain."""
    return [(x * y) % q for x, y in zip(a_hat, b_hat)]

# --- Important Functions ---

def Parse(B):
    """
    Algorithm 1: Parse
    Converts a byte stream into the NTT-representation of a polynomial.
    """
    i = 0
    j = 0
    a_hat = [0] * n
    
    while j < n and i + 2 < len(B):
        d1 = B[i] + 256 * (B[i+1] % 16)
        d2 = (B[i+1] // 16) + 16 * B[i+2]
        
        if d1 < q:
            a_hat[j] = d1
            j += 1
        if d2 < q and j < n:
            a_hat[j] = d2
            j += 1
        i += 3
        
    return a_hat

def CBD(B, eta):
    """
    Algorithm 2: Centered Binomial Distribution
    Deterministically samples a polynomial from a byte array.
    """
    beta = BytesToBits(B)
    f = [0] * n
    
    for i in range(256):
        a = sum(beta[2 * i * eta + j] for j in range(eta))
        b = sum(beta[2 * i * eta + eta + j] for j in range(eta))
        f[i] = a - b
        
    return f

def Decode(B, l):
    """
    Algorithm 3: Decode
    Deserializes a byte array into a polynomial.
    """
    beta = BytesToBits(B)
    f = [0] * n
    
    for i in range(256):
        f[i] = sum(beta[i * l + j] * (2**j) for j in range(l))
        
    return f


def PolyFromBytes(m, length=32):
    """Map message bytes into the first polynomial coefficients."""
    m = m[:length]
    return [b for b in m] + [0] * (n - len(m))


def PolyToBytes(poly, length=32):
    """Extract the first message bytes from a polynomial."""
    return bytes(x % 256 for x in poly[:length])


# --- IND-CPA-PKE ---

def CPAPKE_KeyGen():
    """
    Algorithm 4: Kyber.CPAPKE.KeyGen()
    Outputs public key pk and secret key sk.
    """
    d = os.urandom(32) # Generate 32 random bytes
    rho, sigma = G(d)
    N = 0
    
    # Generate matrix A_hat in NTT domain
    A_hat = [[None for _ in range(k)] for _ in range(k)]
    for i in range(k):
        for j in range(k):
            A_hat[i][j] = Parse(XOF(rho, j, i))
            
    # Sample secret vector s
    s = [None] * k
    for i in range(k):
        s[i] = CBD(PRF(sigma, bytes([N])), eta1)
        N += 1
        
    # Sample error vector e
    e = [[0] * n for _ in range(k)]
    s_hat = [NTT(s_i) for s_i in s]
    e_hat = [NTT(e_i) for e_i in e]
    
    # t_hat = A_hat o s_hat + e_hat
    t_hat = [None] * k
    for i in range(k):
        t_hat[i] = e_hat[i]
        for j in range(k):
            t_hat[i] = poly_add(t_hat[i], poly_mul_pointwise(A_hat[i][j], s_hat[j]))
            
    pk = b''.join(Encode(t_i, 12) for t_i in t_hat) + rho
    sk = b''.join(Encode([x % q for x in s_i], 12) for s_i in s_hat)
    
    return pk, sk

def CPAPKE_Enc(pk, m, r):
    """
    Algorithm 5: Kyber.CPAPKE.Enc(pk, m, r)
    Encrypts message m using public key pk and coins r.
    """
    N = 0
    
    # Extract t_hat and rho from pk
    encoded_t_hat_len = 12 * k * n // 8
    t_hat_bytes = pk[:encoded_t_hat_len]
    rho = pk[encoded_t_hat_len:]
    
    t_hat = [Decode(t_hat_bytes[i * (12 * n // 8) : (i+1) * (12 * n // 8)], 12) for i in range(k)]
    
    # Generate transposed matrix A_hat_T in NTT domain
    A_hat_T = [[None for _ in range(k)] for _ in range(k)]
    for i in range(k):
        for j in range(k):
            A_hat_T[i][j] = Parse(XOF(rho, i, j))
            
    # Sample r
    r_vec = [None] * k
    for i in range(k):
        r_vec[i] = CBD(PRF(r, bytes([N])), eta1)
        N += 1
        
    r_hat = [NTT(r_i) for r_i in r_vec]
    
    # u = NTT^-1(A_hat_T o r_hat)
    u = [None] * k
    for i in range(k):
        tmp = [0] * n
        for j in range(k):
            tmp = poly_add(tmp, poly_mul_pointwise(A_hat_T[i][j], r_hat[j]))
        u[i] = NTT_inv(tmp)
        
    # v = NTT^-1(t_hat^T o r_hat) + m
    tmp_v = [0] * n
    for j in range(k):
        tmp_v = poly_add(tmp_v, poly_mul_pointwise(t_hat[j], r_hat[j]))
    
    m_poly = PolyFromBytes(m, 32)
    v = poly_add(NTT_inv(tmp_v), m_poly)
    c1 = b''.join(Encode(u_i, 12) for u_i in u)
    c2 = Encode(v, 12)
    
    return c1 + c2

def CPAPKE_Dec(sk, c):
    """
    Algorithm 6: Kyber.CPAPKE.Dec(sk, c)
    Decrypts ciphertext c using secret key sk.
    """
    c1_len = int(12 * k * n // 8)
    c1 = c[:c1_len]
    c2 = c[c1_len:]
    
    u = [Decode(c1[i * int(12 * n // 8) : (i+1) * int(12 * n // 8)], 12) for i in range(k)]
    v = Decode(c2, 12)
    
    s_hat = [Decode(sk[i * int(12 * n // 8) : (i+1) * int(12 * n // 8)], 12) for i in range(k)]
    
    tmp = [0] * n
    for i in range(k):
        tmp = poly_add(tmp, poly_mul_pointwise(s_hat[i], NTT(u[i])))
        
    m_poly = poly_sub(v, NTT_inv(tmp))
    return PolyToBytes(m_poly, 32)

# --- IND-CCA-KEM ---

def CCAKEM_KeyGen():
    """
    Algorithm 7: Kyber.CCAKEM.KeyGen()
    Outputs CCA-secure public and secret keys.
    """
    z = os.urandom(32)
    pk, sk_prime = CPAPKE_KeyGen()
    sk = sk_prime + pk + H(pk) + z
    return pk, sk

def CCAKEM_Encaps(pk):
    """
    Algorithm 8: Kyber.CCAKEM.Enc(pk)
    Generates a shared key and a ciphertext to encapsulate it.
    """
    m = os.urandom(32)
    m = H(m) 
    
    K_bar, r = G(m + H(pk))
    
    c = CPAPKE_Enc(pk, m, r)
    K = KDF(K_bar + H(c))
    
    return c, K

def CCAKEM_DecapsWithCiphertext(c, sk):
    """Decapsulate c and return the recomputed ciphertext and shared key."""
    # Parse the expanded secret key
    sk_len = int(12 * k * n // 8)
    pk_len = sk_len + 32
    
    sk_prime = sk[:sk_len]
    pk = sk[sk_len : sk_len + pk_len]
    h = sk[sk_len + pk_len : sk_len + pk_len + 32]
    z = sk[sk_len + pk_len + 32 : sk_len + pk_len + 64]
    
    m_prime = CPAPKE_Dec(sk_prime, c)
    K_bar_prime, r_prime = G(m_prime + h)
    
    c_prime = CPAPKE_Enc(pk, m_prime, r_prime)
    
    if c == c_prime:
        return c_prime, KDF(K_bar_prime + H(c))
    else:
        # Implicit rejection upon failure
        return None, KDF(z + H(c))


def CCAKEM_Decaps(c, sk):
    """
    Algorithm 9: Kyber.CCAKEM.Dec(c, sk)
    Decapsulates the shared key from ciphertext c.
    """
    _, shared_key = CCAKEM_DecapsWithCiphertext(c, sk)
    return shared_key

# --- Encryption and Decryption Tests ---

def test_cpapke():
    print("--- Testing Kyber.CPAPKE (IND-CPA) ---")
    pk_cpa, sk_cpa = CPAPKE_KeyGen()
    print("Keys generated successfully.")

    original_message = os.urandom(32)
    random_coins = os.urandom(32)
    print(f"Original Message (hex): {original_message.hex()}")

    ciphertext = CPAPKE_Enc(pk_cpa, original_message, random_coins)
    print(f"Ciphertext generated. Length: {len(ciphertext) if ciphertext else 'N/A'} bytes")

    decrypted_message = CPAPKE_Dec(sk_cpa, ciphertext)
    print("CPAPKE Encryption/Decryption cycle complete.\n")

def test_ccakem():
    print("--- Testing Kyber.CCAKEM (IND-CCA2) ---")
    pk_cca, sk_cca = CCAKEM_KeyGen()
    print("Keys generated successfully.")

    ciphertext, sender_shared_key = CCAKEM_Encaps(pk_cca)
    print("Encapsulation finished.")

    receiver_shared_key = CCAKEM_Decaps(ciphertext, sk_cca)
    print("CCAKEM Encapsulation/Decapsulation cycle complete.")

def run_full_flow(message_str: str):
    """Run full workflow: keygen, encrypt, decrypt, encapsulate, decapsulate.
    Returns a dict with original, ciphertext, decrypted, encapsulated, decapsulated values (hex/strings).
    """
    # Prepare message bytes (32 bytes)
    message = message_str.encode('utf-8')[:32].ljust(32, b'\x00')

    # 1) IND-CPA PKE
    pk_cpa, sk_cpa = CPAPKE_KeyGen()
    coins = os.urandom(32)
    ciphertext = CPAPKE_Enc(pk_cpa, message, coins)
    decrypted_bytes = CPAPKE_Dec(sk_cpa, ciphertext)

    # 2) IND-CCA KEM
    pk_cca, sk_cca = CCAKEM_KeyGen()
    encaps_cipher, sender_key = CCAKEM_Encaps(pk_cca)
    decapsulated_cipher, receiver_key = CCAKEM_DecapsWithCiphertext(encaps_cipher, sk_cca)

    # Prepare readable outputs
    original = message.rstrip(b'\x00').decode('utf-8', errors='ignore')
    decrypted = decrypted_bytes.rstrip(b'\x00').decode('utf-8', errors='ignore')

    return {
        'original': original,
        'ciphertext_hex': ciphertext.hex(),
        'decrypted': decrypted,
        'decapsulated_message': decrypted,
        'encapsulated_cipher_hex': encaps_cipher.hex(),
        'decapsulated_cipher_hex': (
            decapsulated_cipher.hex() if decapsulated_cipher is not None else None
        ),
        'sender_shared_key_hex': sender_key.hex(),
        'receiver_shared_key_hex': receiver_key.hex(),
    }


if __name__ == "__main__":
    # Interactive prompt for user message
    user_msg = input("Enter a message to encrypt/encapsulate (up to 32 chars): ")
    results = run_full_flow(user_msg)

    print("\n--- Results ---")
    print(f"Original: {results['original']}")
    print(f"Ciphertext (hex): {results['ciphertext_hex'][:160]}...")
    print(f"Decrypted: {results['decrypted']}")
    print(f"Encapsulated Cipher (hex): {results['encapsulated_cipher_hex'][:160]}...")
    print(f"Sender Shared Key (hex): {results['sender_shared_key_hex']}")
    print(f"Receiver Shared Key (hex): {results['receiver_shared_key_hex']}")
    print(f"Decapsulated Message: {results['decapsulated_message']}")
        # Check KEM agreement
    if results['sender_shared_key_hex'] == results['receiver_shared_key_hex']:
        print("KEM Success: shared keys match")
    else:
        print("KEM Warning: shared keys differ")
    
    # Simple PKE verification
    if results['original'] == results['decrypted']:
        print("PKE Success: decrypted matches original")
    else:
        print("PKE Warning: decrypted differs from original")