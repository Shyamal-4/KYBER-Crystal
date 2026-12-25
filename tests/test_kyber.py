import os
import random
import unittest

import kyber


def schoolbook_negacyclic_mul(a, b, q=kyber.q):
    """Reference multiplication in Z_q[X] / (X^256 + 1)."""
    n = kyber.n
    res = [0] * n
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            if i + j < n:
                res[i + j] = (res[i + j] + ai * bj) % q
            else:
                res[i + j - n] = (res[i + j - n] - ai * bj) % q
    return res


class TestKyber512(unittest.TestCase):
    def test_constants_and_roots_of_unity(self):
        self.assertEqual(pow(17, 128, kyber.q), kyber.q - 1)
        self.assertEqual(pow(17, 256, kyber.q), 1)
        self.assertEqual((128 * kyber.INV_128) % kyber.q, 1)

    def test_ntt_round_trip(self):
        rng = random.Random(42)
        for _ in range(10):
            poly = [rng.randrange(kyber.q) for _ in range(kyber.n)]
            self.assertEqual(kyber.NTT_inv(kyber.NTT(poly)), poly)

    def test_ntt_multiplication_matches_schoolbook(self):
        rng = random.Random(7)
        for _ in range(5):
            a = [rng.randrange(kyber.q) for _ in range(kyber.n)]
            b = [rng.randrange(kyber.q) for _ in range(kyber.n)]
            expected = schoolbook_negacyclic_mul(a, b)
            actual = kyber.NTT_inv(kyber.poly_mul_ntt(kyber.NTT(a), kyber.NTT(b)))
            self.assertEqual(actual, expected)

    def test_compress_decompress_exact_matches_round(self):
        for d in (1, 4, 10):
            for x in range(kyber.q):
                expected = round((2**d / kyber.q) * x) % (2**d)
                self.assertEqual(kyber.Compress([x], d)[0], expected)
            for y in range(2**d):
                expected = int(((y * kyber.q) + (1 << (d - 1))) >> d)
                self.assertEqual(kyber.Decompress([y], d)[0], expected)

    def test_encode_decode_round_trip(self):
        rng = random.Random(123)
        for l in (1, 4, 10, 12):
            bound = kyber.q if l == 12 else 1 << l
            poly = [rng.randrange(bound) for _ in range(kyber.n)]
            encoded = kyber.Encode(poly, l)
            self.assertEqual(len(encoded), 32 * l)
            self.assertEqual(kyber.Decode(encoded, l), poly)

    def test_parse_rejects_short_buffer(self):
        with self.assertRaises(ValueError):
            kyber.Parse(b"\x00" * 300)

    def test_parse_full_length_from_xof(self):
        poly = kyber.Parse(kyber.XOF(b"\x01" * 32, 0, 1))
        self.assertEqual(len(poly), kyber.n)
        self.assertTrue(all(0 <= c < kyber.q for c in poly))

    def test_cpapke_key_and_ciphertext_sizes_and_round_trip(self):
        for i in range(10):
            d = bytes([i]) * 32
            pk, sk = kyber.CPAPKE_KeyGen(d=d)
            self.assertEqual(len(pk), kyber.PK_BYTES)
            self.assertEqual(len(sk), kyber.CPA_SK_BYTES)
            msg = os.urandom(32)
            coins = os.urandom(32)
            ct = kyber.CPAPKE_Enc(pk, msg, coins)
            self.assertEqual(len(ct), kyber.CIPHERTEXT_BYTES)
            self.assertEqual(kyber.CPAPKE_Dec(sk, ct), msg)

    def test_cpapke_is_deterministic_with_fixed_seeds(self):
        d = bytes(range(32))
        pk1, sk1 = kyber.CPAPKE_KeyGen(d=d)
        pk2, sk2 = kyber.CPAPKE_KeyGen(d=d)
        self.assertEqual((pk1, sk1), (pk2, sk2))
        msg = b"A" * 32
        coins = b"B" * 32
        self.assertEqual(kyber.CPAPKE_Enc(pk1, msg, coins), kyber.CPAPKE_Enc(pk2, msg, coins))

    def test_ccakem_round_trip_and_sizes(self):
        for _ in range(10):
            pk, sk = kyber.CCAKEM_KeyGen()
            self.assertEqual(len(pk), kyber.PK_BYTES)
            self.assertEqual(len(sk), kyber.KEM_SK_BYTES)
            ct, sender_key = kyber.CCAKEM_Encaps(pk)
            self.assertEqual(len(ct), kyber.CIPHERTEXT_BYTES)
            self.assertEqual(len(sender_key), kyber.SHARED_KEY_BYTES)
            receiver_key = kyber.CCAKEM_Decaps(ct, sk)
            self.assertEqual(receiver_key, sender_key)

    def test_ccakem_implicit_rejection_on_tampered_ciphertext(self):
        pk, sk = kyber.CCAKEM_KeyGen(d=b"\x11" * 32, z=b"\x22" * 32)
        ct, sender_key = kyber.CCAKEM_Encaps(pk, m=b"\x33" * 32)

        tampered = bytearray(ct)
        tampered[0] ^= 0x01
        tampered = bytes(tampered)

        recomputed, rejected_key = kyber.CCAKEM_DecapsWithCiphertext(tampered, sk)
        self.assertIsNone(recomputed)
        self.assertEqual(len(rejected_key), kyber.SHARED_KEY_BYTES)
        self.assertNotEqual(rejected_key, sender_key)
        expected_rejection = kyber.KDF((b"\x22" * 32) + kyber.H(tampered))
        self.assertEqual(rejected_key, expected_rejection)

    def test_run_full_flow(self):
        res = kyber.run_full_flow("Keep exploring and stay curious!")
        self.assertTrue(res["pke_match"])
        self.assertTrue(res["kem_match"])
        self.assertEqual(res["decrypted"], res["original"])
        self.assertEqual(res["sender_shared_key_hex"], res["receiver_shared_key_hex"])
        self.assertIsNotNone(res["decapsulated_cipher_hex"])

    def test_invalid_lengths_raise_value_error(self):
        pk, sk = kyber.CCAKEM_KeyGen()
        ct, _ = kyber.CCAKEM_Encaps(pk)
        with self.assertRaises(ValueError):
            kyber.CPAPKE_Enc(b"short", b"\x00" * 32, b"\x00" * 32)
        with self.assertRaises(ValueError):
            kyber.CPAPKE_Enc(pk, b"short", b"\x00" * 32)
        with self.assertRaises(ValueError):
            kyber.CPAPKE_Dec(b"short", ct)
        with self.assertRaises(ValueError):
            kyber.CCAKEM_Decaps(b"short", sk)
        with self.assertRaises(ValueError):
            kyber.CCAKEM_Decaps(ct, b"short")


if __name__ == "__main__":
    unittest.main()
