#!/usr/bin/env python3
"""Verify Stage 2B direct DER hashing against the legacy byte-buffer path."""
import hashlib
import os
import random


def der_int(v: bytes) -> bytes:
    v = v.lstrip(b"\x00") or b"\x00"
    if v[0] & 0x80:
        v = b"\x00" + v
    return b"\x02" + bytes([len(v)]) + v


def legacy(nonce: int, r: bytes, s: bytes) -> bytes:
    body = der_int(r) + der_int(s)
    sig = b"\x30" + bytes([len(body)]) + body
    preimage = nonce.to_bytes(8, "little") + bytes([len(sig)]) + sig
    return hashlib.sha256(hashlib.sha256(preimage).digest()).digest()


def direct(nonce: int, r: bytes, s: bytes) -> bytes:
    # Mirrors double_sha256_nonce_der_scalars without allocating a DER signature.
    h = hashlib.sha256()
    h.update(nonce.to_bytes(8, "little"))

    ri = r.lstrip(b"\x00") or b"\x00"
    si = s.lstrip(b"\x00") or b"\x00"
    if ri[0] & 0x80:
        ri = b"\x00" + ri
    if si[0] & 0x80:
        si = b"\x00" + si
    sig_len = 6 + len(ri) + len(si)

    h.update(bytes([sig_len, 0x30, sig_len - 2, 0x02, len(ri)]))
    h.update(ri)
    h.update(bytes([0x02, len(si)]))
    h.update(si)
    return hashlib.sha256(h.digest()).digest()


def main() -> None:
    rng = random.Random(0xB7C02B)
    cases = []
    # Edge cases: leading zeros and sign padding.
    for first_r in (0x00, 0x01, 0x7F, 0x80, 0xFF):
        for first_s in (0x00, 0x01, 0x7F, 0x80, 0xFF):
            r = bytes([first_r]) + os.urandom(31)
            s = bytes([first_s]) + os.urandom(31)
            cases.append((rng.getrandbits(64), r, s))
    for _ in range(10000):
        r = rng.getrandbits(256).to_bytes(32, "big")
        s = rng.getrandbits(256).to_bytes(32, "big")
        if int.from_bytes(r, "big") == 0:
            r = (1).to_bytes(32, "big")
        if int.from_bytes(s, "big") == 0:
            s = (1).to_bytes(32, "big")
        cases.append((rng.getrandbits(64), r, s))

    for idx, (nonce, r, s) in enumerate(cases):
        a = legacy(nonce, r, s)
        b = direct(nonce, r, s)
        if a != b:
            raise SystemExit(f"FAIL at case {idx}: {a.hex()} != {b.hex()}")
    print(f"PASS: Stage 2B direct DER hash matches legacy path for {len(cases)} cases")


if __name__ == "__main__":
    main()
