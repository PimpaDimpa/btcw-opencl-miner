#!/usr/bin/env python3
import random

P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
G = (
    0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
    0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8,
)


def inv(x):
    return pow(x, P - 2, P)


def add(a, b):
    if a is None:
        return b
    if b is None:
        return a
    x1, y1 = a
    x2, y2 = b
    if x1 == x2:
        if (y1 + y2) % P == 0:
            return None
        m = (3 * x1 * x1) * inv(2 * y1 % P) % P
    else:
        m = (y2 - y1) * inv((x2 - x1) % P) % P
    x3 = (m * m - x1 - x2) % P
    return x3, (m * (x1 - x3) - y1) % P


def mul(k, p=G):
    r = None
    while k:
        if k & 1:
            r = add(r, p)
        p = add(p, p)
        k >>= 1
    return r


def build_comb8():
    columns = [mul(1 << (32 * j)) for j in range(8)]
    table = [None] * 256
    for index in range(1, 256):
        r = None
        for col in range(8):
            if (index >> col) & 1:
                r = add(r, columns[col])
        table[index] = r
    return table


def comb8_mul(k, table):
    r = None
    for row in range(31, -1, -1):
        r = add(r, r)
        index = 0
        for col in range(8):
            index |= ((k >> (row + 32 * col)) & 1) << col
        if index:
            r = add(r, table[index])
    return r


def main():
    table = build_comb8()
    fixed = [
        0, 1, 2, 3, 15, 16, 255, 256,
        (1 << 31), (1 << 32), (1 << 63), (1 << 64),
        (1 << 127), (1 << 128), (1 << 255), N - 1,
    ]
    cases = fixed + [random.randrange(0, N) for _ in range(500)]
    for i, k in enumerate(cases):
        got = comb8_mul(k, table)
        expected = mul(k)
        assert got == expected, f'mismatch case {i}, k={k:x}'
    print(f'PASS: comb8 matches secp256k1 scalar multiplication for {len(cases)} scalars')
    print('comb8 table: 256 affine entries = 16 KiB')
    print('hot path: 32 rows, 32 doublings, average 31.875 mixed additions')


if __name__ == '__main__':
    main()
