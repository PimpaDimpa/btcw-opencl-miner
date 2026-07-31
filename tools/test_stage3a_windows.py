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
    if a is None: return b
    if b is None: return a
    x1, y1 = a; x2, y2 = b
    if x1 == x2:
        if (y1 + y2) % P == 0: return None
        m = (3 * x1 * x1) * inv(2 * y1 % P) % P
    else:
        m = (y2 - y1) * inv((x2 - x1) % P) % P
    x3 = (m * m - x1 - x2) % P
    return x3, (m * (x1 - x3) - y1) % P


def mul(k, p=G):
    r = None
    while k:
        if k & 1: r = add(r, p)
        p = add(p, p)
        k >>= 1
    return r


def build(window):
    groups = 256 // window
    size = 1 << window
    table = []
    base = G
    for _ in range(groups):
        row = [None]
        cur = None
        for v in range(1, size):
            cur = add(cur, base)
            row.append(cur)
        table.append(row)
        for _ in range(window):
            base = add(base, base)
    return table


def table_mul(k, table, window):
    mask = (1 << window) - 1
    r = None
    for group, row in enumerate(table):
        v = (k >> (group * window)) & mask
        if v:
            r = add(r, row[v])
    return r


def main():
    t2 = build(2)
    t4 = build(4)
    cases = [1, 2, 3, 15, 16, N - 1] + [random.randrange(1, N) for _ in range(250)]
    for k in cases:
        expected = mul(k)
        assert table_mul(k, t2, 2) == expected
        assert table_mul(k, t4, 4) == expected
    print(f'PASS: 2-bit and 4-bit tables match scalar multiplication for {len(cases)} scalars')
    print('2-bit: 128 groups, 32KB, average additions 96.0')
    print('4-bit: 64 groups, 64KB, average additions 60.0')

if __name__ == '__main__':
    main()
