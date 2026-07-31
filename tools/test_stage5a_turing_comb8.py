#!/usr/bin/env python3
"""Verify that Stage 5A mode 9 produces the exact mode-8 comb row indexes."""
import random

MASK64 = (1 << 64) - 1
MASK32 = (1 << 32) - 1


def reference_indexes(k: int) -> list[int]:
    limbs = [(k >> (64 * i)) & MASK64 for i in range(4)]
    out = []
    for row in range(31, -1, -1):
        s0, s1, s2, s3 = (x >> row for x in limbs)
        index = (
            ((s0      ) & 1)
            | (((s0 >> 32) & 1) << 1)
            | ((s1 & 1) << 2)
            | (((s1 >> 32) & 1) << 3)
            | ((s2 & 1) << 4)
            | (((s2 >> 32) & 1) << 5)
            | ((s3 & 1) << 6)
            | (((s3 >> 32) & 1) << 7)
        )
        out.append(index)
    return out


def turing_indexes(k: int) -> list[int]:
    limbs = [(k >> (64 * i)) & MASK64 for i in range(4)]
    b = []
    for limb in limbs:
        b.extend([limb & MASK32, (limb >> 32) & MASK32])
    out = []
    for _row in range(31, -1, -1):
        index = 0
        for bit, value in enumerate(b):
            index |= ((value >> 31) & 1) << bit
        out.append(index)
        b = [((value << 1) & MASK32) for value in b]
    return out


def main() -> None:
    vectors = [
        0,
        1,
        2,
        (1 << 255),
        (1 << 256) - 1,
        int('AAAAAAAAAAAAAAAA5555555555555555FFFFFFFF00000000123456789ABCDEF0', 16),
    ]
    rng = random.Random(0x50_4858)
    vectors.extend(rng.getrandbits(256) for _ in range(100_000))

    for i, scalar in enumerate(vectors):
        ref = reference_indexes(scalar)
        got = turing_indexes(scalar)
        if ref != got:
            raise SystemExit(f'FAIL vector {i}: scalar={scalar:064x}\nref={ref}\ngot={got}')

    print(f'PASS: Stage5A Turing comb8 row indexes, {len(vectors)} scalars')


if __name__ == '__main__':
    main()
