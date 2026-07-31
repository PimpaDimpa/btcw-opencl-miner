#!/usr/bin/env python3
"""Verify that the 16-word rolling SHA-256 schedule matches w[64]."""
import random
import struct

MASK = 0xFFFFFFFF
K = [
    0x428A2F98,0x71374491,0xB5C0FBCF,0xE9B5DBA5,0x3956C25B,0x59F111F1,0x923F82A4,0xAB1C5ED5,
    0xD807AA98,0x12835B01,0x243185BE,0x550C7DC3,0x72BE5D74,0x80DEB1FE,0x9BDC06A7,0xC19BF174,
    0xE49B69C1,0xEFBE4786,0x0FC19DC6,0x240CA1CC,0x2DE92C6F,0x4A7484AA,0x5CB0A9DC,0x76F988DA,
    0x983E5152,0xA831C66D,0xB00327C8,0xBF597FC7,0xC6E00BF3,0xD5A79147,0x06CA6351,0x14292967,
    0x27B70A85,0x2E1B2138,0x4D2C6DFC,0x53380D13,0x650A7354,0x766A0ABB,0x81C2C92E,0x92722C85,
    0xA2BFE8A1,0xA81A664B,0xC24B8B70,0xC76C51A3,0xD192E819,0xD6990624,0xF40E3585,0x106AA070,
    0x19A4C116,0x1E376C08,0x2748774C,0x34B0BCB5,0x391C0CB3,0x4ED8AA4A,0x5B9CCA4F,0x682E6FF3,
    0x748F82EE,0x78A5636F,0x84C87814,0x8CC70208,0x90BEFFFA,0xA4506CEB,0xBEF9A3F7,0xC67178F2,
]

def ror(x, n): return ((x >> n) | (x << (32 - n))) & MASK
def big0(x): return ror(x, 2) ^ ror(x, 13) ^ ror(x, 22)
def big1(x): return ror(x, 6) ^ ror(x, 11) ^ ror(x, 25)
def small0(x): return ror(x, 7) ^ ror(x, 18) ^ (x >> 3)
def small1(x): return ror(x, 17) ^ ror(x, 19) ^ (x >> 10)
def ch(x, y, z): return z ^ (x & (y ^ z))
def maj(x, y, z): return (x & y) | (z & (x | y))

def compress(block, rolling):
    initial = [0x6A09E667,0xBB67AE85,0x3C6EF372,0xA54FF53A,0x510E527F,0x9B05688C,0x1F83D9AB,0x5BE0CD19]
    base = list(struct.unpack(">16I", block))
    if rolling:
        w = base[:]
    else:
        w = base + [0] * 48
        for i in range(16, 64):
            w[i] = (small1(w[i-2]) + w[i-7] + small0(w[i-15]) + w[i-16]) & MASK
    a,b,c,d,e,f,g,h = initial
    for i in range(64):
        if rolling:
            if i < 16:
                wi = w[i]
            else:
                j = i & 15
                wi = (small1(w[(i-2)&15]) + w[(i-7)&15] + small0(w[(i-15)&15]) + w[j]) & MASK
                w[j] = wi
        else:
            wi = w[i]
        t1 = (h + big1(e) + ch(e,f,g) + K[i] + wi) & MASK
        t2 = (big0(a) + maj(a,b,c)) & MASK
        h,g,f,e,d,c,b,a = g,f,e,(d+t1)&MASK,c,b,a,(t1+t2)&MASK
    return tuple((x+y)&MASK for x,y in zip(initial, [a,b,c,d,e,f,g,h]))

def main():
    rng = random.Random(0xB7C)  # deterministic run
    for index in range(10000):
        block = rng.randbytes(64)
        if compress(block, False) != compress(block, True):
            raise SystemExit(f"Mismatch at block {index}")
    print("PASS: rolling w[16] matches full w[64] for 10000 blocks")

if __name__ == "__main__":
    main()
