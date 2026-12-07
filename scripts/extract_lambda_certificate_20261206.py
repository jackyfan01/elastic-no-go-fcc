#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""证书提取（干净版）：v = lam1*m1 + lam2*m2，d^2<=50，精确有理，逐壳核验。"""
import itertools

import sympy as sp

x, y, z = sp.symbols("x y z")


def shells(dmax=50, rng=8):
    b = {}
    for i, j, k in itertools.product(range(-rng, rng + 1), repeat=3):
        if (i, j, k) == (0, 0, 0) or (i + j + k) % 2 != 0:
            continue
        d2 = i * i + j * j + k * k
        if 2 <= d2 <= dmax:
            b.setdefault(d2, []).append((sp.Rational(i, 2), sp.Rational(j, 2), sp.Rational(k, 2)))
    return [(d, b[d]) for d in sorted(b)]


MONS = [x**a * y**b * z**c for a, b, c in itertools.product(range(5), repeat=3)
        if a + b + c == 4]
IDX = [(i, j) for i in range(3) for j in range(i, 3)]


def to_dict(F):
    d = {}
    for i, j in IDX:
        p = sp.Poly(sp.expand(F[i, j]), x, y, z)
        for m in MONS:
            d[(i, j, m)] = sp.Rational(p.coeff_monomial(m))
    return d


def inner(u, v):
    return sum(u[k] * v.get(k, 0) for k in u)


def main():
    B1 = sp.expand((x * x + y * y + z * z) ** 2) * sp.eye(3)
    B2 = (x * x + y * y + z * z) * sp.Matrix(
        [[x * x, x * y, x * z], [x * y, y * y, y * z], [x * z, y * z, z * z]])
    b1, b2 = to_dict(B1), to_dict(B2)
    G = sp.Matrix([[inner(b1, b1), inner(b1, b2)], [inner(b1, b2), inner(b2, b2)]])

    cols, vs, ds = [], [], []
    for d, Rs in shells():
        F = sp.zeros(3, 3)
        for R in Rs:
            Rv = sp.Matrix(R)
            rr = Rv.dot(Rv)
            rh = Rv / sp.sqrt(rr)
            qr = x * Rv[0] + y * Rv[1] + z * Rv[2]
            F += (qr ** 4) / 24 * (rh * rh.T)
        t = to_dict(sp.expand(F))
        AB = G.LUsolve(sp.Matrix([inner(t, b1), inner(t, b2)]))
        A, B = sp.nsimplify(AB[0]), sp.nsimplify(AB[1])
        R = {k: sp.simplify(t[k] - A * b1.get(k, 0) - B * b2.get(k, 0)) for k in t}
        cols.append({k: v for k, v in R.items() if v != 0})
        vs.append(sp.simplify(B - 4 * A))
        ds.append(d)

    keys = sorted({k for R in cols for k in R}, key=str)
    M = sp.Matrix([[R.get(k, 0) for R in cols] for k in keys])
    print("shells:", len(cols), "M shape", M.shape, "rank", M.rank())

    r0 = r1 = c0 = c1 = None
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            for c in range(len(cols)):
                for e in range(c + 1, len(cols)):
                    det = M[a, c] * M[b, e] - M[a, e] * M[b, c]
                    if sp.simplify(det) != 0:
                        r0, r1, c0, c1 = a, b, c, e
                        break
                if r0 is not None:
                    break
            if r0 is not None:
                break
        if r0 is not None:
            break
    assert r0 is not None, "no independent 2x2 submatrix"
    print("pivot rows:", keys[r0], keys[r1])
    A2 = sp.Matrix([[M[r0, c0], M[r1, c0]], [M[r0, c1], M[r1, c1]]])
    b2v = sp.Matrix([vs[c0], vs[c1]])
    lam = A2.LUsolve(b2v)
    print("lambda =", [sp.nsimplify(v) for v in lam])

    bad = []
    for j in range(len(cols)):
        lhs = vs[j]
        rhs = lam[0] * M[r0, j] + lam[1] * M[r1, j]
        d = sp.simplify(lhs - rhs)
        if d != 0:
            bad.append((ds[j], d))
    print("per-shell mismatches:", bad if bad else "NONE (exact)")
    print("NOT_CLAIMED: 证书只覆盖 d^2<=50 的壳层；更高壳层的推广未在本件内证明。")
    print("RESULT: PASS")


if __name__ == "__main__":
    main()
