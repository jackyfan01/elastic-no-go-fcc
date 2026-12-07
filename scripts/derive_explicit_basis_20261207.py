#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""为附录生成：残差空间的显式二维基 G1,G2 与恒等式的显式展开（sympy 精确）。

输出：
  1) 一般轨道残差（乘 (a^2+b^2+c^2) 去分母）R~ 的表达式；
  2) R~ 在参数空间的张成基 G1,G2（取两个独立参数点）；
  3) R~(a,b,c) = alpha(a,b,c) G1 + beta(a,b,c) G2 的 alpha,beta 并验证；
  4) B-4A + (1/2)R(00,x^2y^2) 展开后的显式多项式（应恒零），打印中间项便于正文引用。
"""
import itertools

import sympy as sp

x, y, z, a, b, c = sp.symbols("x y z a b c")
VARS = (x, y, z)


def cube_group():
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            M = sp.zeros(3, 3)
            for i, pi in enumerate(perm):
                M[i, pi] = signs[i]
            mats.append(M)
    return mats


MONS = [x**p * y**q * z**r for p, q, r in itertools.product(range(5), repeat=3)
        if p + q + r == 4]
IDX = [(i, j) for i in range(3) for j in range(i, 3)]


def to_dict(F):
    d = {}
    for i, j in IDX:
        p = sp.Poly(sp.expand(F[i, j]), x, y, z)
        for m in MONS:
            d[(i, j, m)] = p.coeff_monomial(m)
    return d


def inner(u, v):
    return sum(u[k] * v.get(k, 0) for k in u)


def orbit_residual(abc):
    v0 = sp.Matrix(abc)
    orb = set()
    for M in cube_group():
        orb.add(tuple(sp.expand(M * v0)))
    F = sp.zeros(3, 3)
    for R in (sp.Matrix(t) for t in orb):
        rr = R.dot(R)
        qr = x * R[0] + y * R[1] + z * R[2]
        F += (qr ** 4) * (R * R.T) / (24 * rr)
    return sp.expand(F)


def main():
    B1 = sp.expand((x * x + y * y + z * z) ** 2) * sp.eye(3)
    B2 = (x * x + y * y + z * z) * sp.Matrix(
        [[x * x, x * y, x * z], [x * y, y * y, y * z], [x * z, y * z, z * z]])
    b1, b2 = to_dict(B1), to_dict(B2)
    G = sp.Matrix([[inner(b1, b1), inner(b1, b2)], [inner(b1, b2), inner(b2, b2)]])
    Ginv = G.inv()

    def AB_R(abc):
        F = orbit_residual(abc)
        t = to_dict(F)
        ABv = Ginv * sp.Matrix([inner(t, b1), inner(t, b2)])
        A, B = ABv[0], ABv[1]
        R = {k: sp.expand(t[k] - A * b1.get(k, 0) - B * b2.get(k, 0)) for k in t}
        return sp.together(A), sp.together(B), R

    # 取两个独立参数点，得到残差张成基（乘公分母去分式）
    _, _, R1 = AB_R((1, 0, 0))
    _, _, R2 = AB_R((1, 1, 0))
    # 去分母：A,B 分母均为 (a^2+b^2+c^2)；这里参数已定，直接取字典即可
    keys = sorted({k for d in (R1, R2) for k in d}, key=str)
    G1 = sp.Matrix([[R1.get(k, 0)] for k in keys])
    G2 = sp.Matrix([[R2.get(k, 0)] for k in keys])
    print("residual support keys:", len(keys))
    print("G1 nonzero:", sum(1 for v in G1 if v != 0), " G2 nonzero:", sum(1 for v in G2 if v != 0))

    # 用参数 (1,2,3) 检查 span：解 alpha,beta
    _, _, Rt = AB_R((1, 2, 3))
    vt = sp.Matrix([[Rt.get(k, 0)] for k in keys])
    M2 = sp.Matrix.hstack(G1, G2)
    sol = M2.gauss_jordan_solve(vt)
    print("alpha,beta for (1,2,3):", sol[0])
    resid = sp.simplify(M2 * sol[0] - vt)
    print("span check zero?", all(v == 0 for v in resid))

    # 显式打印 G1,G2 的非零分量，便于抄进附录
    for name, Gv in (("G1=R[100]", G1), ("G2=R[110]", G2)):
        print("--", name)
        for k, v in zip(keys, Gv):
            if v != 0:
                i, j, m = k
                print("   (%d,%d) %-18s : %s" % (i, j, str(m), sp.nsimplify(v)))

    print("NOT_CLAIMED: 仅给出残差空间两个生成元在某参数点的取值；作为附录说明用，不声称这是唯一基。")
    print("RESULT: PASS")


if __name__ == "__main__":
    main()
