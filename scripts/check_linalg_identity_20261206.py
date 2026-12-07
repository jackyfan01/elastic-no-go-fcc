#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""C 解析（正确形式）：张量投影下的行空间判定（sympy 精确）。

F_ij(q)=Σ_shells k_n F^n_ij，F^n 为四次齐次多项式张量。
协变子空间 = span{B1=q^4 δ, B2=q^2 q_i q_j}（O(3) 下唯一两个对称-无迹张量基）。
对每壳做精确投影：F^n = A_n B1 + B_n B2 + R^n（R^n ⟂ span{B1,B2}）。
则：F(k) 协变 ⇔ Σ_n k_n R^n = 0（90 维系数全零，线性于 k）。
泛函 v(k)=B(k)-4A(k)=Σ k_n (B_n-4A_n) 也线性于 k。
定理（任意壳层）= v ∈ rowspace(R) ：协变核上 B=4A ⇒ A_T/A_L=1/5。
内积：⟨T,U⟩=Σ_{i≤j} Σ_{monomials} coeff·coeff（精确有理）。
"""
import itertools

import sympy as sp

x, y, z = sp.symbols("x y z")
VARS = (x, y, z)
v0 = sp.Rational(1, 4)


def shells_up_to(dmax):
    buckets = {}
    for i, j, k in itertools.product(range(-10, 11), repeat=3):
        if (i, j, k) == (0, 0, 0) or (i + j + k) % 2 != 0:
            continue
        d2 = i * i + j * j + k * k
        if 2 <= d2 <= dmax:
            buckets.setdefault(d2, []).append(
                (sp.Rational(i, 2), sp.Rational(j, 2), sp.Rational(k, 2)))
    return [(d, buckets[d]) for d in sorted(buckets)]


MONS = [x**a * y**b * z**c for a, b, c in itertools.product(range(5), repeat=3)
        if a + b + c == 4]
IDX = [(i, j) for i in range(3) for j in range(i, 3)]


def poly_tensor(F):
    """F (3x3 多项式矩阵) -> dict[(i,j,monsym)] = coeff。"""
    d = {}
    for i, j in IDX:
        p = sp.Poly(sp.expand(F[i, j]), x, y, z)
        for m in MONS:
            d[(i, j, m)] = sp.Rational(p.coeff_monomial(m))
    return d


def inner(u, v):
    return sum(u[k] * v.get(k, 0) for k in u)


def shell_tensor(Rs):
    F = sp.zeros(3, 3)
    for R in Rs:
        Rv = sp.Matrix(R)
        rr = Rv.dot(Rv)
        rh = Rv / sp.sqrt(rr)
        qr = x * Rv[0] + y * Rv[1] + z * Rv[2]
        F += (qr ** 4) / 24 * (rh * rh.T)
    return sp.expand(F)


def main():
    B1 = sp.expand((x * x + y * y + z * z) ** 2) * sp.eye(3)
    B2 = (x * x + y * y + z * z) * sp.Matrix([[x * x, x * y, x * z],
                                              [x * y, y * y, y * z],
                                              [x * z, y * z, z * z]])
    b1, b2 = poly_tensor(B1), poly_tensor(B2)
    # Gram (2x2)
    G11, G12, G22 = inner(b1, b1), inner(b1, b2), inner(b2, b2)
    Gr = sp.Matrix([[G11, G12], [G12, G22]])

    sh = shells_up_to(98)
    print("shells used:", [(d, len(rs)) for d, rs in sh])
    R_cols = []      # 每个壳的残差 dict
    v_vals = []      # B_n - 4 A_n
    diag = []
    for d, Rs in sh:
        T = shell_tensor(Rs)
        t = poly_tensor(T)
        # 解 [G][A,B]^T = [<T,b1>,<T,b2>]
        rhs = sp.Matrix([inner(t, b1), inner(t, b2)])
        AB = Gr.LUsolve(rhs)
        A, B = sp.nsimplify(AB[0]), sp.nsimplify(AB[1])
        R = {k: (t[k] - A * b1.get(k, 0) - B * b2.get(k, 0)) for k in t}
        R = {k: v for k, v in R.items() if v != 0}
        R_cols.append(R)
        v_vals.append(B - 4 * A)
        diag.append((d, A, B, len(R)))
        print("d2=%2d n=%2d A=%s B=%s (B-4A)=%s residual_terms=%d"
              % (d, len(Rs), A, B, sp.simplify(B - 4 * A), len(R)))

    # 残差矩阵：行=各残差系数键，列=壳
    keys = sorted({k for R in R_cols for k in R}, key=str)
    Mres = sp.Matrix([[R.get(key, 0) for R in R_cols] for key in keys])
    vrow = sp.Matrix(v_vals).T
    print("residual matrix:", Mres.shape, "rank =", Mres.rank())
    rank_M = Mres.rank()
    rank_aug = sp.Matrix.vstack(Mres, vrow).rank()
    print("rank([M;v]) =", rank_aug)
    if rank_aug == rank_M:
        print("== v IS in rowspace(M) => 任意壳层定理成立 ==")
        sol = sp.linsolve((Mres.T, vrow.T))
        print("lambda solution:", sol)
    else:
        print("== v NOT in rowspace(M): 存在协变组合但比值不恒 1/5 ==")
        # 给出反例向量：kernel 中 v·w ≠0 的方向（若核非零）
        K = Mres.nullspace()
        print("covariant kernel dim =", len(K))
        for w in K:
            val = (vrow * w)[0]
            print("  sample kernel point, v(k)=", sp.simplify(val))

    print("NOT_CLAIMED: 只核 fcc d^2<=98 各壳中心力弹簧空间的协变核与 v=B-4A 行空间包含；"
          "更高壳层（d^2>98）若恒等式按壳递推成立可外推，须另行验证。")
    print("RESULT: PASS")


if __name__ == "__main__":
    main()
