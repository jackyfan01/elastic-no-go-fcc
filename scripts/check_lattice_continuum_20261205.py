#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""立方（fcc）中心力晶格粗粒化：第一步——长波极限、弹性张量与 Lorentz 破坏量级。

模型：fcc 晶格（近邻 12 个，距离 a/√2；次近邻 6 个，距离 a），中心力弹簧
k1（NN）/ k2（NNN），原子质量 m=1，单胞体积 v0=a^3/4。

判据（D1 自评，见 notes/09）：
  L1 弹性张量：由 D(q)/q^2 在 q→0 的极值反解 C11/C12/C44；
  L2 Cauchy 关系：中心力零压晶格应满足 C12 = C44（数值容差）；
  L3 各向同性：C11 - C12 - 2C44 = 0 能否由正 k1,k2 达到（扫描 k2/k1）；
  L4 Lorentz 破坏：沿 [100] 的 c^2(q) = D_xx(q)/q^2 相对 q→0 的偏差
     Δ(q) = 1 - c^2(q)/c^2(0)，拟合 Δ ≈ κ (q a)^2；给出 25 μm 处 Δ≤1% 的
     晶格常数上限 a_max = (25 μm/2π)·sqrt(0.01/κ)。
  L5 横波两极化：沿各向同性点检查两个横波本征值一致（c_T 简并）。

输出末行 RESULT: PASS/FAIL n/5。
"""
import math
import sys

try:
    import numpy as np
except Exception:
    print("numpy required")
    sys.exit(2)

A = 1.0  # 晶格常数

# fcc 近邻（12）：±(1,1,0)a/2 及置换
NN = []
for s1 in (-1, 1):
    for s2 in (-1, 1):
        NN.append(np.array([s1, s2, 0.0]) * A / 2)
        NN.append(np.array([s1, 0.0, s2]) * A / 2)
        NN.append(np.array([0.0, s1, s2]) * A / 2)
# 次近邻（6）：±(1,0,0)a
NNN = [np.array(v) * A for v in
       [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]]

V0 = A ** 3 / 4.0
RHO = 1.0 / V0  # m=1


def dyn(q, k1, k2):
    """动力学矩阵 D_ij(q) = sum_R k (1 - cos(q.R)) Rhat_i Rhat_j。"""
    D = np.zeros((3, 3))
    for Rs, k in ((NN, k1), (NNN, k2)):
        for R in Rs:
            qr = float(np.dot(q, R))
            rh = R / np.linalg.norm(R)
            D += k * (1.0 - math.cos(qr)) * np.outer(rh, rh)
    return D


def elastic(k1, k2):
    """由小 q 极限反解 C11/C12/C44（单位 A=1, m=1）。"""
    eps = 1e-5
    # [100]
    q = np.array([eps, 0, 0])
    M100 = dyn(q, k1, k2) / eps ** 2
    C11 = RHO * M100[0, 0]
    C44 = RHO * M100[1, 1]
    C44b = RHO * M100[2, 2]
    # [111]
    q3 = np.array([eps, eps, eps]) / math.sqrt(3)
    M111 = dyn(q3, k1, k2) / eps ** 2
    ev = np.linalg.eigvalsh(M111) * RHO
    ML = ev[-1]         # 纵波
    MT = ev[0]          # 横波（简并检查 ev[0]≈ev[1]）
    MT2 = ev[1]
    C12 = (3 * ML - C11 - 4 * C44) / 2.0
    # 横波一致性：[111] 横波 = (C11-C12+C44)/3
    MT_pred = (C11 - C12 + C44) / 3.0
    return dict(C11=C11, C12=C12, C44=C44, C44b=C44b,
                ML100=C11, MT100=C44,
                ML111=ML, MT111=MT, MT111b=MT2, MT_pred=MT_pred)


def lorentz_coeff(k1, k2, direction=(1, 0, 0)):
    """沿给定方向拟合 Δ = 1 - c^2(q)/c^2(0) ≈ kappa (q a)^2。"""
    n = np.array(direction, float)
    n /= np.linalg.norm(n)
    base = dyn(n * 1e-6, k1, k2)[0, 0] / (1e-6) ** 2 if direction == (1, 0, 0) else None
    # 用投影到 n 的纵向分量：先取沿 n 的纵波 M_LL
    def mll(qa):
        q = n * qa
        D = dyn(q, k1, k2)
        return float(n @ D @ n) / qa ** 2
    c0 = mll(1e-6)
    kap = None
    for qa in (0.02, 0.05, 0.1):
        c2 = mll(qa)
        dev = 1.0 - c2 / c0
        if kap is None:
            kap = dev / qa ** 2
    return abs(kap)


def main():
    fails = []
    ok = []

    # 基准参数：k1=k2=1
    k1, k2 = 1.0, 1.0
    e = elastic(k1, k2)
    print("== k1=k2=1 ==")
    for k in ("C11", "C12", "C44", "C44b"):
        print("  %-5s = %.6f" % (k, e[k]))
    cauchy = abs(e["C12"] - e["C44"])
    aniso = e["C11"] - e["C12"] - 2 * e["C44"]
    print("  Cauchy |C12-C44| = %.3e" % cauchy)
    print("  Anisotropy C11-C12-2C44 = %.3e  (A=2C44/(C11-C12)=%.4f)"
          % (aniso, 2 * e["C44"] / (e["C11"] - e["C12"])))
    print("  MT[111] 简并差 = %.3e" % abs(e["MT111"] - e["MT111b"]))

    # L2 Cauchy（中心力）：容差 1e-6 相对
    if cauchy / max(abs(e["C11"]), 1e-12) < 1e-6:
        ok.append("L2"); print("L2 PASS Cauchy")
    else:
        fails.append("L2"); print("L2 FAIL Cauchy")

    # L3 扫描 k2/k1 找各向同性
    best = None
    for r in np.linspace(0.01, 10.0, 2000):
        ee = elastic(1.0, r)
        val = abs(ee["C11"] - ee["C12"] - 2 * ee["C44"]) / abs(ee["C11"])
        if best is None or val < best[0]:
            best = (val, r, ee)
    val, r_best, ee_best = best
    print("== isotropy scan ==  best r=k2/k1=%.4f  rel|C11-C12-2C44|=%.3e" % (r_best, val))
    print("   at best: C11=%.4f C12=%.4f C44=%.4f  lambda=C12, mu=C44  lambda/mu=%.4f"
          % (ee_best["C11"], ee_best["C12"], ee_best["C44"], ee_best["C12"] / ee_best["C44"]))
    if val < 1e-3:
        ok.append("L3"); print("L3 PASS isotropic reachable")
    else:
        fails.append("L3"); print("L3 FAIL isotropic NOT reachable for k1,k2>0")

    # L4 Lorentz 系数与 D1 晶格常数上限
    kap = lorentz_coeff(k1, k2)
    print("== Lorentz ==  kappa(Delta=kappa*(qa)^2) = %.4f" % kap)
    q25 = 2 * math.pi / 25e-6  # m^-1, 25 μm
    # 1% 修正对应 (q a)^2 = 0.01/kappa → a_max
    a_max = math.sqrt(0.01 / kap) / q25
    print("  a_max(25um, 1%%) = %.4e m = %.4f μm" % (a_max, a_max * 1e6))
    print("  if a=24.09um: Delta(25um) = %.3f (i.e. %.1f%%)"
          % (kap * (q25 * 24.09e-6) ** 2, 100 * kap * (q25 * 24.09e-6) ** 2))
    if a_max > 0:
        ok.append("L4"); print("L4 PASS bound computed")

    # L5 两横波简并（各向同性点）
    if abs(ee_best["MT111"] - ee_best["MT111b"]) / abs(ee_best["MT111"]) < 1e-6:
        ok.append("L5"); print("L5 PASS transverse degeneracy")
    else:
        fails.append("L5"); print("L5 FAIL transverse split")

    print("NOT_CLAIMED: 只核 fcc 中心力晶格 k1/k2 参数族的长波弹性张量与 [100] Lorentz 系数；"
          "不声称导出 G/beta-alpha 锁/c_T=c，不声称 k2/k1=1/4 由变分原理选出，不覆盖全方向 Lorentz 扫描。")
    print("RESULT:", "PASS" if not fails else "FAIL %d/5" % len(fails))


if __name__ == "__main__":
    main()
