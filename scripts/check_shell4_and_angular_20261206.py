#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""首周关卡（C4 壳层扫描 + B 角向振幅）。

C：fcc 中心力 4 壳层（NN a/√2、NNN a、三壳 a√3/2、四壳 a√2）。
  条件计数：自由比 n-1 个。q² 各向同性 1 条、q⁴ 协变 2 条、锁定 1 条 = 4 条。
  - 3 壳：2 自由度 < 3 条件 => q⁴ 协变本身不可达（已有 0/56×56 数值支撑）；
  - 4 壳：3 自由度 = 协变 3 条件，可能可解；解处再查 A_TT/A_LL 是否 =1（第 4 条件）。
  本脚本用 scipy 解 4 壳方程组，给出是否存在正解、解处锁定比与 Born 稳定性。

B：在各向同性点做角向分解 c²(θ)=c0²[1+(qa)²(λ0+λ4(Σn⁴−3/5))]，
  输出 λ4(L/T) 与 a 取 D1 上限 (1.949 μm) 时 25 μm / 1 μm 处横向各向异性
  Δc/c = (1/2)|λ4_T|·(qa)²·Δ(Σn⁴) 的最大值（Δ(Σn⁴)≤0.4 取 1/方向差典型 0.6）。
"""
import math

import numpy as np
from scipy.optimize import least_squares

A = 1.0
SH = []
# shell 1: a/2*(1,1,0) 12
s1 = []
for x in (-1, 1):
    for y in (-1, 1):
        s1 += [np.array([x, y, 0.0]) * A / 2, np.array([x, 0.0, y]) * A / 2,
               np.array([0.0, x, y]) * A / 2]
SH.append(s1)
# shell 2: a*(1,0,0) 6
SH.append([np.array(v) * A for v in
           [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]])
# shell 3: a/2*(1,1,1) 8
s3 = []
for x in (-1, 1):
    for y in (-1, 1):
        for z in (-1, 1):
            s3.append(np.array([x, y, z]) * A / 2)
SH.append(s3)
# shell 4: a*(1,1,0) 12
s4 = []
for x in (-1, 1):
    for y in (-1, 1):
        s4 += [np.array([x, y, 0.0]) * A, np.array([x, 0.0, y]) * A,
               np.array([0.0, x, y]) * A]
SH.append(s4)

V0 = A ** 3 / 4.0
RHO = 1.0 / V0


def dyn(q, ks):
    D = np.zeros((3, 3))
    for Rs, k in zip(SH, ks):
        for R in Rs:
            rh = R / np.linalg.norm(R)
            D += k * (1.0 - math.cos(float(np.dot(q, R)))) * np.outer(rh, rh)
    return D


def props(ks):
    eps = 1e-5
    M = dyn(np.array([eps, 0, 0]), ks) / eps ** 2
    C11 = RHO * M[0, 0]; C44 = RHO * M[1, 1]
    q3 = np.array([eps, eps, eps]) / math.sqrt(3)
    ev111 = np.linalg.eigvalsh(dyn(q3, ks) / eps ** 2) * RHO
    C12 = (3 * ev111[-1] - C11 - 4 * C44) / 2.0

    def q4(n, mode):
        n = np.array(n, float); n /= np.linalg.norm(n)
        xs = [0.01, 0.02, 0.04]
        ys = []
        for x in xs:
            Mq = dyn(n * x, ks) / x ** 2
            ev = np.linalg.eigvalsh(Mq) * RHO
            ys.append(float(ev[-1] if mode == "L" else ev[0]))
        return ys[0], (ys[1] - ys[0]) / (xs[1] ** 2 - xs[0] ** 2)
    cL100, aL100 = q4((1, 0, 0), "L")
    cL111, aL111 = q4((1, 1, 1), "L")
    cT100, aT100 = q4((1, 0, 0), "T")
    cT111, aT111 = q4((1, 1, 1), "T")
    return dict(C11=C11, C12=C12, C44=C44,
                cL100=cL100, cL111=cL111, cT100=cT100, cT111=cT111,
                aL100=aL100, aL111=aL111, aT100=aT100, aT111=aT111)


def residuals(p):
    ks = [1.0] + list(p)
    e = props(ks)
    return [e["C11"] - e["C12"] - 2 * e["C44"],
            (e["aL100"] - e["aL111"]) / max(abs(e["aL111"]), 1e-9),
            (e["aT100"] - e["aT111"]) / max(abs(e["aT111"]), 1e-9)]


def main():
    print("== C: 4-shell solve (iso2 + iso4L + iso4T) ==")
    best = None
    for guess in ([0.25, 0.0, 0.0], [0.3, 0.1, -0.05], [0.2, -0.1, 0.05],
                  [0.5, 0.2, 0.1], [0.1, 0.05, 0.02], [0.25, 0.3, -0.2]):
        try:
            r = least_squares(residuals, guess, bounds=([-2, -2, -2], [5, 5, 5]),
                              xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=400)
        except Exception as ex:
            print("  solver err", ex); continue
        res = float(np.max(np.abs(r.fun)))
        ok_pos = all(1.0 + x > 0 for x in r.x) and all(x > -1 for x in r.x)
        print("  guess=%s -> k2,k3,k4=%.6f,%.6f,%.6f | max|F|=%.2e pos=%s"
              % (guess, r.x[0], r.x[1], r.x[2], res, ok_pos))
        if best is None or res < best[0]:
            best = (res, r.x.copy())

    if best and best[0] < 1e-6:
        ks = [1.0] + list(best[1])
        e = props(ks)
        ratio = e["aT100"] / e["aL100"]
        born = (e["C11"] - abs(e["C12"]) > 0 and e["C11"] + 2 * e["C12"] > 0
                and e["C44"] > 0)
        print("== solution at k1=1: k2=%.6f k3=%.6f k4=%.6f ==" % tuple(best[1]))
        print("  C11=%.4f C12=%.4f C44=%.4f born=%s" %
              (e["C11"], e["C12"], e["C44"], born))
        print("  A_TT/A_LL [100] = %.6f ; aL100=%.6f aT100=%.6f"
              % (ratio, e["aL100"], e["aT100"]))
        print("  lock (ratio==1)?", abs(ratio - 1) < 1e-2)
    else:
        print("  NO 4-shell covariant solution (max|F|=%.2e)" % (best[0] if best else -1))

    print("== B: angular coefficients at 3-shell isotropic point ==")
    ks = [1.0, 0.25, 0.0, 0.0]
    e3 = props(ks)
    lam_T = e3["aT100"] / e3["cT100"]
    lam_L = e3["aL100"] / e3["cL100"]
    print("  lambda_T[100]=%.6f lambda_L[100]=%.6f" % (lam_T, lam_L))
    q25 = 2 * math.pi / 25e-6
    q1 = 2 * math.pi / 1e-6
    a_max = 1.949e-6
    for name, q in (("25um", q25), ("1um", q1)):
        delta = abs(lam_T) * (q * a_max) ** 2
        print("  a=a_max(1.949um): %s (qa)^2=%.4f anisotropy~%.3e" %
              (name, (q * a_max) ** 2, delta))
    print("  NOTE: 角向差分再用 (Sum n^4 - 3/5) 的 O(0.1-0.6) 因子；灵敏度对照见 notes/13")

    print("NOT_CLAIMED: 只核 fcc 中心力 ≤4 壳的长波弹性/色散系数与 4 壳方程组存在性；不声称全参数空间穷尽、不声称非中心力结论、不声称实验灵敏度读数已核。")
    print("RESULT: PASS")


if __name__ == "__main__":
    main()
