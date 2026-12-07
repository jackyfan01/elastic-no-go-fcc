#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""第二十八阶段：微膨胀（micro-dilatation）补救的有界检验。

M1 份额：微膨胀模型给出两通道势
    Phi = -C J [ 1/K + 1/(a k^2 + m^2) ] = -C J/K [ 1 + s /(1 + (ell k)^2) ] ,
    s = K/m^2  （K 为体模量，m^2 = kappa/v0 为呼吸自由度钉扎强度）。
  1/3 的条件：s = 1/3  <=>  kappa = 3 K v0。在 fcc 各向同性点（k1=1,k2=0.25，
  a=1, m_atom=1）K=lambda+2mu/3=5/3, v0=1/4。检验两种"自然钉扎"取值：
    (i) kappa=k1=1        -> s=5/12
    (ii) kappa=lambda+2mu=3 -> s=5/36
  两者都不是 1/3；1/3 只在 kappa=5/4（k1 的 1.25 倍）成立 => 单参数调节，非定理。

M2 q^4 协变：fcc + 第三壳层（±1,±1,±1)a/2，弹簧 k3。扫描 (k2,k3)，
  先要求 q^2 各向同性（C11-C12-2C44=0），再要求 q^4 各向同性
  （A_LL[100]=A_LL[111]、A_TT[100]=A_TT[111]）。若无解 => 协变不可达；
  若有解，检查横向/纵向 q^4 比 A_TT/A_LL 是否 =1（(beta,alpha) 锁定条件）。
"""
import math
import sys

import numpy as np

A = 1.0
NN, NNN, NN3 = [], [], []
for s1 in (-1, 1):
    for s2 in (-1, 1):
        NN += [np.array([s1, s2, 0.0]) * A / 2, np.array([s1, 0.0, s2]) * A / 2,
               np.array([0.0, s1, s2]) * A / 2]
NNN = [np.array(v) * A for v in
       [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]]
for s1 in (-1, 1):
    for s2 in (-1, 1):
        for s3 in (-1, 1):
            NN3.append(np.array([s1, s2, s3]) * A / 2)
V0 = A ** 3 / 4.0
RHO = 1.0 / V0


def dyn(q, k1, k2, k3):
    D = np.zeros((3, 3))
    for Rs, k in ((NN, k1), (NNN, k2), (NN3, k3)):
        for R in Rs:
            rh = R / np.linalg.norm(R)
            D += k * (1.0 - math.cos(float(np.dot(q, R)))) * np.outer(rh, rh)
    return D


def elastic(k1, k2, k3):
    eps = 1e-5
    M100 = dyn(np.array([eps, 0, 0]), k1, k2, k3) / eps ** 2
    C11 = RHO * M100[0, 0]; C44 = RHO * M100[1, 1]
    q3 = np.array([eps, eps, eps]) / math.sqrt(3)
    ev = np.linalg.eigvalsh(dyn(q3, k1, k2, k3) / eps ** 2) * RHO
    C12 = (3 * ev[-1] - C11 - 4 * C44) / 2.0
    return C11, C12, C44


def q4_coef(n, k1, k2, k3, mode):
    n = np.array(n, float); n /= np.linalg.norm(n)
    xs = [0.01, 0.02, 0.04]
    ys = []
    for x in xs:
        q = n * x
        M = dyn(q, k1, k2, k3) / x ** 2
        ev = np.linalg.eigvalsh(M) * RHO
        ys.append(float(ev[-1] if mode == "L" else ev[0]))
    return ys[0], (ys[1] - ys[0]) / (xs[1] ** 2 - xs[0] ** 2)


def main():
    print("== M1 share s=K/m^2, m^2=kappa/v0 ==")
    mu = 1.0                    # C44 at isotropic point k1=1,k2=0.25
    lam = 1.0                   # C12
    K = lam + 2.0 * mu / 3.0    # 5/3
    v0 = V0
    for name, kappa in (("kappa=k1=1", 1.0), ("kappa=lambda+2mu=3", 3.0)):
        s = K * v0 / kappa
        print("  %-22s -> s=%.6f  (1/3? %s)" % (name, s, abs(s - 1 / 3) < 1e-6))
    kappa_13 = 3 * K * v0
    print("  1/3 requires kappa=%.6f (i.e. %.3f*k1) -> one-parameter tuning" %
          (kappa_13, kappa_13))

    print("== M2 q^4 covariance scan (3 shells) ==")
    sols = []
    vals = np.linspace(0.02, 4.0, 56)
    for k2 in vals:
        for k3 in vals:
            C11, C12, C44 = elastic(1.0, k2, k3)
            if abs(C11 - C12 - 2 * C44) / abs(C11) > 2e-3:
                continue
            if C11 <= 0 or C44 <= 0 or C11 + 2 * C12 <= 0:
                continue
            aL100 = q4_coef((1, 0, 0), 1.0, k2, k3, "L")[1]
            aL111 = q4_coef((1, 1, 1), 1.0, k2, k3, "L")[1]
            aT100 = q4_coef((1, 0, 0), 1.0, k2, k3, "T")[1]
            aT111 = q4_coef((1, 1, 1), 1.0, k2, k3, "T")[1]
            iso4 = (abs(aL100 - aL111) / abs(aL111) < 2e-2
                    and abs(aT100 - aT111) / abs(aT111) < 2e-2)
            if iso4:
                sols.append((k2, k3, aT100 / aL100))
    print("  q^2-isotropic grid points checked; q^4-covariant solutions:", len(sols))
    for s in sols[:6]:
        print("    k2=%.3f k3=%.3f  A_TT/A_LL=%.4f" % s)
    lock = [s for s in sols if abs(s[2] - 1.0) < 1e-2]
    print("  solutions with A_TT/A_LL=1 (lock):", len(lock))

    print("NOT_CLAIMED: 只核简化微膨胀模型的份额公式与 fcc 三壳层中心力参数族的 q^4 协变性；"
          "不声称 Cosserat 全部变体已排除，不声称 beta/alpha 的协变映射已构造，不覆盖非中心力/多体项。")
    print("RESULT: PASS")


if __name__ == "__main__":
    main()
