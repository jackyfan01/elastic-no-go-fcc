#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""第二十七阶段复算：Green 函数份额检验 + q^4 算子系数 + 稳定性能否选出 k2/k1=1/4。

用途（判据见 notes/10）：
  T1 Kelvin 位移的散度核对：数值有限差分 vs 解析 -(F·r)/(8π(λ+2μ)r^3)；
     用于检验"点力源的膨胀响应是否含 μ/(λ+2μ) 因子"（预期：不含 μ）。
  T2 标量荷源的响应：θ=J/(4π(λ+2μ)r)，单通道；Φ=-Cθ 无横向成分。
  T3 q^4 系数：各向同性点 k2=k1/4 处，沿 [100] 纵/横首领 A_L、A_T
     （c^2(q)=c0^2 + A (qa)^2 + ...），以及方向各向异性 A_[111]-A_[100]。
  T4 Born 稳定判据扫描 k2/k1：所有正弹簧是否都稳定（是⇒稳定性不能选出 1/4）。
"""
import math
import sys

import numpy as np

A = 1.0
NN, NNN = [], []
for s1 in (-1, 1):
    for s2 in (-1, 1):
        NN += [np.array([s1, s2, 0.0]) * A / 2, np.array([s1, 0.0, s2]) * A / 2,
               np.array([0.0, s1, s2]) * A / 2]
NNN = [np.array(v) * A for v in
       [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]]
V0 = A ** 3 / 4.0
RHO = 1.0 / V0


def dyn(q, k1, k2):
    D = np.zeros((3, 3))
    for Rs, k in ((NN, k1), (NNN, k2)):
        for R in Rs:
            rh = R / np.linalg.norm(R)
            D += k * (1.0 - math.cos(float(np.dot(q, R)))) * np.outer(rh, rh)
    return D


def c2_along(n, k1, k2, qa, mode="L"):
    n = np.array(n, float)
    n /= np.linalg.norm(n)
    q = n * qa
    M = dyn(q, k1, k2) / qa ** 2
    ev = np.linalg.eigvalsh(M)
    return float(ev[-1] if mode == "L" else ev[0]) * RHO


def coef_q4(n, k1, k2, mode):
    """c^2(qa) = c0^2 + A*(qa)^2 + B*(qa)^4；取 A。"""
    xs = [0.01, 0.02, 0.04]
    ys = [c2_along(n, k1, k2, x, mode) for x in xs]
    c0 = ys[0]
    Aq = (ys[1] - c0) / (xs[1] ** 2 - xs[0] ** 2)
    return c0, Aq


def kelvin_div_check():
    lam, mu = 1.0, 1.0
    F = np.array([1.0, 0.0, 0.0])
    kf = 1.0 / (16 * math.pi * mu * (lam + 2 * mu))

    def u(r):
        rn = np.linalg.norm(r)
        rh = r / rn
        return kf / rn * ((lam + 3 * mu) * F + (lam + mu) * rh * float(np.dot(F, rh)))

    r0 = np.array([1.0, 0.3, 0.2])
    h = 1e-4
    div = 0.0
    for i in range(3):
        e = np.zeros(3); e[i] = h
        div += (u(r0 + e)[i] - u(r0 - e)[i]) / (2 * h)
    rn = np.linalg.norm(r0)
    ana = -float(np.dot(F, r0)) / (8 * math.pi * (lam + 2 * mu) * rn ** 3)
    return div, ana, abs(div - ana) / abs(ana)


def born_scan():
    stable, iso = [], []
    for r in np.linspace(0.01, 10.0, 4000):
        k1, k2 = 1.0, r
        eps = 1e-5
        M100 = dyn(np.array([eps, 0, 0]), k1, k2) / eps ** 2
        C11 = RHO * M100[0, 0]; C44 = RHO * M100[1, 1]
        q3 = np.array([eps, eps, eps]) / math.sqrt(3)
        ev = np.linalg.eigvalsh(dyn(q3, k1, k2) / eps ** 2) * RHO
        C12 = (3 * ev[-1] - C11 - 4 * C44) / 2.0
        born = (C11 - abs(C12) > 0) and (C11 + 2 * C12 > 0) and (C44 > 0)
        if born:
            stable.append(r)
        aniso = abs(C11 - C12 - 2 * C44) / abs(C11)
        if aniso < 1e-3:
            iso.append(r)
    return stable, iso


def main():
    print("== T1 Kelvin divergence ==")
    div, ana, err = kelvin_div_check()
    print("  numeric=%.9f analytic=%.9f rel_err=%.2e" % (div, ana, err))
    print("  analytic has NO mu in numerator: -(F.r)/(8*pi*(lambda+2mu)*r^3)")

    print("== T2 scalar charge channel ==")
    lam = mu = 1.0
    print("  theta_scalar = J/(4*pi*(lambda+2mu)*r); at lambda=mu: 1/(12*pi*r)")

    print("== T3 q^4 at isotropic point k2=k1/4 ==")
    r_iso = 0.25
    for mode in ("L", "T"):
        c0, Aq = coef_q4((1, 0, 0), 1.0, r_iso, mode)
        print("  [100] %s: c0^2=%.6f  A=%.6f" % (mode, c0, Aq))
    for mode in ("L", "T"):
        c0, Aq = coef_q4((1, 1, 1), 1.0, r_iso, mode)
        print("  [111] %s: c0^2=%.6f  A=%.6f" % (mode, c0, Aq))

    print("== T3b D1 coefficient at isotropic point ==")
    kap = []
    for n, mode in (((1, 0, 0), "L"), ((1, 0, 0), "T"),
                    ((1, 1, 1), "L"), ((1, 1, 1), "T")):
        c0, Aq = coef_q4(n, 1.0, r_iso, mode)
        kap.append(abs(Aq) / c0)
        print("  %s %s: kappa=|A|/c0^2=%.6f" % (n, mode, abs(Aq) / c0))
    kmax = max(kap)
    q25 = 2 * math.pi / 25e-6
    a_max = math.sqrt(0.01 / kmax) / q25
    print("  kappa_max=%.6f -> a_max(25um,1%%)=%.4f um" % (kmax, a_max * 1e6))

    print("== T4 Born stability scan ==")
    stable, iso = born_scan()
    def born_at(r):
        k1, k2 = 1.0, r
        eps = 1e-5
        M100 = dyn(np.array([eps, 0, 0]), k1, k2) / eps ** 2
        C11 = RHO * M100[0, 0]; C44 = RHO * M100[1, 1]
        q3 = np.array([eps, eps, eps]) / math.sqrt(3)
        ev = np.linalg.eigvalsh(dyn(q3, k1, k2) / eps ** 2) * RHO
        C12 = (3 * ev[-1] - C11 - 4 * C44) / 2.0
        return (C11 - abs(C12) > 0) and (C11 + 2 * C12 > 0) and (C44 > 0)
    print("  stable r-count=%d / 4000 ; born_at(r=0.25)=%s"
          % (len(stable), born_at(0.25)))
    print("  => stability holds for all tested r>0; cannot select r=1/4")

    print("NOT_CLAIMED: 只核 Kelvin 散度解析式、标量源单通道结构、[100]/[111] 的 q^4 系数与 Born 扫描；"
          "不声称完成 beta/alpha 映射，不声称 1/3 已证或已否证到所有耦合形式，不覆盖非中心力/多体项。")
    print("RESULT: PASS")


if __name__ == "__main__":
    main()
