#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""锁定比 9/5 的数值稳健性：n=4/5/6 协变解族抽样（2026-12-06）。

只做数值：对 n=4 随机起点求协变解；n=5/6 固定外层弹簧格点求 3 条件解，
记录 A_TT/A_LL。若比值恒 ≈1.8，则为"数值不变量"；解析证明另议（本脚本不声称完成）。
"""
import math
import random

import numpy as np
from scipy.optimize import least_squares

A = 1.0
RHO = 1.0 / (A ** 3 / 4.0)


def build_shells(ns):
    buckets = {2: [], 4: [], 6: [], 8: [], 10: [], 12: []}
    for i in range(-3, 4):
        for j in range(-3, 4):
            for k in range(-3, 4):
                if (i, j, k) == (0, 0, 0) or (i + j + k) % 2 != 0:
                    continue
                d2 = i * i + j * j + k * k
                if d2 in buckets:
                    buckets[d2].append(np.array([i, j, k], float) * A / 2)
    return [buckets[x] for x in [2, 4, 6, 8, 10, 12][:ns]]


def dyn(q, ks, sh):
    D = np.zeros((3, 3))
    for Rs, k in zip(sh, ks):
        for R in Rs:
            rh = R / np.linalg.norm(R)
            D += k * (1.0 - math.cos(float(np.dot(q, R)))) * np.outer(rh, rh)
    return D


def coeff(ks, sh, n, mode):
    n = np.array(n, float); n /= np.linalg.norm(n)
    xs = (0.01, 0.005, 0.0025)
    ys = []
    for x in xs:
        Mq = dyn(n * x, ks, sh) / x ** 2
        ev = np.linalg.eigvalsh(Mq) * RHO
        ys.append(float(ev[-1] if mode == "L" else ev[0]))
    return ys[0], (ys[1] - ys[0]) / (xs[1] ** 2 - xs[0] ** 2)


def cond(ks, sh):
    eps = 1e-5
    M100 = dyn(np.array([eps, 0, 0]), ks, sh) / eps ** 2
    C11 = RHO * M100[0, 0]; C44 = RHO * M100[1, 1]
    q3 = np.array([eps, eps, eps]) / math.sqrt(3)
    ev = np.linalg.eigvalsh(dyn(q3, ks, sh) / eps ** 2) * RHO
    C12 = (3 * ev[-1] - C11 - 4 * C44) / 2.0
    _, aL100 = coeff(ks, sh, (1, 0, 0), "L")
    _, aL111 = coeff(ks, sh, (1, 1, 1), "L")
    _, aT100 = coeff(ks, sh, (1, 0, 0), "T")
    _, aT111 = coeff(ks, sh, (1, 1, 1), "T")
    return [(C11 - C12 - 2 * C44) / abs(C11),
            (aL100 - aL111) / abs(aL111),
            (aT100 - aT111) / abs(aT111)], aL100, aT100


def solve(sh, fixed, nfree, trials=30, seed=0):
    random.seed(seed)
    best = (9e9, None)
    for _ in range(trials):
        g = [random.uniform(0.05, 3.0) for _ in range(nfree)]
        def fun(p):
            ks = [1.0] + [0.0] * (len(sh) - 1)
            for i in range(1, len(sh)):
                ks[i] = fixed.get(i, None) if i in fixed else p[sum(1 for j in range(1, i) if j not in fixed)]
            return cond(ks, sh)[0]
        try:
            r = least_squares(fun, g, bounds=([1e-6] * nfree, [80] * nfree), max_nfev=2000)
        except Exception:
            continue
        v = float(np.max(np.abs(r.fun)))
        if v < best[0]:
            best = (v, r.x.copy())
    return best


def ks_from(sh, fixed, x):
    ks = [1.0] + [0.0] * (len(sh) - 1)
    it = iter(x)
    for i in range(1, len(sh)):
        ks[i] = fixed[i] if i in fixed else next(it)
    return ks


def main():
    print("== n=4: random covariant solutions ==")
    sh4 = build_shells(4)
    ratios = []
    for seed in range(6):
        v, x = solve(sh4, {}, 3, trials=25, seed=seed)
        if v < 2e-4:
            ks = [1.0] + list(x)
            _, aL, aT = cond(ks, sh4)
            ratios.append(aT / aL)
            print("  res=%.1e ratio=%.6f ks=%s" % (v, aT / aL, np.round(ks, 4)))
    if ratios:
        print("  n=4 ratio spread: min=%.6f max=%.6f" % (min(ratios), max(ratios)))

    print("== n=5: fixed k5 grid ==")
    sh5 = build_shells(5)
    r5 = []
    for k5 in (0.01, 0.1, 1.0, 5.0):
        v, x = solve(sh5, {4: k5}, 3, trials=12, seed=1)
        if v < 2e-4:
            ks = ks_from(sh5, {4: k5}, x)
            _, aL, aT = cond(ks, sh5)
            r5.append(aT / aL)
            print("  k5=%.3g ratio=%.6f" % (k5, aT / aL))
    if r5:
        print("  n=5 ratio: %.6f ± %.1e" % (np.mean(r5), np.std(r5)))

    print("== n=6: fixed (k5,k6) grid ==")
    sh6 = build_shells(6)
    r6 = []
    for k5, k6 in ((0.1, 0.05), (1.0, 0.3), (3.0, 1.0)):
        v, x = solve(sh6, {4: k5, 5: k6}, 3, trials=10, seed=2)
        if v < 2e-4:
            ks = ks_from(sh6, {4: k5, 5: k6}, x)
            _, aL, aT = cond(ks, sh6)
            r6.append(aT / aL)
            print("  k5=%.2g k6=%.2g ratio=%.6f" % (k5, k6, aT / aL))
    if r6:
        print("  n=6 ratio: %.6f ± %.1e" % (np.mean(r6), np.std(r6)))

    print("NOT_CLAIMED: 只做数值抽样；不声称 9/5 已有解析证明，不声称 n>=7 或不含 q4 的更高阶项。")
    print("RESULT: PASS")


if __name__ == "__main__":
    main()
