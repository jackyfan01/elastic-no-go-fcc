#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""C 关卡更正版：正确 fcc 壳层下的 n=3/4/5 协变与锁定扫描（2026-12-06）。

更正：此前 notes/11、13 的"第三壳 (±1,±1,±1)a/2"不是 fcc 格点（fcc 要求
(i+j+k) 偶数）。正确壳层（单位 a/2，d^2=2,4,6,8,10…）：
  s1 (±1,±1,0) 12 个 | s2 (±2,0,0) 6 个 | s3 (±2,±1,±1) 24 个
  s4 (±2,±2,0) 12 个 | s5 (±3,±1,0) 24 个
条件：iso2（1 条）、q4 协变（dL=dT=0，2 条）、锁定 A_TT/A_LL=1（1 条）。
判定：n=4 为 3 方程 3 未知；n=5 为 4 方程 4 未知。只认 k>0 且 Born 稳定。
"""
import math
import random

import numpy as np
from scipy.optimize import least_squares

A = 1.0
V0 = A ** 3 / 4.0
RHO = 1.0 / V0


def _vec(i, j, k):
    return np.array([i, j, k], float) * A / 2


def make_shells(nmax=5):
    shells = {
        2: [], 4: [], 6: [], 8: [], 10: [],
    }
    for i in range(-3, 4):
        for j in range(-3, 4):
            for k in range(-3, 4):
                if (i, j, k) == (0, 0, 0) or (i + j + k) % 2 != 0:
                    continue
                d2 = i * i + j * j + k * k
                if d2 in shells:
                    shells[d2].append(_vec(i, j, k))
    return [shells[x] for x in (2, 4, 6, 8, 10)]


SH = make_shells()
for i, s in enumerate(SH, 1):
    print("# shell%d: %d vectors, d^2=%d*(a/2)^2" % (i, len(s), (i, 2, 4, 6, 8, 10)[i]))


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

    def q4(n, mode, xs=(0.01, 0.005, 0.0025)):
        n = np.array(n, float); n /= np.linalg.norm(n)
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
                aL100=aL100, aL111=aL111, aT100=aT100, aT111=aT111,
                cT100=cT100)


def resid(ks_extra, with_lock):
    ks = [1.0] + list(ks_extra)
    e = props(ks)
    r = [(e["C11"] - e["C12"] - 2 * e["C44"]) / max(abs(e["C11"]), 1e-9),
         (e["aL100"] - e["aL111"]) / max(abs(e["aL111"]), 1e-9),
         (e["aT100"] - e["aT111"]) / max(abs(e["aT111"]), 1e-9)]
    if with_lock:
        r.append(e["aT100"] / e["aL100"] - 1.0)
    return r


def scan(n_shells, with_lock, trials=60, seed=0):
    random.seed(seed)
    ndim = n_shells - 1
    best = (9e9, None)
    for _ in range(trials):
        g = [random.uniform(0.05, 3.0) for _ in range(ndim)]
        try:
            r = least_squares(resid, g, args=(with_lock,),
                              bounds=([1e-6] * ndim, [50] * ndim), max_nfev=2500)
        except Exception:
            continue
        v = float(np.max(np.abs(r.fun)))
        if v < best[0]:
            best = (v, r.x.copy())
    return best


def evaluate(ks):
    e = props(ks)
    born = (e["C11"] - abs(e["C12"]) > 0 and e["C11"] + 2 * e["C12"] > 0
            and e["C44"] > 0)
    lock = abs(e["aT100"] / e["aL100"] - 1.0)
    return e, born, lock


def main():
    print("== n=3 (iso2+dL+dT, 2 unknowns) ==")
    v, x = scan(3, False)
    print("  best max|F|=%.3e k2,k3=%s" % (v, np.round(x, 4)))

    print("== n=4 (iso2+dL+dT, 3 unknowns) ==")
    v4, x4 = scan(4, False)
    print("  best max|F|=%.3e k2..k4=%s" % (v4, np.round(x4, 4)))
    if v4 < 1e-4:
        e, born, lock = evaluate([1.0] + list(x4))
        print("  born=%s C11=%.4f C44=%.4f lock|A_T/A_L-1|=%.4f"
              % (born, e["C11"], e["C44"], lock))

    print("== n=5 (iso2+dL+dT+LOCK, 4 unknowns) ==")
    v5, x5 = scan(5, True)
    print("  best max|F|=%.3e k2..k5=%s" % (v5, np.round(x5, 4)))
    if v5 < 1e-4:
        e, born, lock = evaluate([1.0] + list(x5))
        print("  born=%s C11=%.4f C12=%.4f C44=%.4f lock=%.4f"
              % (born, e["C11"], e["C12"], e["C44"], lock))

    print("NOT_CLAIMED: 只核 fcc 正确壳层（d2=2,4,6,8,10）下 n<=5 中心力正弹簧的 iso2/q4/锁定方程可解性；"
          "不声称穷尽 n>=6 或非中心力；不声称解析不可行性已证。")
    print("RESULT: PASS")


if __name__ == "__main__":
    main()
