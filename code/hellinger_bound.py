"""Table 1 of the paper with a certified upper bound on the squared Hellinger distance (companion of two_point_example.py).

Grid: 301 precisions t_i = t_lo + i (t_hi - t_lo)/300 in exact rationals (t_lo = 4/17, t_hi = 8/5 for
a=1, b=30, sigma=1/4, tau=1/2). For each L an LP (scipy HiGHS) gives two discrete laws; the weights are
then made exact rationals (clip, normalize), so the pair is a valid pair of age laws on [1,30] whatever the
LP accuracy.  H^2 = int (sqrt g1 - sqrt g2)^2 + (sqrt c1 - sqrt c2)^2 is bounded above by
   sum over cells [y0,y1] of (y1-y0) * (bound on |d| in the cell)^2 / (4 min(g1(y1), g2(y1)))   (y in [0,B], doubled)
 + (c1-c2)^2/(sqrt c1 + sqrt c2)^2,
where d = g1 - g2, m the cell midpoint and the bound |d(y)| <= |d(m)| + (h/2)|d'(m)| + (h^2/8) D2 with
D2 = sum_i |w1_i - w2_i| sup|d^2/dy^2 sqrt(t_i/pi) e^{-t_i y^2}| (Taylor with remainder), using
(sqrt p - sqrt q)^2 = (p-q)^2/(sqrt p+sqrt q)^2 <= (p-q)^2/(4 min(p,q)) and that g is decreasing in |y|.
All evaluations at 50 digits (the cell bound is a Taylor bound with remainder, so the only approximation
left is rounding at 50 digits).
Run: python3 -I hellinger_bound.py   (writes ../results/hellinger_bound.out; about 4 minutes).
Le Cam: worst-case error >= (dM/2) (1 - sqrt(1 - (1 - H^2/2)^(2n))).
"""
from fractions import Fraction as Fr
import math
import os
import mpmath as mp
import numpy as np
from scipy.optimize import linprog

mp.mp.dps = 50
tlo, thi = Fr(4, 17), Fr(8, 5)
G = 300
tq = [tlo + Fr(i, G) * (thi - tlo) for i in range(G + 1)]
tf = np.array([float(x) for x in tq])
age = lambda t: 8 / t - 4  # exact for rationals

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "hellinger_bound.out")
lines = []


def say(x=""):
    print(x)
    lines.append(x)


pairs = []
for L in range(1, 9):
    k = len(tf)
    Aeq = [np.r_[np.ones(k), np.zeros(k)], np.r_[np.zeros(k), np.ones(k)]]
    beq = [1.0, 1.0]
    for j in range(L):
        row = (tf / float(thi)) ** (j + 0.5)
        Aeq.append(np.r_[row, -row]); beq.append(0.0)
    ages = np.array([float(age(x)) for x in tq])
    res = linprog(np.r_[-ages, ages], A_eq=np.array(Aeq), b_eq=beq, bounds=[(0, None)] * (2 * k), method="highs")
    assert res.status == 0
    w = []
    for part in (res.x[:k], res.x[k:]):
        fr = [Fr(float(max(x, 0.0))) if x > 1e-14 else Fr(0) for x in part]
        s = sum(fr)
        w.append([x / s for x in fr])
    dM = sum((w[0][i] - w[1][i]) * age(tq[i]) for i in range(k))  # exact rational
    # independent check of the LP value: 2 * dist(age, span{1, t^(1/2),...,t^(L-1/2)}) on the grid (minimax LP)
    # variables c_0..c_L, e ; minimize e s.t. |age_i - c0 - sum c_j t_i^(j-1/2)| <= e
    nv = L + 2
    Aub, bub = [], []
    for i in range(k):
        basis = [1.0] + [(tf[i] / float(thi)) ** (j + 0.5) for j in range(L)]
        Aub.append(basis + [-1.0]); bub.append(ages[i])
        Aub.append([-x for x in basis] + [-1.0]); bub.append(-ages[i])
    r2 = linprog(np.r_[np.zeros(nv - 1), 1.0], A_ub=np.array(Aub), b_ub=bub, bounds=[(None, None)] * (nv - 1) + [(0, None)], method="highs")
    pairs.append((L, w, dM, 2 * r2.fun))
    say("L=%d dM=%.6f (exact rational pair)  2*dist on grid=%.6f  atoms %d/%d" % (
        L, float(dM), 2 * r2.fun, sum(1 for x in w[0] if x), sum(1 for x in w[1] if x)))


def H2_bounds(w, B, cells=4000):
    idx = [i for i in range(len(tq)) if w[0][i] or w[1][i]]
    ts = [mp.mpf(tq[i].numerator) / tq[i].denominator for i in idx]
    a1 = [mp.mpf(w[0][i].numerator) / w[0][i].denominator for i in idx]
    a2 = [mp.mpf(w[1][i].numerator) / w[1][i].denominator for i in idx]
    dd = [x - z for x, z in zip(a1, a2)]
    Bm = mp.mpf(B)

    def dens(y):
        ks = [mp.sqrt(t / mp.pi) * mp.exp(-t * y * y) for t in ts]
        return mp.fsum(k * x for k, x in zip(ks, a1)), mp.fsum(k * x for k, x in zip(ks, a2)), mp.fsum(k * x for k, x in zip(ks, dd))
    # sup_y |d/dy sqrt(t/pi) e^{-t y^2}| = sqrt(t/pi) * sqrt(2t) e^{-1/2}
    # sup_y |d^2/dy^2 sqrt(t/pi) e^{-t y^2}| <= 2 t sqrt(t/pi)
    D2 = mp.fsum(abs(x) * mp.sqrt(t / mp.pi) * 2 * t for t, x in zip(ts, dd))

    def dprime(y):
        return mp.fsum(x * mp.sqrt(t / mp.pi) * (-2 * t * y) * mp.exp(-t * y * y) for t, x in zip(ts, dd))
    h = Bm / cells
    up = mp.mpf(0)
    for c in range(cells):
        y0, y1 = c * h, (c + 1) * h
        _, _, dm = dens((y0 + y1) / 2)
        p1, p2, _ = dens(y1)
        m = (y0 + y1) / 2
        up += h * (abs(dm) + h / 2 * abs(dprime(m)) + h * h / 8 * D2) ** 2 / (4 * min(p1, p2))
    up *= 2
    # point estimate by quadrature
    def integ(y):
        p, q, d = dens(y)
        return (d / (mp.sqrt(p) + mp.sqrt(q))) ** 2
    est = 2 * mp.quad(integ, mp.linspace(0, Bm, 9))
    c1 = mp.fsum(mp.erfc(Bm * mp.sqrt(t)) * x for t, x in zip(ts, a1))
    c2 = mp.fsum(mp.erfc(Bm * mp.sqrt(t)) * x for t, x in zip(ts, a2))
    atom = ((c1 - c2) / (mp.sqrt(c1) + mp.sqrt(c2))) ** 2
    return up + atom, est + atom


for B in (1, 2):
    say()
    say("B = %d" % B)
    H2 = {}
    for L, w, dM, _ in pairs:
        up, est = H2_bounds(w, B, cells=2000 if L <= 3 else 3000)
        H2[L] = up
        say("  L=%d  H2 quadrature %.5e   certified upper %.5e" % (L, float(est), float(up)))
    for n in (10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6):
        best = max(((float(dM) / 2) * (1 - math.sqrt(max(0.0, 1 - float((1 - H2[L] / 2) ** (2 * n))))), L)
                   for L, w, dM, _ in pairs)
        say("  n=%7d  Le Cam lower bound %.4f years, rounded down %.2f (pair L=%d)" % (n, best[0], math.floor(best[0] * 100) / 100, best[1]))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
