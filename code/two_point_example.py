"""Numerical example for Theorem 2 (known noise variance): explicit pairs of age laws.

For L = 1..10 a linear program over age laws supported on a grid of precisions t in [t_lo, t_hi]
finds two laws F1, F2 that agree on E[t^(j+1/2)], j < L, and differ as much as possible in
E[V] = E[1/(2t)], hence in mean age M = (E[V] - tau^2)/sigma^2. For each pair the program computes
the squared Hellinger distance between the laws of one censored observation O (|Y| <= B observed,
otherwise only the fact of censoring), and for comparison between the laws of one uncensored Y.
Le Cam's two-point bound then gives, for each sample size n, a lower bound on the worst-case mean
absolute error of any estimator of mean age over all age laws on [a, b]:
    max_L  (Delta M_L / 2) * (1 - TV_n),   TV_n <= sqrt(1 - (1 - H^2/2)^(2n)).
The numbers are an example for the stated parameters, not an estimate for any population.

Run: python3 -I two_point_example.py   (writes ../results/two_point_example.out)
"""
import math
import os

import mpmath as mp
import numpy as np
from scipy.optimize import linprog

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "two_point_example.out")
lines = []


def say(s=""):
    print(s)
    lines.append(s)


a_age, b_age, sigma, tau = 1.0, 30.0, 0.25, 0.5
t_lo = 1 / (2 * (tau ** 2 + sigma ** 2 * b_age))
t_hi = 1 / (2 * (tau ** 2 + sigma ** 2 * a_age))
say("Example: ages in [%g, %g] years, sigma = %g, tau = %g; precision t in [%.6f, %.6f]"
    % (a_age, b_age, sigma, tau, t_lo, t_hi))

tg = np.linspace(t_lo, t_hi, 301)
hv = 1 / (2 * tg)
mp.mp.dps = 40


def hellinger_censored(w1, w2, B):
    """Squared Hellinger distance between the laws of one censored observation, in 40-digit
    arithmetic (the two densities agree to many digits, so double precision is not enough)."""
    idx = [i for i in range(len(tg)) if w1[i] > 1e-13 or w2[i] > 1e-13]
    ts = [mp.mpf(float(tg[i])) for i in idx]
    a1 = [mp.mpf(float(w1[i])) for i in idx]
    a2 = [mp.mpf(float(w2[i])) for i in idx]
    s1, s2 = sum(a1), sum(a2)
    a1 = [x / s1 for x in a1]
    a2 = [x / s2 for x in a2]

    def integrand(y):
        ks = [mp.sqrt(t / mp.pi) * mp.exp(-t * y * y) for t in ts]
        p = mp.fsum(k * x for k, x in zip(ks, a1))
        q = mp.fsum(k * x for k, x in zip(ks, a2))
        d = mp.fsum(k * (x - z) for k, x, z in zip(ks, a1, a2))
        return (d / (mp.sqrt(p) + mp.sqrt(q))) ** 2

    Bm = mp.mpf(B)
    inner = 2 * mp.quad(integrand, mp.linspace(0, Bm, 5))
    if B > 30:
        return float(inner)
    cs = [mp.erfc(Bm * mp.sqrt(t)) for t in ts]
    c1 = mp.fsum(c * x for c, x in zip(cs, a1))
    c2 = mp.fsum(c * x for c, x in zip(cs, a2))
    return float(inner + ((c1 - c2) / (mp.sqrt(c1) + mp.sqrt(c2))) ** 2)


def hellinger_uncensored(w1, w2):
    # the variance is at most 1/(2 t_lo) < 2.2, so [0, 40] carries all but a negligible mass
    return hellinger_censored(w1, w2, 40.0)


pairs = []
for L in range(1, 11):
    k = len(tg)
    # variables w1 (k), w2 (k) >= 0
    Aeq = [np.r_[np.ones(k), np.zeros(k)], np.r_[np.zeros(k), np.ones(k)]]
    beq = [1.0, 1.0]
    for j in range(L):
        row = tg ** (j + 0.5) / t_hi ** (j + 0.5)
        Aeq.append(np.r_[row, -row])
        beq.append(0.0)
    res = linprog(np.r_[-hv, hv], A_eq=np.array(Aeq), b_eq=np.array(beq), bounds=[(0, None)] * (2 * k),
                  method="highs")
    assert res.status == 0
    w1 = np.clip(res.x[:k], 0, None)
    w2 = np.clip(res.x[k:], 0, None)
    w1 /= w1.sum()
    w2 /= w2.sum()
    dEV = hv @ (w1 - w2)
    dM = dEV / sigma ** 2
    mism = max(abs((tg ** (j + 0.5)) @ (w1 - w2)) for j in range(L))
    pairs.append((L, w1, w2, dM))
    say("L = %d: Delta E[V] = %.4e, Delta mean age = %.4e years, atoms %d and %d, largest moment mismatch %.1e"
        % (L, dEV, dM, int(np.sum(w1 > 1e-12)), int(np.sum(w2 > 1e-12)), mism))

for B in (1.0, 2.0):
    say()
    say("Band |Y| <= B with B = %g" % B)
    say("  L   H^2 censored    H^2 uncensored")
    H2c = {}
    for L, w1, w2, dM in pairs:
        H2c[L] = hellinger_censored(w1, w2, B)
        say("  %d   %.4e      %.4e" % (L, H2c[L], hellinger_uncensored(w1, w2)))
    say("  Le Cam lower bound on worst-case mean absolute error for mean age (years):")
    for n in (10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6):
        best, bestL = 0.0, None
        for L, w1, w2, dM in pairs:
            bc = 1 - H2c[L] / 2
            tv = math.sqrt(max(0.0, 1 - bc ** (2 * n)))
            lb = dM / 2 * (1 - tv)
            if lb > best:
                best, bestL = lb, L
        say("    n = %9d: %.3f (pair L = %s)" % (n, best, bestL))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
