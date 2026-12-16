"""Exact and high-precision checks of the lemmas used in the proofs.

Checks (lemma numbers are those of the paper):
  1. Taylor coefficients of the band density are moments of the precision law (Lemma 2).
  2. Legendre coefficient bound |[x^r] P_m| <= 4^m and the dual polynomials D_{N,r}
     (exact rational arithmetic), with the bound sup|D_{N,r}| <= (N+1) 4^(N+1) (Lemma 3).
  3. Christoffel test polynomial: int_{-1}^{1} K_L(1,x)^2 dx = K_L(1,1) = (L+1)^2/2 exactly, and
     P_m(1+eta) >= 1, P_m(1+eta) <= exp(3 m sqrt(eta)) for eta in [0,1] on a grid (Lemma 7).
  4. Best approximation of 1/(2 s^2) on [s1,s2] by span{1, s, s^3, ..., s^(2L-1)}: a linear
     program on a fine grid gives a value no larger than the true distance; it is compared with
     the lower bound rho0^-(2L+1)/(2 s2^2) of Lemma 4.
  5. Chebyshev interpolation of t^(-3/2)/2 on [t_lo, t_hi]: the sup error decays geometrically
     at the rate 1/rho1 of Lemma 4.

Run: python3 -I identities_check.py   (writes ../results/identities_check.out)
"""
import math
import os
import sys
from fractions import Fraction

import mpmath as mp
import numpy as np
from scipy.optimize import linprog
from scipy.special import eval_legendre

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "identities_check.out")
lines = []


def say(s=""):
    print(s)
    lines.append(s)


def legendre_coeffs(m):
    """Exact monomial coefficients of the Legendre polynomial P_m (index = power)."""
    c = [Fraction(0)] * (m + 1)
    for k in range(m // 2 + 1):
        c[m - 2 * k] = Fraction((-1) ** k * math.comb(m, k) * math.comb(2 * m - 2 * k, m), 2 ** m)
    return c


def poly_eval(c, x):
    s = 0
    for a in reversed(c):
        s = s * x + a
    return s


# Example parameters used throughout (ages in years).
a_age, b_age, sigma, tau, B = 1.0, 30.0, 0.25, 0.5, 2.0
t_lo = 1 / (2 * (tau ** 2 + sigma ** 2 * b_age))
t_hi = 1 / (2 * (tau ** 2 + sigma ** 2 * a_age))

# ---------------------------------------------------------------- 1
say("1. Taylor coefficients of g versus moments J_j = E[t^(j+1/2)]")
mp.mp.dps = 50
atoms = [mp.mpf(t_lo), mp.mpf("0.5"), mp.mpf("1.1"), mp.mpf(t_hi)]
wts = [mp.mpf("0.1"), mp.mpf("0.4"), mp.mpf("0.3"), mp.mpf("0.2")]


def g(y):
    return sum(w * mp.sqrt(t) * mp.exp(-t * y * y) for t, w in zip(atoms, wts)) / mp.sqrt(mp.pi)


# The Gaussian density with variance v = 1/(2t) is sqrt(t/pi) exp(-t y^2): check one value.
v0 = 1 / (2 * atoms[1])
assert abs(mp.npdf(mp.mpf("0.7"), 0, mp.sqrt(v0)) - mp.sqrt(atoms[1] / mp.pi) * mp.exp(-atoms[1] * mp.mpf("0.49"))) < mp.mpf(10) ** -40
tay = mp.taylor(g, 0, 17)
worst = mp.mpf(0)
for j in range(9):
    J = sum(w * t ** (j + mp.mpf(1) / 2) for t, w in zip(atoms, wts))
    pred = (-1) ** j * J / (mp.factorial(j) * mp.sqrt(mp.pi))
    worst = max(worst, abs(tay[2 * j] - pred) / abs(pred))
    assert abs(tay[2 * j + 1]) < mp.mpf(10) ** -30
say("   largest relative difference over j = 0..8: %s (odd coefficients vanish)" % mp.nstr(worst, 3))
assert worst < mp.mpf(10) ** -20

# ---------------------------------------------------------------- 2
say()
say("2. Legendre coefficients and dual polynomials (exact rational arithmetic)")
LC = [legendre_coeffs(m) for m in range(61)]
for m in range(61):
    assert max(abs(c) for c in LC[m]) <= 4 ** m
say("   |[x^r] P_m| <= 4^m holds for m = 0..60")


def mono_int(i):
    return Fraction(0) if i % 2 else Fraction(2, i + 1)


xs = np.linspace(-1, 1, 2001)
for N in (2, 4, 8, 12, 16, 20):
    worst_ratio = 0.0
    for r in range(N + 1):
        D = [Fraction(0)] * (N + 1)
        for m in range(N + 1):
            f = Fraction(2 * m + 1, 2) * LC[m][r] if r <= m else Fraction(0)
            if f:
                for p, cp in enumerate(LC[m]):
                    D[p] += f * cp
        for i in range(N + 1):
            val = sum(D[p] * mono_int(p + i) for p in range(N + 1))
            assert val == (1 if i == r else 0)
        Df = [float(c) for c in D]
        sup = float(np.max(np.abs(np.polynomial.polynomial.polyval(xs, Df))))
        worst_ratio = max(worst_ratio, sup / ((N + 1) * 4 ** (N + 1)))
    say("   N = %2d: int x^i D_{N,r} = delta_ir exactly for all i, r <= N; max sup|D|/((N+1)4^(N+1)) = %.2e"
        % (N, worst_ratio))
    assert worst_ratio <= 1

# ---------------------------------------------------------------- 3
say()
say("3. Christoffel test polynomial")
for L in (1, 2, 5, 10, 20, 30):
    K = [Fraction(0)] * (L + 1)
    for m in range(L + 1):
        for p, cp in enumerate(LC[m]):
            K[p] += Fraction(2 * m + 1, 2) * cp
    K11 = poly_eval(K, 1)
    assert K11 == Fraction((L + 1) ** 2, 2)
    sq = [Fraction(0)] * (2 * L + 1)
    for p, cp in enumerate(K):
        for q, cq in enumerate(K):
            sq[p + q] += cp * cq
    integral = sum(c * mono_int(p) for p, c in enumerate(sq))
    assert integral == K11
say("   int K_L(1,x)^2 dx = K_L(1,1) = (L+1)^2/2 exactly for L = 1, 2, 5, 10, 20, 30")
etas = np.linspace(0, 2, 801)
for m in range(0, 61):
    vals = eval_legendre(m, 1 + etas)
    assert np.all(np.diff(vals) >= -1e-9 * np.abs(vals[1:]))
    assert np.all(vals >= 1 - 1e-12)
    small = etas <= 1
    assert np.all(vals[small] <= np.exp(3 * m * np.sqrt(etas[small])) * (1 + 1e-12))
say("   P_m is nondecreasing and >= 1 on [1,3], and P_m(1+eta) <= exp(3 m sqrt(eta)) for 0 <= eta <= 1, m = 0..60")

# ---------------------------------------------------------------- 4
say()
say("4. Distance of 1/(2 s^2) from span{1, s, s^3, ..., s^(2L-1)} on [s1, s2]")
s1, s2 = math.sqrt(t_lo), math.sqrt(t_hi)
rho0 = (math.sqrt(s2) + math.sqrt(s1)) / (math.sqrt(s2) - math.sqrt(s1))
say("   example: a=%g, b=%g, sigma=%g, tau=%g: t in [%.6f, %.6f], s in [%.6f, %.6f], rho0 = %.6f"
    % (a_age, b_age, sigma, tau, t_lo, t_hi, s1, s2, rho0))
grid = np.linspace(s1, s2, 4001)
h = 1 / (2 * grid ** 2)
for L in range(1, 7):
    cols = [np.ones_like(grid)] + [grid ** (2 * j + 1) for j in range(L)]
    Phi = np.stack(cols, axis=1)
    sc = np.max(np.abs(Phi), axis=0)
    Phi = Phi / sc
    k = Phi.shape[1]
    # variables: coefficients c (free), e >= 0; minimize e s.t. |h - Phi c| <= e
    A = np.vstack([np.hstack([-Phi, -np.ones((len(grid), 1))]), np.hstack([Phi, -np.ones((len(grid), 1))])])
    bvec = np.concatenate([-h, h])
    res = linprog(np.r_[np.zeros(k), 1.0], A_ub=A, b_ub=bvec,
                  bounds=[(None, None)] * k + [(0, None)], method="highs")
    assert res.status == 0
    lower = rho0 ** (-(2 * L + 1)) / (2 * s2 ** 2)
    say("   L = %d: grid distance %.4e >= lower bound %.4e  (ratio %.1f)" % (L, res.fun, lower, res.fun / lower))
    assert res.fun >= lower

# ---------------------------------------------------------------- 5
say()
say("5. Chebyshev interpolation of t^(-3/2)/2 on [t_lo, t_hi]")
rho1 = (math.sqrt(t_hi) + math.sqrt(t_lo)) / (math.sqrt(t_hi) - math.sqrt(t_lo))
tt = np.linspace(t_lo, t_hi, 20001)
prev = None
for k in (2, 4, 8, 12, 16, 20, 24):
    nodes = np.cos((2 * np.arange(k + 1) + 1) * np.pi / (2 * (k + 1)))
    tn = (t_lo + t_hi) / 2 + (t_hi - t_lo) / 2 * nodes
    cheb = np.polynomial.chebyshev.Chebyshev.fit(nodes, 0.5 * tn ** -1.5, k)
    err = np.max(np.abs(cheb((2 * tt - t_lo - t_hi) / (t_hi - t_lo)) - 0.5 * tt ** -1.5))
    say("   k = %2d: sup error %.3e, err * rho1^k = %.3e" % (k, err, err * rho1 ** k))
say("   rho1 = %.6f" % rho1)

say()
say("All checks passed.")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
