"""Checks for Theorem 3 (unknown noise variance), in 80-digit arithmetic.

Part A (lower bound construction in the proof of Theorem 3). World 1 has noise variance tau1^2 and the uniform age
law on [a, b]; world 2 has tau2^2 = tau1^2 - eps with eps = c0 / L^2. In precision space both laws have
density psi(t) = 1/(2 sigma^2 (b - a) t^2) on their supports; world 2 removes the strip [alpha1, alpha2),
adds the strip (beta1, beta2] and corrects the interior J = [alpha2, beta1] by
    r(t) = - int K_W(t, y) nu_s(dy),
where K_W is the reproducing kernel of W = span{1, t^(1/2), ..., t^(L-1/2)} in L^2(J). The program
checks that the difference of the two precision laws annihilates W, reports the relative size of the
interior correction (it must stay bounded when eps L^2 is fixed), the difference in E[V] (it must be
negligible against eps), the difference in mean age, and the squared Hellinger distance between the
laws of one censored observation.

Part B (upper bound in the proof of Theorem 3). With exact moments of world 1, the endpoint rule of the paper
(smallest grid point theta with S_theta <= threshold) is applied without sampling noise; the
program reports L^2 |theta_hat - t_hi|, which must stay bounded.

Run: python3 -I unknown_noise_check.py   (writes ../results/unknown_noise_check.out)
"""
import os

import mpmath as mp
import numpy as np
from scipy.special import eval_legendre

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "unknown_noise_check.out")
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


mp.mp.dps = 80
a, b, sigma, B = mp.mpf(1), mp.mpf(30), mp.mpf("0.25"), mp.mpf(2)
tau1sq = mp.mpf("0.25")
tau_lo_sq, tau_hi_sq = mp.mpf("0.1"), mp.mpf("0.4")
s2 = sigma ** 2
cpsi = 1 / (2 * s2 * (b - a))  # psi(t) = cpsi / t^2


def tmap(tausq, u):
    return 1 / (2 * (tausq + s2 * u))


def int_pow(p, lo, hi):
    """int_lo^hi t^p dt."""
    if p == -1:
        return mp.log(hi / lo)
    return (hi ** (p + 1) - lo ** (p + 1)) / (p + 1)


say("Example: ages in [1, 30], sigma = 0.25, tau1^2 = 0.25, prior tau^2 in [0.1, 0.4], band B = 2")
say()
say("Part A: two worlds with tau^2 differing by eps = c0/L^2, c0 = 0.02")
say("  L   max|W-moment of difference|  sup|r|/psi   sup|r|/psi/(eps L^2)  dE[V]/eps     dM (years)   H^2 censored")
c0 = mp.mpf("0.02")
# 80-point Gauss-Legendre rule on [-1, 1] in 40-digit arithmetic (the integrands are entire functions)
with mp.workdps(40):
    _xs = [mp.mpf(x_) for x_ in mp.polyroots(mp.taylor(lambda z: mp.legendre(80, z), 0, 80)[::-1], maxsteps=200, extraprec=200)]
    _ws = [2 / ((1 - x_ ** 2) * mp.diff(lambda z: mp.legendre(80, z), x_) ** 2) for x_ in _xs]
    gl_nodes = (_xs, _ws)
for L in (2, 4, 6, 8, 10, 12, 14):
    eps = c0 / L ** 2
    tau2sq = tau1sq - eps
    al1, be1 = tmap(tau1sq, b), tmap(tau1sq, a)
    al2, be2 = tmap(tau2sq, b), tmap(tau2sq, a)
    pw = [mp.mpf(0)] + [mp.mpf(j) + mp.mpf(1) / 2 for j in range(L)]  # powers spanning W
    nW = len(pw)
    G = mp.matrix(nW, nW)
    for i in range(nW):
        for k in range(nW):
            G[i, k] = int_pow(pw[i] + pw[k], al2, be1)
    # moments of the strip measure nu_s against the basis of W
    ms = [cpsi * (int_pow(p - 2, be1, be2) - int_pow(p - 2, al1, al2)) for p in pw]
    coef = mp.lu_solve(G, mp.matrix(ms))
    coef = [-coef[i] for i in range(nW)]  # r(t) = sum coef_i t^pw_i on J

    def r(t):
        return mp.fsum(c * t ** p for c, p in zip(coef, pw))

    # moments of the full difference nu = nu_s + r dt against arbitrary powers
    def nu_mom(p):
        return cpsi * (int_pow(p - 2, be1, be2) - int_pow(p - 2, al1, al2)) + mp.fsum(
            c * int_pow(p + q, al2, be1) for c, q in zip(coef, pw))

    mism = max(abs(nu_mom(p)) for p in pw)
    grid = [al2 + (be1 - al2) * i / 400 for i in range(401)]
    rel = max(abs(r(t)) * t ** 2 / cpsi for t in grid)
    dEV = nu_mom(-1) / 2
    dM = (dEV + eps) / s2
    # censored Hellinger distance through the moment series of the difference
    mom1 = [cpsi * int_pow(j + mp.mpf(1) / 2 - 2, al1, be1) for j in range(120)]
    momd = [nu_mom(j + mp.mpf(1) / 2) for j in range(120)]

    def dens(y, mom):
        y2 = -y * y
        term, tot = mp.mpf(1), mp.mpf(0)
        for j in range(120):
            tot += term * mom[j]
            term *= y2 / (j + 1)
        return tot / mp.sqrt(mp.pi)

    with mp.workdps(40):
        gx_, gw_ = gl_nodes
        ys = [B / 2 * (x_ + 1) for x_ in gx_]
        p1s = [dens(y, mom1) for y in ys]
        ds = [dens(y, momd) for y in ys]
        inner = 2 * B / 2 * mp.fsum(w_ * (d_ / (mp.sqrt(p_) + mp.sqrt(p_ + d_))) ** 2
                                     for w_, p_, d_ in zip(gw_, p1s, ds))
        dcens = -2 * B / 2 * mp.fsum(w_ * d_ for w_, d_ in zip(gw_, ds))
        c1 = 1 - 2 * B / 2 * mp.fsum(w_ * p_ for w_, p_ in zip(gw_, p1s))
    H2 = inner + (dcens / (mp.sqrt(c1) + mp.sqrt(c1 + dcens))) ** 2
    say("  %2d  %.2e                    %.4f      %.4f              %.2e     %.5f      %.3e"
        % (L, float(mism), float(rel), float(rel / (eps * L ** 2)), float(dEV / eps), float(dM), float(H2)))
    assert mism < mp.mpf(10) ** -50
    assert rel < 1

say()
say("Part B: population endpoint rule, world 1 (tau^2 = 0.25)")
T_lo = 1 / (2 * (tau_hi_sq + s2 * b))
T_hi = 1 / (2 * (tau_lo_sq + s2 * a))
th_min = 1 / (2 * (tau_hi_sq + s2 * a))
al1, be1 = tmap(tau1sq, b), tmap(tau1sq, a)
Cmu = cpsi / T_lo ** mp.mpf(1.5)  # sup of the density of mu = sqrt(t) * psi(t) over [T_lo, T_hi]
say("  true endpoint t_hi = %s" % mp.nstr(be1, 10))
say("  L   threshold      theta_hat        L^2 |theta_hat - t_hi|")


gx, gw = np.polynomial.legendre.leggauss(400)
tq = (float(al1) + float(be1)) / 2 + (float(be1) - float(al1)) / 2 * gx
wq = gw * (float(be1) - float(al1)) / 2
mq = np.sqrt(tq) * float(cpsi) / tq ** 2  # density of mu = sqrt(t) psi(t) on the support of world 1
fT_lo, fT_hi, fth_min, fbe1 = float(T_lo), float(T_hi), float(th_min), float(be1)
for L in (2, 4, 8, 12, 16, 20, 30, 40):
    K11 = (L + 1) ** 2 / 2

    def S(theta):
        x = (2 * tq - fT_lo - theta) / (theta - fT_lo)
        Kx = sum((2 * m + 1) / 2 * eval_legendre(m, x) for m in range(L + 1))
        return float(np.sum(wq * mq * (Kx / K11) ** 2))

    thr = 2 * float(Cmu) * (fT_hi - fT_lo) / (L + 1) ** 2
    step = (fT_hi - fth_min) / (50 * L ** 2)
    theta = fth_min
    while S(theta) > thr and theta < fT_hi:
        theta += step
    theta = min(theta, fT_hi)
    say("  %2d  %.4e     %.6f         %.4f" % (L, thr, theta, L ** 2 * abs(theta - fbe1)))

say()
say("All checks passed.")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
