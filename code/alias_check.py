"""Checks for Proposition 2 (repeated cross-sections do not fix the clock) and Lemma 1 (hazard).

1. Symbolic: for f = a sech(a x)/pi, q = f + b f' - (v/2) f'' satisfies
   q/f = 1 + a^2 v/2 - a b tanh(ax) - a^2 v tanh(ax)^2  >=  1 - a|b| - a^2 v/2,
   and q integrates to one.
2. Symbolic: in Fourier terms, the law at operational time s of the restarted process started from f,
   e^{-s} f*N(bs, vs) + int_0^s e^{-r} q*N(br, vr) dr, equals f (Section 6).
3. Monte Carlo: two clocks h = 0.1 and h = 0.2 (cumulative reset intensity 0.3 and 0.6 over three
   years) give the same cross-section; Kolmogorov-Smirnov distance to f is reported.
4. Point resets: Brownian motion with variance v h and resets to zero at rate h has the Laplace
   stationary law with rate sqrt(2/v), whatever h (symbolic check of the stationary equation).
5. Lemma 1: simulated ages since the last event of an inhomogeneous Poisson process agree with
   theta f(u) / (1 - theta F(u)) = r(T - u).

Run: python3 -I alias_check.py   (writes ../results/alias_check.out); fixed seeds.
"""
import math
import os

import numpy as np
import sympy as sp

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "alias_check.out")
lines = []


def say(s=""):
    print(s)
    lines.append(s)


# ---------------------------------------------------------------- 1
x, a, b, v, xi, s, r = sp.symbols("x a b v xi s r", real=True)
apos = sp.Symbol("a", positive=True)
f = apos * sp.sech(apos * x) / sp.pi
q = f + b * sp.diff(f, x) - v / 2 * sp.diff(f, x, 2)
ratio = sp.simplify((q / f).rewrite(sp.tanh))
u = sp.Symbol("u")
target = 1 + apos ** 2 * v / 2 - apos * b * u - apos ** 2 * v * u ** 2
diff = sp.simplify(ratio - target.subs(u, sp.tanh(apos * x)))
say("1. q/f - (1 + a^2 v/2 - a b tanh - a^2 v tanh^2) simplifies to: %s" % diff)
assert diff == 0
# numerical spot checks of integral one
for (aa, bb, vv) in ((1, 0.3, 0.5), (2, -0.2, 0.1), (0.5, 1.0, 1.5)):
    fn = sp.lambdify(x, q.subs({apos: aa, b: bb, v: vv}), "mpmath")
    import mpmath as mp
    val = mp.quad(fn, [-mp.inf, 0, mp.inf])
    say("   a=%g, b=%g, v=%g: integral of q = %s; a|b| + a^2 v/2 = %g" % (aa, bb, vv, mp.nstr(val, 15), aa * abs(bb) + aa ** 2 * vv / 2))
    assert abs(val - 1) < 1e-12
# minimum of 1 + a^2 v/2 - a b u - a^2 v u^2 over u in [-1,1] is attained at u = +-1 (concave in u)
say("   the minimum over u in [-1,1] of the concave quadratic is 1 - a|b| - a^2 v/2 (attained at u = sign(b))")

# ---------------------------------------------------------------- 2
fh = sp.Function("fh")(xi)
psi = sp.I * b * xi - v * xi ** 2 / 2
qh = fh * (1 - psi)  # Fourier transform of q, with fhat(xi) = int e^{i xi x} f(x) dx
law = fh * sp.exp(-s) * sp.exp(s * psi) + qh * sp.integrate(sp.exp(-r) * sp.exp(r * psi), (r, 0, s), conds="none")
res = sp.simplify(law - fh)
say()
say("2. Fourier transform of the law at operational time s minus fhat: %s" % res)
assert res == 0

# ---------------------------------------------------------------- 3
say()
say("3. Monte Carlo with f = sech(x)/pi, b = 0.2, v = 0.6 (|b| + v/2 = 0.5 < 1)")
rng = np.random.default_rng(20261217)
bb, vv, T, n = 0.2, 0.6, 3.0, 400000


def sample_f(m):
    # inverse CDF of sech(x)/pi: F(x) = (2/pi) arctan(e^x)
    return np.log(np.tan(np.pi * rng.random(m) / 2))


def sample_q(m):
    # rejection from f: q/f <= 1 + v/2 + |b| (crude bound)
    out = np.empty(0)
    bound = 1 + vv / 2 + abs(bb)
    while out.size < m:
        y = sample_f(2 * m)
        t = np.tanh(y)
        acc = rng.random(2 * m) * bound <= 1 + vv / 2 - bb * t - vv * t ** 2
        out = np.concatenate([out, y[acc]])
    return out[:m]


def F_sech(z):
    return 2 / np.pi * np.arctan(np.exp(z))


for h in (0.1, 0.2):
    Hs = h * T
    # operational time Hs: with probability e^{-Hs} no restart; otherwise last restart r ago, r ~ Exp(1) truncated
    no = rng.random(n) < math.exp(-Hs)
    X = np.empty(n)
    k = int(no.sum())
    X[no] = sample_f(k) + bb * Hs + math.sqrt(vv * Hs) * rng.standard_normal(k)
    m = n - k
    U = rng.random(m)
    rr = -np.log(1 - U * (1 - math.exp(-Hs)))  # time since last restart, conditional on a restart
    X[~no] = sample_q(m) + bb * rr + np.sqrt(vv * rr) * rng.standard_normal(m)
    Xs = np.sort(X)
    ecdf = np.arange(1, n + 1) / n
    ks = np.max(np.abs(ecdf - F_sech(Xs)))
    say("   h = %.1f (cumulative intensity %.1f): KS distance to f = %.5f (n = %d; 1.36/sqrt(n) = %.5f)"
        % (h, Hs, ks, n, 1.36 / math.sqrt(n)))

# ---------------------------------------------------------------- 4
say()
xp = sp.Symbol("x", positive=True)
hh, vp = sp.symbols("h v", positive=True)
kap = sp.sqrt(2 / vp)
lap = kap / 2 * sp.exp(-kap * xp)
eq = sp.simplify(hh * (vp / 2 * sp.diff(lap, xp, 2) - lap))
say("4. Point resets: h (v/2 p'' - p) for the Laplace density on x > 0 simplifies to %s;" % eq)
say("   the density integrates to one and has a kink at 0 whose flux jump equals the reset inflow h:")
jump = sp.simplify(-hh * vp / 2 * 2 * sp.diff(lap, xp).subs(xp, 0))
say("   flux into 0 from both sides = %s" % jump)
assert eq == 0 and sp.simplify(jump - hh) == 0

# ---------------------------------------------------------------- 5
say()
say("5. Lemma 1: inhomogeneous Poisson resets on the window [T-b, T-a], T = 40, a = 1, b = 30")
Tm, aa_, bb_ = 40.0, 1.0, 30.0


def rate(c):
    return 0.03 + 0.02 * np.sin(c / 5.0)


m = 400000
# simulate by thinning on the window of calendar time [T-b, T-a]
ages = np.full(m, np.nan)
rmax = 0.05
t0 = np.full(m, Tm - bb_)
alive = np.ones(m, bool)
while alive.any():
    idx = np.where(alive)[0]
    t0[idx] += rng.exponential(1 / rmax, idx.size)
    out = t0[idx] > Tm - aa_
    alive[idx[out]] = False
    keep = idx[~out]
    acc = rng.random(keep.size) * rmax <= rate(t0[keep])
    ages[keep[acc]] = Tm - t0[keep[acc]]  # later events overwrite: age since the last one
theta_hat = np.mean(~np.isnan(ages))
uu = np.array([2.0, 5.0, 10.0, 20.0])
cum = lambda lo, hi: 0.03 * (hi - lo) - 0.1 * (np.cos(hi / 5.0) - np.cos(lo / 5.0))
theta = 1 - math.exp(-cum(Tm - bb_, Tm - aa_))
say("   theta: simulated %.4f, exact %.4f" % (theta_hat, theta))
A = ages[~np.isnan(ages)]
for u0 in uu:
    Fu = np.mean(A <= u0)
    du = 0.25
    fu = np.mean((A > u0 - du) & (A <= u0 + du)) / (2 * du)
    say("   u = %4.1f: theta f/(1 - theta F) = %.4f, r(T-u) = %.4f" % (u0, theta * fu / (1 - theta * Fu), rate(Tm - u0)))

say()
say("All checks passed.")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8", newline="\n") as fh_:
    fh_.write("\n".join(lines) + "\n")
