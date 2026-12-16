# Programs for "Time Since a Wealth Reset from One Cross-Section"

Python 3.11 with numpy, scipy, mpmath and sympy. Each program runs from any folder in isolated mode
(`python3 -I code/<name>.py`, or the full path to the program) and writes its printed output to `results/`.
Assertions must be enabled (do not use `python -O`): the programs stop if a checked statement fails. No data are
read; the simulations use fixed seeds, so every run gives the same output (two runs gave identical files). Run
times are wall times of one run on a desktop computer.

Theorems, propositions and lemmas are those of the paper (they are numbered separately).

| Program | Time | Output | What it gives |
|---|---|---|---|
| `identities_check.py` | 5 s | `results/identities_check.out` | Lemma 2 (Taylor coefficients of the band density equal precision moments) at 50 digits; Lemma 3 (dual polynomials D_{N,r} and the bound (N+1)4^(N+1)) in exact rational arithmetic for N <= 20; Lemma 7 (Christoffel test polynomial: exact integral identity for L <= 30, P_m >= 1 and increasing on [1,3], growth bound, m <= 60); Lemma 4(b) (lower bound on the distance of 1/(2t) from span{1, t^(1/2), ..., t^(L-1/2)}, compared with a grid linear program, L <= 6); Lemma 4(a) (geometric decay of Chebyshev truncation errors) |
| `two_point_example.py` | 25 s | `results/two_point_example.out` | Table 1: for L = 1..10, two age laws on [1,30] that share L precision moments and differ most in mean age (linear program), the Hellinger distance of one censored observation in 40-digit arithmetic, and Le Cam lower bounds for n = 10^3..10^6 and bands 1 and 2 |
| `unknown_noise_check.py` | 2 min | `results/unknown_noise_check.out` | Theorem 3: the two worlds of the lower bound for L = 2..14 in 80-digit arithmetic (moment matching, bounded relative interior correction, negligible change of E[V], mean-age gap, Hellinger distance); the endpoint rule of the upper bound with exact moments for L up to 40 (L^2 times the endpoint error stays below 7) |
| `hellinger_bound.py` | 4 min | `results/hellinger_bound.out` | Table 1 with exact rational weights for the pairs and certified upper bounds on the squared Hellinger distances (Taylor bound with remainder on 2000 to 3000 cells, 50 digits); the table entries are these bounds, rounded down |
| `alias_check.py` | 10 s | `results/alias_check.out` | Proposition 1: symbolic check of q/f for the sech density and of the Fourier invariance identity, Monte Carlo with two clocks, the point-reset Laplace case; Lemma 1 by simulation |

## Notes

- The linear programs of `identities_check.py` are solved on a grid; a grid value is never larger than the true
  distance, so the comparison with the lower bound of Lemma 4(b) is conservative.
- The figures of Table 1 are lower bounds for one example. The pairs come from a linear program in floating point,
  but `hellinger_bound.py` makes their weights exact rationals (so they are admissible pairs) and bounds the
  Hellinger distances from above, so the entries are valid lower bounds; they are rounded down.
