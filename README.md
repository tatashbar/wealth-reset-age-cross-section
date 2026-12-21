# Time Since a Wealth Reset from One Cross-Section: Identification and Minimax Rates

Tohid Atashbar. Version 1.0, 16 December 2026. Not yet peer reviewed.
DOI: https://doi.org/10.5281/zenodo.25305683 (all versions). Version 1.0: https://doi.org/10.5281/zenodo.25305684

## What this is

A paper (`paper/wealth_reset_age.pdf`, with its LaTeX source), the programs behind its checks and its table
(`code/`), and their saved outputs (`results/`).

## Summary

Wealth models with resets (deaths, bankruptcies, new dynasties) tie the cross-section of wealth to the time since
each household's last reset (the age). The paper asks how much one cross-section can reveal about the age. Log
wealth since the reset is a Brownian motion with known volatility sigma, observed with Gaussian noise of variance
tau^2 and only inside a band |Y| <= B; ages lie in a known interval [a, b] with a > 0.

- **Identification.** The law of one censored observation determines the law of the variance tau^2 + sigma^2 U,
  hence the age distribution when sigma and tau are known; when tau is unknown, it determines tau^2 if a is the lower
  end of the age support. Without sigma only sigma^2 U is identified.
- **Known noise variance.** The minimax mean absolute error R_n for the mean age satisfies
  log(1/R_n) between two constant multiples of log n / log log n: slower than any power of n. Without the band,
  the rate is root-n.
- **Unknown noise variance.** With age densities bounded above and below, the minimax error for tau^2 and for the
  mean age is of order (log log n / log n)^2.
- **Clock.** With volatility unknown, a family of drift, volatility and reset-rate paths leaves every
  cross-section unchanged while the cumulative reset rate varies, so repeated cross-sections do not fix the clock.
- **Example.** For ages between 1 and 30 years, sigma = 0.25 and tau = 0.5, no estimator of the mean age has
  worst-case error below 0.54 years with 10^5 observations in the band |Y| <= 1 (0.08 years in |Y| <= 2); these
  bounds use certified upper bounds on the Hellinger distances.

Limits. The model has no drift between resets, a known reset level, bounded ages and known volatility; the rates
concern the mean age and the noise variance, not the age density or the path of reset intensities; constants in
the rates are not specified; the numerical figures are lower bounds for one example. There is no empirical
application. The closest earlier work is on deconvolution and normal mixtures (Fan 1991; Matias 2002; Butucea and
Matias 2005; Meister 2006; Kim 2014; Wu and Yang 2016, 2020); a rate of the same form exp(-c log n / log log n)
appears for local features of Gaussian location mixtures (Nguyen, Le, Bariletto and Ho 2026). The paper applies their methods to a censored scale
mixture that arises in wealth models with resets (Benhabib, Bisin and Zhu 2011; Gabaix, Lasry, Lions and Moll
2016).

## How to run

Python 3.11 with numpy, scipy, mpmath and sympy (`requirements.txt`). From any folder:

    python3 -I code/identities_check.py
    python3 -I code/two_point_example.py
    python3 -I code/unknown_noise_check.py
    python3 -I code/alias_check.py
    python3 -I code/hellinger_bound.py

(On Windows, `py -3 -I` in place of `python3 -I`; give the path to the program.) Each program writes its output to
`results/`; together they take about seven minutes. `code/README.md` gives the output files, the run times and
the statements of the paper that each program supports. No data are read. To rebuild the paper: `pdflatex
wealth_reset_age.tex`, three times, in `paper/`; the reference list is written out in the source, so no
bibliography program is needed.

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Astra 6.3 (OpenAI)
and Claude Fable 5.2 (Anthropic), under the author's direction and step-by-step guidance. The author chose the
problem, directed the work at each stage, decided which results to pursue and set the standards of verification.
Under that direction the AI systems were used to derive and check the proofs, to write the programs, to run the
computations and to draft the text. The author has read the statements of the results and followed the overall
structure of the proofs, but has not checked every argument line by line. The line-by-line verification was
delegated to a second AI system, Claude Fable 5.2, which checked the arguments separately and corrected them where
needed. The author is responsible for the content and for any errors. The results have not yet been peer reviewed.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive
Board, or IMF management.

## Licence

Paper, saved outputs and text: CC BY 4.0. Programs: MIT License. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *Time Since a Wealth Reset from One Cross-Section: Identification and Minimax Rates.* Version 1.0, 16 December 2026. https://doi.org/10.5281/zenodo.25305683 (all versions); https://github.com/tatashbar/wealth-reset-age-cross-section.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
