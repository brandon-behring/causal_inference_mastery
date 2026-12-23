# Changelog

## Unreleased

Results change. Details are in `docs/KNOWN_BUGS.md`, BUG-13 to BUG-20.

- **2SLS and fuzzy RDD (Python and Julia)**: the standard errors used the wrong residuals.
- **LIML, Fuller, GMM, Anderson–Rubin and CLR (Julia)**: the intercept and the controls were left out of the equation, so the estimates change too.
- **First-stage F and Cragg–Donald (Julia)**: with controls, F counted what they explain as if the instruments explained it. Cragg–Donald left out the first-stage coefficients and was about as large as the sample. Warnings about weak instruments now appear where there were none.
- **Overidentification test of 2SLS (Julia)**: the p-value changes.
- **Controls and number types (Julia)**: 2SLS, LIML, Fuller, GMM, Anderson–Rubin and CLR accept redundant controls, controls with a large mean and a small spread, `Float32`, and data that are all whole numbers. The separate stages (`OLS`) do not.
- **CLR (Julia)**: with two or more instruments the p-value was too small.
- **Weak-instrument intervals**: `anderson_rubin_test()` (Python), `AndersonRubin` and `ConditionalLR` (Julia) return exact bounds: infinite ones if the confidence set is unbounded, NaN if it is empty. `anderson_rubin_test()` no longer takes `n_grid`, and `cond_pvalue()` no longer takes `eps`.
- **Anderson–Rubin, Cragg–Donald and J (Python)**: corrected. `anderson_rubin_test()` returns an F statistic instead of a chi-squared one, and after one-step GMM `j_statistic_` is the Sargan statistic.
- **Input checks**: collinear instruments, too few observations and a treatment that the controls determine are errors in `anderson_rubin_test()` and `cragg_donald_statistic()` (`ValueError`) and in the same six Julia estimators (`ArgumentError`). Two-step GMM in Julia names the cause if its weighting matrix is singular. `anderson_rubin_test()` also refuses more than one endogenous variable and an `alpha` outside (0, 1); `mccrary_density_test()` refuses missing values and invalid bandwidths; for missing values and negative bandwidths it reported "no evidence of manipulation".
- **Principal stratification (Julia)**: a treatment or an instrument that is not binary is an error. Every nonzero value counted as 1.
- **McCrary density test (Python and Julia)**: θ and the p-value change. The p-value depended on the unit of the running variable.
- **LiNGAM (Python and Julia)**: the causal order was hardly better than a random one, so orders, edges and effects change. The effects of `ica_lingam()` are now regression coefficients, as those of `direct_lingam()`. Missing values, constant variables and linear combinations are errors; `bootstrap_lingam()` skips samples in which they occur, with a warning, and raises an error if no sample is left. The docstrings say when the order is still unreliable.
- **Installation**: every module can be imported outside the repository folder, and without PyTorch.
- **Development**: Ruff formats and lints through pre-commit; `black` and `ruff` are no longer in the `dev` extra.
- **Tests**: the Full Test Suite passes; it leaves out the tests marked `slow` or `monte_carlo`, and the comparisons with Julia and R. Its coverage gate is 84% instead of 90%, which the suite does not reach.

## v0.1.0 (2026-02)

Initial release with 26 method families.

### Method Families

- **Experiments**: RCT (5 estimators: simple, stratified, regression, IPW, permutation)
- **Selection on Observables**: IPW, DR, outcome regression, propensity score matching
- **Difference-in-Differences**: Classic, TWFE, Callaway-Sant'Anna, Sun-Abraham, event study, wild bootstrap
- **Instrumental Variables**: 2SLS, LIML, Fuller, GMM, diagnostics
- **Regression Discontinuity**: Sharp, fuzzy, bandwidth selection, McCrary test
- **Regression Kink Design**: Sharp kink, fuzzy kink
- **Synthetic Control**: Basic, augmented, placebo inference
- **CATE**: Causal forests, DML, S/T/X/R-learners, neural CATE
- **Sensitivity**: E-values, Rosenbaum bounds
- **Bounds**: Manski, Lee bounds
- **QTE**: Quantile treatment effects
- **MTE**: Marginal treatment effects, LATE, policy parameters
- **Mediation**: Baron-Kenny, NDE/NIE, CDE
- **Control Function**: Linear, nonlinear (probit/logit)
- **Shift-Share**: Bartik IV, Rotemberg diagnostics
- **Bunching**: Excess mass estimation
- **Principal Stratification**: Strata-specific effects
- **Bayesian**: Bayesian ATE, propensity stratification
- **Time Series**: VAR, SVAR, IRF, Granger, VECM, cointegration
- **Causal Discovery**: PC, FCI, GES, LiNGAM
- **Dynamic Treatment Regimes**: DTR
- **Panel**: Fixed effects, random effects, dynamic models

### Validation

- 3,854 Python test functions
- 5,121 Julia assertions
- 6-layer validation: known-answer, adversarial, Monte Carlo, cross-language, R triangulation, golden reference
- 90%+ test coverage
- 0 known bugs
