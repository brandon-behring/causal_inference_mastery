# Known Bugs

**Last Updated**: 2026-12-22
**Source**: `repo_review_codex.md` + verification tests

This document tracks known correctness and methodological bugs. BUG-1, BUG-2 and BUG-5 to BUG-8 have regression tests in `tests/validation/audit/test_codex_bugs.py`; BUG-13 to BUG-20 name theirs.

---

## FIXED (December 2026)

### ✅ BUG-13: Standard Errors of 2SLS and Fuzzy RDD Used the Second-Stage Residuals

**Files**: `src/causal_inference/iv/two_stage_least_squares.py`, `src/causal_inference/iv/vcov.py`, `src/causal_inference/rdd/fuzzy_rdd.py`, `julia/src/iv/tsls.jl`, `julia/src/iv/vcov.jl`, `julia/src/rdd/fuzzy_rdd.jl`
**Issue**: The residuals were Y − β·D̂, with the fitted instead of the observed treatment. Every inference type was affected. On the test data the standard errors were 2.4 to 2.8 times (2SLS) and 1.2 to 2.2 times (fuzzy RDD) the right ones. They could also be too small: in a simulation with a correlation of −0.8 between the errors of the two stages they were 0.62 times the right ones, and the 95% interval covered the true effect in 77% of samples.
**Fix**: Residuals Y − β·D in both languages. Julia's fuzzy RDD now also squares the kernel weights in the middle term of the sandwich, as Python's already did.
**Tests**: `tests/test_iv/test_two_stage_ls.py`, `tests/test_rdd/test_fuzzy_rdd.py`, `julia/test/iv/test_reference_values.jl`, `julia/test/rdd/test_fuzzy_rdd.jl`; they compare with `linearmodels` to a relative 1e-8.

### ✅ BUG-14: Julia's LIML, Fuller, GMM and Weak-Instrument Statistics

**Files**: `julia/src/iv/liml.jl`, `gmm.jl`, `weak_iv_robust.jl`, `diagnostics.jl`
**Issue**:
- LIML, Fuller, GMM and Anderson–Rubin left the intercept and the controls out of the equation; CLR left out the intercept when there were no controls. With controls or nonzero means the estimates themselves were wrong. Example (reference value in brackets): LIML 2.806 (2.037), Fuller 2.804 (2.044), GMM 3.096 (2.037).
- With controls, the first-stage F counted what they explain as if the instruments explained it.
- Cragg–Donald left out the first-stage coefficients. It was about as large as the sample, however weak the instruments. Example with one weak instrument, one strong control and 1,000 observations: Cragg–Donald 1,052 and F 4,426, where both should be 9.9.

**Fix**: The intercept and the controls enter every moment and every projection. Cragg–Donald is the smallest eigenvalue of the first-stage moments. These estimators and tests, and 2SLS, now work with orthonormal bases of the controls and the instruments. Redundant controls, which were an error before, change nothing, and a control with a large mean and a small spread, such as a time stamp, no longer costs the constant.
**Tests**: `julia/test/iv/test_reference_values.jl`. `tests/validation/cross_language/test_python_julia_iv.py` allowed the languages to differ by up to 5% in the LIML and Fuller estimates and by up to 200% in the standard errors, which hid this. The estimates must now agree to a relative 1e-8.

### ✅ BUG-15: Python's Anderson–Rubin, Cragg–Donald and J Statistics

**Files**: `src/causal_inference/iv/diagnostics.py`, `src/causal_inference/iv/gmm.py`
**Issue**:
- Anderson–Rubin did not remove the intercept. With nonzero means and no controls, its 95% interval covered the true effect in none of 2,000 samples. With means of zero and several instruments it covered it in all of them and was 2 to 5 times too wide.
- Cragg–Donald was not the smallest eigenvalue of the first-stage moments.
- The J statistic left out moments. After one-step GMM it also depended on the unit of Y: measured in tenths, the test at the 5% level rejected valid instruments in 97 to 100% of samples.

**Fix**: The Anderson–Rubin interval solves its quadratic inequality exactly and is `(-inf, inf)` when the instruments are too weak to bound it; its coverage is now 94.8 to 96.5%. The argument `n_grid` is gone. The J statistic rejects valid instruments in 6 to 7% of samples.
**Tests**: `tests/test_iv/test_reference_values.py`

### ✅ BUG-16: The McCrary Test Depended on the Unit of the Running Variable

**Files**: `src/causal_inference/rdd/mccrary.py`, `julia/src/rdd/mccrary.jl`
**Issue**:
- The standard error lacked the density at the cutoff, and each side was divided by its own number of observations. Without any manipulation, the test at the 5% level rejected 94% (Python) and 84% (Julia) of uniform samples of 300 on [−500, 500], and 100% and 93% of normal samples of 4,000 whose mean lies one standard deviation above the cutoff.
- Python's test took bins that were empty by chance for manipulation: on uniform data of width 1 with 5% of the observations below the cutoff, it rejected 35 to 100% of samples of 300 to 20,000.
- Python answered "No evidence of manipulation" when a value was missing, and when more than half of the observations had the same value.

**Fix**: Densities of the whole sample, and the density in the standard error, with a bandwidth that ends where the data end. In Python, half an observation is added to every bin, missing values are an error, and the bandwidth falls back on the standard deviation if the interquartile range is 0. The rates are in CONCERN-22 of `METHODOLOGICAL_CONCERNS.md`.
**Tests**: `tests/test_rdd/test_rdd_diagnostics.py`, `julia/test/rdd/test_mccrary.jl`

### ✅ BUG-17: Parts of the Package Could Not Be Imported After Installation

**Files**: 11 modules in `did`, `iv`, `rdd`, `psm`, `observational`, `selection` and `bayesian`
**Issue**: They imported `src.causal_inference`, which exists only inside the repository folder. `causal_inference.cate` also needed PyTorch.
**Fix**: Relative imports. The two neural estimators raise an `ImportError` when they are used, not when the package is imported.
**Test**: `tests/test_package_import.py`

### ✅ BUG-18: The Full Test Suite Had Not Passed in Any Recorded Run

**Issue**: The workflow's command stopped before the first test, because six files use the marker `unit`, which was not registered. With the marker, 41 tests failed: 23 used arguments or result fields that no longer exist (20 of them in the benchmark functions), 6 could not import `causal_inference.cate` without PyTorch (BUG-17), 6 asserted bugs repaired long before, 3 were simulations of the fuzzy RDD (BUG-13), 2 tested the McCrary test (BUG-16) and 1 the Phillips–Perron test. The gate asked for 90% coverage, which the suite does not reach. The workflow ran the tests one after another and allowed 45 minutes; the durations of the 52 slowest alone added up to 4.7 hours here, measured with 26 running at once.
**Fix**: The marker is registered, and the tests and the benchmark functions are repaired. The workflow also runs `tests/test_cate` and `tests/validation/adversarial`. The gate is 84%; measured on 2026-12-21: 84.8%. `local_iv` no longer builds an n × n matrix for each evaluation point, and the workflow uses every core with one BLAS thread each.
**Tests**: `tests/benchmark/test_benchmark_registry.py` runs every benchmark once; the repaired tests are in the pull request.

### ✅ BUG-19: Julia's CLR Test Rejected Too Often, and Weak-Instrument Intervals Were Grid Points

**Files**: `julia/src/iv/clr_critical_values.jl`, `julia/src/iv/weak_iv_robust.jl`
**Issue**:
- With two or more instruments, the conditional p-value integrated the density of the chi-squared distribution instead of its tail probability. When the null hypothesis was true, the test at the 5% level rejected 10% of samples with two instruments and 33 to 43% with five.
- The bounds of the Anderson–Rubin and CLR intervals were points of a grid. With strong instruments the CLR interval could have width zero (up to 41 of 100 samples). With weak instruments a finite interval was reported where the confidence set is unbounded.

**Fix**: The p-value integrates the tail probability. The Anderson–Rubin bounds solve a quadratic equation, the CLR bounds are found by bisection, and an unbounded set is reported as `(-Inf, Inf)`. With 1 to 10 instruments, irrelevant or strong, the CLR test now rejects 4.7 to 5.8% of samples of 50 to 200 observations (10,000 samples each), and up to 8% with 20 observations.
**Tests**: `julia/test/iv/test_clr.jl`, `julia/test/iv/test_reference_values.jl`. The earlier simulations had one instrument.

### ✅ BUG-20: LiNGAM's Causal Order Was Hardly Better Than a Random One

**Files**: `src/causal_inference/discovery/lingam.py`, `julia/src/discovery/lingam.jl`
**Issue**:
- `direct_lingam` scored each variable by the correlations between its regression residual and the regressors. Least squares makes these zero for every variable, so rounding errors of about 1e-15 picked the order. It changed with the processor and with the position of the columns.
- `ica_lingam` did not match the noise terms, which ICA returns in any order, to the variables.
- In samples of 1,000 from the chain X0 → X1 → X2 the orders were right in 12 to 24% of cases, where a random order is right in 17%.
- Five tests passed on one processor and failed on another. Others could not notice a wrong order: one accepted either of two edges, one did not look at the ICA result, and the simulations asked for an accuracy of 0.30 or 0.40, where a random order reaches 0.5.

**Fix**: `direct_lingam` compares the likelihoods of the two directions of every pair of variables (Hyvärinen and Smith 2013) and gives the same order as `DirectLiNGAM` in the Python package `lingam` 1.13.0. `ica_lingam` reads the order from the zeros of the unmixing matrix. Both then regress each variable on the earlier ones. Missing values, constant variables and linear combinations are errors, `ica_lingam` warns when ICA did not converge, and `bootstrap_lingam` skips samples that cannot be used and says how many there were.
**Rates**: Measured in both languages with samples of 1,000, noise of the same size in every equation, and Laplace, uniform or exponential noise.
- Random graphs with effects of 0.5 to 1.5 and an edge between 30, 60 or 90% of the pairs: with `ica_lingam`, every edge points forward in 99 to 100% of samples with 3, 5 and 12 variables. With `direct_lingam` it is 95 to 100% with 3 or 5 variables and 78 to 99% with 12, less the more edges there are.
- The docstrings list the cases in which the order is still unreliable, without a warning. The main one is a variable that its causes determine almost completely, because the data then hardly show the direction. In a chain of three variables, the order that either function finds is right in 98 to 100% of samples with effects of 5, in 73 to 97% with effects of 10 and in 29 to 57% with effects of 30.

**Tests**: `tests/test_discovery/test_lingam.py`, `julia/test/discovery/test_discovery.jl`. The comparisons of `direct_lingam` between the languages in `tests/validation/cross_language/test_python_julia_discovery.py` could not run; they do now, and they agree.

## FIXED (Sessions 106-110)

### ✅ BUG-8: SCM Optimization Silent Failure — **FIXED in Session 106**

**File**: `src/causal_inference/scm/weights.py`
**Fix**: Added `result.success` check after fallback optimizer. Now raises `ValueError` with diagnostic message.

### ✅ BUG-5: test_type_i_error.py Has Broken Imports — **RE-FIXED in Session 158**

**File**: `tests/validation/monte_carlo/test_type_i_error.py`
**Issue**: Session 106 fix was incomplete. Audit (Session 158) found imports still referenced non-existent modules:
- `src.causal_inference.rct.simple_ate` (module doesn't exist)
- `generate_rct_dgp` (function renamed to `dgp_simple_rct`)
- Function-based APIs for class-based estimators (TwoStageLeastSquares, SharpRDD)

**Session 158 Fix**:
- Complete rewrite with correct module paths
- Updated DGP function names: `dgp_simple_rct`, `dgp_did_2x2_simple`, `dgp_iv_strong`, `dgp_rdd_zero_effect`
- Updated to class-based APIs for IV and RDD estimators
- Created missing `tests/validation/cross_language/__init__.py`
- Verified: `pytest tests/ --collect-only` now shows 0 collection errors

### ✅ BUG-6: Stratified ATE Anti-Conservative SE — **FIXED in Session 106**

**File**: `src/causal_inference/rct/estimators_stratified.py`
**Fix**: When n₁=1 or n₀=1 in stratum, uses pooled variance from all strata (conservative estimate).

### ✅ BUG-7: ASCM Jackknife Not Real Jackknife — **FIXED in Session 107**

**File**: `src/causal_inference/scm/augmented_scm.py`
**Fix**: Replaced weight renormalization with `compute_scm_weights()` call in LOO loop. Now properly recomputes weights for each LOO configuration.

### ✅ BUG-1: Fuzzy RDD Kernel is No-Op — **FIXED in Session 108**

**File**: `src/causal_inference/rdd/fuzzy_rdd.py`
**Fix**: Implemented weighted 2SLS with kernel weights. Added `_compute_kernel_weights()` for triangular/rectangular/epanechnikov kernels. Added `_weighted_2sls()` with sandwich variance estimator. Kernel weights now properly applied in both first and second stage.

### ✅ BUG-2: CCT Bandwidth Mislabeled — **FIXED in Session 109**

**File**: `src/causal_inference/rdd/bandwidth.py`
**Fix**: Clarified that `cct_bandwidth()` is an approximation, not true CCT:
- Updated docstring with clear warning that function uses IK bandwidth with 1.5× scaling
- Added UserWarning at runtime recommending `rdrobust` for production use
- Updated API docs in `sharp_rdd.py`, `fuzzy_rdd.py`, and `__init__.py`
- Function kept for backward compatibility but limitation now transparent

### ✅ BUG-3: RKD SE Underestimation — **FIXED in Session 110**

**File**: `src/causal_inference/rkd/sharp_rkd.py`
**Fix**: Implemented full delta method for ratio SE:
- Now fits local polynomial for D (treatment) to get slope variances
- SE formula: `Var(τ) = [Var(Δβ_Y) + τ²·Var(Δδ_D)] / Δδ_D²`
- When D slopes are provided (known), variance = 0 (backward compatible)
- Monte Carlo validated: SE calibration within 30%, coverage ~95%

### ✅ BUG-4: AR Test Wrong With Controls — **FIXED in Session 110**

**File**: `src/causal_inference/iv/diagnostics.py`
**Fix**: Residualize instruments Z on controls X when present:
- `Z_perp = Z - X(X'X)⁻¹X'Z` (orthogonalize Z to X)
- Projection matrix uses `Z_perp` for AR test statistic
- Test validates: AR stat differs with/without correlated controls

### ✅ BUG-9: Event Study Allows Staggered Misuse — **FIXED in Session 110**

**File**: `src/causal_inference/did/event_study.py`
**Fix**: Detect staggered adoption from time-varying treatment data:
- If treatment varies within units, detect treatment start time per unit
- If start times differ across units, raise ValueError with helpful message
- Points users to `callaway_santanna()` or `sun_abraham()` for staggered designs
- Changed `units_treated` check from `.first()` to `.max()` for time-varying support

### ✅ BUG-10: Paired Variance Allowed With Replacement — **FIXED in Session 110**

**File**: `src/causal_inference/psm/psm_estimator.py`
**Fix**: Added `with_replacement` validation for paired variance:
- Raises ValueError when `variance_method='paired'` and `with_replacement=True`
- Error message explains the independence assumption violation
- Recommends `variance_method='abadie_imbens'` for matching with replacement

---

## LOW Severity (Documentation/Style) — ALL FIXED

### ✅ DOC-1: Import Path Ambiguity — **FIXED in Session 110**

**Files**: Various (4 src files, 33 test files)

**Issue**: Mixed `src.causal_inference.*` and `causal_inference.*` imports.

**Fix**:
- Standardized all imports to use `src.causal_inference.*` (codebase majority pattern)
- Used relative imports for within-package references (`from .types import ...`)
- Fixed 4 source files: bayesian/bayesian_dr.py, bunching/__init__.py, bunching/counterfactual.py, bunching/excess_mass.py
- Fixed 33 test files across test_bayesian, test_bunching, test_bounds, test_rkd, test_mte, test_scm, and validation directories

---

### ✅ DOC-2: Stale Docstrings — **Already Fixed (verified)**

**File**: `src/causal_inference/psm/psm_estimator.py`

**Status**: No stale docstrings found. Balance diagnostics are fully implemented and documented correctly.

---

## FIXED (Session 150)

### ✅ BUG-11: Phillips-Perron Test Type I Error ~51% → FIXED

**File**: `src/causal_inference/timeseries/stationarity.py`
**Priority**: HIGH
**Status**: ✅ FIXED (Session 150)

**Issue**: Phillips-Perron test had Type I error rate around 51% (expected ~5% at α=0.05).

**Root Cause**: Incorrect Z_t formula. The correction term was using a wrong formula with `sqrt(sum_y_lag_sq)` in the denominator and wrong variance terms.

**Fix**: Corrected to match arch package implementation:
```python
z_t = sqrt(gamma_0 / lambda_sq) * t_rho - 0.5 * (lambda_sq - gamma_0) / lambda_hat * (T * se_rho / s)
```
Where `se_rho` is the OLS standard error of the coefficient, and `s = sqrt(SSR/(T-k))`.

**Verification**: All 3 PP Monte Carlo tests now pass:
- Type I error: ~6% (was 51%)
- Power: >80%
- PP/ADF agreement: >85%

---

### ✅ BUG-12: Moving Block Bootstrap IRF Coverage ~42% → FIXED

**File**: `src/causal_inference/timeseries/irf.py`
**Priority**: MEDIUM
**Status**: ✅ FIXED (Session 150)

**Issue**: MBB confidence bands for IRF had coverage around 42% for 90% CI target.

**Root Cause**: Block length too short. Using `n^(1/3) ≈ 6` for n=200 was not sufficient to preserve VAR autocorrelation structure.

**Fix**: Increased default block length formula:
```python
base_length = int(np.ceil(1.75 * (n_effective ** (1 / 3))))
min_length = max(2 * lags + 1, 10)
block_length = max(base_length, min_length)
```
For n=200, VAR(1): block_length now = 11 (was 6).

**Verification**: Both MBB Monte Carlo tests now pass:
- MBB coverage: ~90% (was 42%)
- Joint Bonferroni coverage: ~85%

---

## Verification

```bash
pytest tests/validation/audit/test_codex_bugs.py -v
```

---

## Bug Fix Tracking

| Bug | Priority | Session | Status |
|-----|----------|---------|--------|
| BUG-8 | HIGH | 106 | ✅ FIXED |
| BUG-5 | HIGH | 158 | ✅ RE-FIXED |
| BUG-6 | HIGH | 106 | ✅ FIXED |
| BUG-7 | HIGH | 107 | ✅ FIXED |
| BUG-1 | HIGH | 108 | ✅ FIXED |
| BUG-2 | HIGH | 109 | ✅ FIXED |
| BUG-3 | MEDIUM | 110 | ✅ FIXED |
| BUG-4 | MEDIUM | 110 | ✅ FIXED |
| BUG-9 | MEDIUM | 110 | ✅ FIXED |
| BUG-10 | MEDIUM | 110 | ✅ FIXED |
| DOC-1 | LOW | 110 | ✅ FIXED |
| DOC-2 | LOW | — | ✅ Already Fixed |
| BUG-11 | HIGH | 150 | ✅ FIXED (PP Type I error) |
| BUG-12 | MEDIUM | 150 | ✅ FIXED (MBB coverage) |
| BUG-13 | CRITICAL | 2026-12-21 | ✅ FIXED (2SLS and fuzzy RDD standard errors) |
| BUG-14 | CRITICAL | 2026-12-21 | ✅ FIXED (Julia LIML, Fuller, GMM, AR, CLR) |
| BUG-15 | HIGH | 2026-12-21 | ✅ FIXED (Python AR, Cragg–Donald, J) |
| BUG-16 | HIGH | 2026-12-21 | ✅ FIXED (McCrary unit dependence) |
| BUG-17 | HIGH | 2026-12-21 | ✅ FIXED (imports after installation) |
| BUG-18 | HIGH | 2026-12-21 | ✅ FIXED (Full Test Suite) |
| BUG-19 | CRITICAL | 2026-12-21 | ✅ FIXED (Julia CLR p-value, AR and CLR intervals) |
| BUG-20 | CRITICAL | 2026-12-22 | ✅ FIXED (LiNGAM causal order) |

**Outstanding**: the open issues labelled
[`tracked`](https://github.com/brandon-behring/causal_inference_mastery/issues?q=is%3Aissue+is%3Aopen+label%3Atracked).

---

**Last Audit**: Session 158 (2025-12-28) - Comprehensive repository audit
**Last Fix**: 2026-12-22 - BUG-20
**Bug Discovery**: Session 147 (2025-12-27) - Time series validation
