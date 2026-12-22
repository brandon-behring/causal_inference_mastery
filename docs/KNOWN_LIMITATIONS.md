# Known Limitations

Test xfails, expected limitations, and edge cases in causal_inference_mastery.

**See also**: [METHODOLOGICAL_CONCERNS.md](METHODOLOGICAL_CONCERNS.md) for addressed methodological issues.

---

## Summary

| Category | Count | Severity |
|----------|-------|----------|
| xfail tests | 7 | Expected |
| Edge cases | 5 | Documented |

---

## xfail Tests (Expected Failures)

### RCT: Single Observation Groups

**Location**: `tests/validation/adversarial/test_simple_ate_adversarial.py`

**Tests** (6 xfails):
- `test_minimum_sample_n2`
- `test_very_small_sample_n3`
- `test_extreme_imbalance_n1_n999`
- `test_extreme_imbalance_n999_n1`
- `test_tiny_sample_huge_variance`
- `test_extreme_imbalance_with_outlier`

**Issue**: When n1=1 or n0=1, variance calculation produces NaN due to ddof causing df≤0.

**Why xfail**: This is a fundamental statistical limitation. With a single observation, sample variance is undefined. The estimator correctly computes the point estimate, but SE is meaningless.

**Recommendation**: Use at least n=2 per group for valid inference.

---

### PSM: Limited Overlap

**Location**: `tests/validation/monte_carlo/test_monte_carlo_psm.py`

**Test**: `test_psm_limited_overlap_n200`

**Issue**: With extreme propensity separation, PSM coverage drops to 31%. CIs are underconservative.

**Why xfail**: PSM fundamentally relies on overlap. When propensity scores are highly separated, matching becomes unreliable. This is expected behavior, not a bug.

**Reference**: Decision documented in Session 7 (PSM Monte Carlo).

---

## Differences Between Python and Julia

### Standard Errors of LIML and Fuller

**Location**: `tests/validation/cross_language/test_python_julia_iv.py`

**Issue**: The estimates agree to a relative 1e-8. The standard errors use two textbook formulas: Julia the k-class form, as `linearmodels` does, Python the 2SLS form. With strong instruments they differ by less than 2%. With weak ones neither is better throughout:

| Coverage of the 95% interval (4,000 samples, n = 500) | k-class (Julia) | 2SLS form (Python) |
|---|---|---|
| LIML, one weak instrument | 96.6% | 96.6% |
| Fuller-1, one weak instrument | 91.2% | 96.9% |
| LIML, five instruments, F ≈ 3 | 92.8% | 85.7% |
| Fuller-1, five instruments, F ≈ 3 | 90.0% | 83.7% |

**Recommendation**: With weak instruments use the Anderson–Rubin interval.

---

### Power of the McCrary Test

See CONCERN-22 in METHODOLOGICAL_CONCERNS.md. When 10% of the observations are added just above the cutoff, Python's version needs about 2,000 observations to reject in three samples of four; Julia's needs fewer than 1,000.

---

### McCrary Test with a Long Tail or a Discrete Running Variable

**Issue**: The bins on each side reach from the cutoff to the most extreme observation. A long tail makes them wide, and both versions then report a jump in a smooth density: with 4,000 lognormal observations and the cutoff at the median, Python rejects 26% of samples and Julia 60%. A discrete running variable leaves bins empty, or fills them unevenly. With whole numbers from −10 to 10 and the cutoff at 0, Python rejects 37% of samples of 50 observations, 88% of 100, and every sample from 200 on; Julia ignores empty bins and rejects at most 8%. With whole numbers from −50 to 50 both go wrong: with 100 to 20,000 observations, Python rejects 4 to 41% of samples and Julia 10 to 91%.

A bandwidth of your own does not help: it changes the level in ways that the standard error does not follow (rates in CONCERN-22).

**Recommendation**: Restrict the running variable to a window around the cutoff before the test, or use R's `rddensity`. For a discrete running variable, use a test made for it.

---

## Edge Cases (Documented Behavior)

### Perfect Separation in Propensity Model

**Behavior**: Raises `ValueError("Perfect separation detected")`

**Why**: When treatment perfectly predicted by covariates, propensity scores become 0 or 1. IPW weights become infinite. Estimation is impossible.

**Test**: `tests/validation/adversarial/test_ipw_observational_adversarial.py::TestPerfectConfounding`

---

### High-Dimensional Covariates

**Behavior**: May trigger perfect separation or overfitting

**Why**: With p/n > 0.2, logistic regression can overfit. Regularization helps but doesn't eliminate the issue.

**Test**: `tests/validation/adversarial/test_ipw_observational_adversarial.py::TestHighDimensionalCovariates`

**Recommendation**: Keep p/n < 0.2 or use regularized propensity estimation.

---

### Cluster SE with Few Clusters

**Behavior**: Warning issued when clusters < 30

**Why**: Cluster-robust SE requires many clusters for reliable inference. With few clusters, SE is biased downward.

**Tracking**: CONCERN-13 in METHODOLOGICAL_CONCERNS.md

---

### TWFE with Staggered Adoption

**Behavior**: Warning issued when using TWFE with heterogeneous treatment timing

**Why**: TWFE produces biased estimates when treatment effects vary and timing is staggered. Uses Callaway-Sant'Anna or Sun-Abraham instead.

**Tracking**: CONCERN-11 (CRITICAL) in METHODOLOGICAL_CONCERNS.md

---

### Weak Instruments

**Behavior**: Warning when first-stage F < 10 (rule of thumb)

**Why**: Weak instruments cause biased 2SLS estimates toward OLS. LIML/Fuller are more robust but not immune.

**Tracking**: CONCERN-16 (CRITICAL) in METHODOLOGICAL_CONCERNS.md

---

## Cross-Language Skip Conditions

All cross-language tests have `skipif` conditions:
- Skip if `pyjulia` not installed
- Skip if Julia environment not configured

This allows Python tests to run independently of Julia.

---

## Test Counts by Category

| Suite | Total | Pass | xfail | Skip | Fail |
|-------|-------|------|-------|------|------|
| Python, as the Full Test Suite runs it | 3,318 | 3,243 | 7 | 68 | 0 |
| Python–Julia comparison (`tests/validation/cross_language`) | 344 | 230 | 0 | 3 | 111 |
| Julia (`julia/test`), runs: one for each folder with a runner, one for each other file | 62 | 50 | – | – | 12 |

The failures of the last two rows, which no workflow for pull requests runs, are listed in
[#14](https://github.com/brandon-behring/causal_inference_mastery/issues/14).

---

*Last updated: 2026-12-22*
