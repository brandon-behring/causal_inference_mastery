# Architecture

## Package Structure

```
src/causal_inference/
├── rct/                  # Randomized experiments (5 estimators)
├── observational/        # IPW, DR, outcome regression
├── psm/                  # Propensity score matching
├── did/                  # DiD, Callaway-Sant'Anna, Sun-Abraham, event study
├── iv/                   # 2SLS, LIML, Fuller, GMM, diagnostics
├── rdd/                  # Sharp/fuzzy RDD, bandwidth selection
├── rkd/                  # Regression kink design
├── scm/                  # Synthetic control methods
├── cate/                 # Causal forests, DML, meta-learners
├── sensitivity/          # E-values, Rosenbaum bounds
├── bounds/               # Manski, Lee bounds
├── qte/                  # Quantile treatment effects
├── mte/                  # Marginal treatment effects
├── mediation/            # Baron-Kenny, NDE/NIE
├── control_function/     # Linear, nonlinear CF
├── shift_share/          # Bartik IV, Rotemberg diagnostics
├── bunching/             # Excess mass estimation
├── principal_stratification/  # Strata-specific effects
├── bayesian/             # Bayesian ATE, propensity
├── timeseries/           # VAR, SVAR, IRF, Granger, VECM
├── discovery/            # PC, FCI, GES, LiNGAM
├── dtr/                  # Dynamic treatment regimes
├── panel/                # Panel data methods
├── dynamic/              # Dynamic effects
├── selection/            # Heckman selection
├── utils/                # Variance estimators, helpers
├── data/                 # Example datasets
└── evaluation/           # Diagnostics utilities
```

## Design Principles

### 1. Test-First Development

Every estimator starts with known-answer tests before implementation.

### 2. Consistent Interface

Most methods are functions that take NumPy arrays and return a dictionary:

```python
result = did_2x2(y, treated, post, unit)
# result["estimate"], result["se"], result["p_value"], result["ci_lower"], result["ci_upper"]
```

The IV and RDD estimators are classes:

```python
iv = TwoStageLeastSquares().fit(y, d, z)
# iv.coef_, iv.se_, iv.p_values_, iv.ci_
```

### 3. No Silent Failures

Invalid inputs raise explicit `ValueError` or `TypeError` with diagnostic information. A quantity that does not exist, such as a bound of an empty confidence set, is returned as NaN.

### 4. Pure Functions Where Possible

The functions keep no state. The classes take their configuration at init, compute in `fit()` and store the results in attributes whose names end in `_`.

### 5. Cross-Language Parity

Python and Julia implementations are compared on the same data. {doc}`validation` gives the tolerances and the present state.

## Scale

| Metric | Value |
|--------|-------|
| Python LOC | 54,333 |
| Julia LOC | 43,566 |
| Total LOC | 97,899 |
| Method families | 25 |
| Python test functions | 4,223 |
| Julia assertions | 5,225 |
| Test coverage | 84%+ |
