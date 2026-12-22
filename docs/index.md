# Causal Inference Mastery

**Rigorous causal inference implementation in Python and Julia — 25 method families, 97K+ lines, 6-layer validation.**

A research-grade library covering the full spectrum of causal inference methods, from randomized experiments to causal discovery. Its tests compare the estimators with known answers, Monte Carlo simulations, the Julia implementations and R; {doc}`validation` gives the state of each layer.

## At a Glance

::::{grid} 3
:gutter: 3

:::{grid-item-card} 26 Method Families
:link: method-selection
:link-type: doc

RCT, DiD, IV, RDD, SCM, CATE, time series, Bayesian, and more.
:::

:::{grid-item-card} 6-Layer Validation
:link: validation
:link-type: doc

Known-answer → Adversarial → Monte Carlo → Cross-language → R triangulation → Golden reference.
:::

:::{grid-item-card} 97K+ Lines
:link: architecture
:link-type: doc

54K Python + 44K Julia, 4,209 test functions, 84%+ coverage.
:::
::::

## Quick Example

**Classic 2x2 Difference-in-Differences**

```python
import numpy as np
from causal_inference.did import did_2x2

# 100 units, each observed before and after. Half of them are treated; the true effect is 2.
rng = np.random.default_rng(0)
unit = np.repeat(np.arange(100), 2)
post = np.tile([0, 1], 100)
treated = (unit < 50).astype(int)
y = 5 + post + 2 * treated * post + rng.normal(size=100)[unit] + rng.normal(size=200)

result = did_2x2(y, treated, post, unit)
print(f"Effect: {result['estimate']:.2f}")
print(f"95% interval: {result['ci_lower']:.2f} to {result['ci_upper']:.2f}")
```

```text
Effect: 1.73
95% interval: 1.18 to 2.28
```

## Method Families

| Category | Methods |
|----------|---------|
| **Experiments** | RCT (simple, stratified, regression-adjusted, IPW, permutation) |
| **Selection on Observables** | IPW, DR, TMLE, propensity score matching |
| **Natural Experiments** | DiD, RDD, RKD, synthetic control |
| **Endogeneity** | IV (2SLS, LIML, Fuller, GMM), control function, shift-share |
| **Heterogeneous Effects** | CATE (causal forests, DML, meta-learners), QTE, MTE |
| **Sensitivity & Bounds** | E-values, Rosenbaum bounds, Manski bounds, Lee bounds |
| **Advanced** | Mediation, time series (VAR, SVAR, IRF), panel, dynamic treatment regimes |
| **Specialized** | Bayesian, causal discovery (PC, FCI), bunching, principal stratification |

```{toctree}
:maxdepth: 2
:caption: Getting Started

getting-started
method-selection
```

```{toctree}
:maxdepth: 2
:caption: User Guide

user-guide/rct
user-guide/observational
user-guide/matching
user-guide/did
user-guide/iv
user-guide/rdd
user-guide/synthetic-control
user-guide/cate
user-guide/sensitivity
user-guide/time-series
user-guide/discovery
user-guide/advanced
```

```{toctree}
:maxdepth: 2
:caption: Reference

validation
architecture
```

```{toctree}
:maxdepth: 2
:caption: API Reference

api/index
api/rct
api/observational
api/psm
api/did
api/iv
api/rdd
api/rkd
api/scm
api/cate
api/sensitivity
api/bounds
api/qte
api/mte
api/mediation
api/control-function
api/shift-share
api/bunching
api/principal-strat
api/bayesian
api/timeseries
api/discovery
api/dtr
api/panel
api/utils
```

```{toctree}
:maxdepth: 1
:caption: Project

changelog
glossary
troubleshooting
```
