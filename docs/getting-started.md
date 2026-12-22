# Getting Started

## Installation

```bash
pip install -e .
```

### Optional Extras

```bash
# Bayesian methods (PyMC, ArviZ)
pip install -e ".[bayesian]"

# R triangulation (rpy2)
pip install -e ".[r-triangulation]"

# Development tools
pip install -e ".[dev]"
```

## Quick Example: Difference-in-Differences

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

## Quick Example: Instrumental Variables

```python
import numpy as np
from causal_inference.iv import TwoStageLeastSquares

# The confounder u moves both the treatment d and the outcome y. The true effect of d is 2.
rng = np.random.default_rng(0)
z = rng.normal(size=(500, 2))
u = rng.normal(size=500)
d = z @ [0.5, 0.5] + u + rng.normal(size=500)
y = 2 * d + 3 * u + rng.normal(size=500)

iv = TwoStageLeastSquares().fit(y, d, z)
print(f"Effect: {iv.coef_[0]:.2f} (standard error {iv.se_[0]:.2f})")
print(f"First-stage F: {iv.first_stage_f_stat_:.1f}")
```

```text
Effect: 1.95 (standard error 0.21)
First-stage F: 58.9
```

## Choosing a Method

Use the {doc}`method-selection` guide to find the right estimator for your research question. Key decision factors:

1. **Is treatment randomized?** → RCT estimators
2. **Can you assume selection on observables?** → IPW, DR, matching
3. **Is there a natural experiment?** → DiD, RDD, IV, SCM
4. **Do you need heterogeneous effects?** → CATE methods (causal forest, DML)
5. **Sensitivity analysis required?** → E-values, Rosenbaum bounds

## Next Steps

- {doc}`method-selection` — Decision tree for choosing methods
- {doc}`validation` — How the estimators are tested, and what passes
- {doc}`user-guide/did` — DiD tutorial (most common method)
- {doc}`api/index` — Full API reference
