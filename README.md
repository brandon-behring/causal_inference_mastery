# Causal Inference Mastery

[![CI](https://github.com/brandon-behring/causal_inference_mastery/actions/workflows/ci.yml/badge.svg)](https://github.com/brandon-behring/causal_inference_mastery/actions/workflows/ci.yml)
[![Full Tests](https://github.com/brandon-behring/causal_inference_mastery/actions/workflows/full-test.yml/badge.svg)](https://github.com/brandon-behring/causal_inference_mastery/actions/workflows/full-test.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Coverage 84%+](https://img.shields.io/badge/coverage-84%25+-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**97,000+ lines of production-quality causal inference code** in Python and Julia, with 6-layer validation and a companion textbook.

---

## Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Example: Difference-in-Differences](#example-difference-in-differences)
- [Methods Implemented](#methods-implemented)
- [Validation Architecture](#validation-architecture)
- [Project Structure](#project-structure)
- [Book](#book)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

Dual-language (Python + Julia) implementations of 25 causal inference method families, built from first principles.

| Metric | Value |
|--------|-------|
| Python source lines | 54,333 |
| Julia source lines | 43,566 |
| **Total source lines** | **97,899** |
| Python test functions | 4,223 |
| Julia test assertions | 5,225 |
| Method families | 25 |
| Known bugs | [open issues](https://github.com/brandon-behring/causal_inference_mastery/issues?q=is%3Aissue+is%3Aopen+label%3Atracked) |

### Design Principles

1. **Test-First Development** — All tests written before implementation
2. **Known-Answer Validation** — Hand-calculated expected values
3. **Monte Carlo Validation** — 500-5000 run simulations confirm statistical properties
4. **Cross-Language Validation** — Python and Julia are compared on the same data
5. **Research-Grade Quality** — 84%+ test coverage, rigorous documentation

---

## Quick Start

```bash
git clone https://github.com/brandon-behring/causal_inference_mastery.git
cd causal_inference_mastery

# Python
python -m venv venv && source venv/bin/activate
pip install -e ".[dev]"
pytest tests/ -n auto -m "not slow and not monte_carlo"  # without the long simulations

# Julia
cd julia/
julia --project -e "using Pkg; Pkg.instantiate()"
julia --project test/runtests.jl  # some of these tests fail: issue 14
```

---

## Example: Difference-in-Differences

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

Staggered adoption, with the estimator of Callaway and Sant'Anna:

```python
import numpy as np
from causal_inference.did import callaway_santanna_ate, create_staggered_data

# 90 units over 6 periods: treated from period 2, from period 4 or never. The true effect is 2.
rng = np.random.default_rng(0)
unit, time = np.repeat(np.arange(90), 6), np.tile(np.arange(6), 90)
start = np.repeat([2, 4, np.inf], 30)
treated = time >= start[unit]
y = 0.5 * time + 2 * treated + rng.normal(size=540)

data = create_staggered_data(y, treated.astype(int), time, unit, start)
result = callaway_santanna_ate(data, random_state=0)
print(f"Effect: {result['att']:.2f}")
```

```text
Effect: 2.21
```

---

## Methods Implemented

### Python Implementation (25 Method Families)

| Phase | Method Family | Status | Key Features |
|-------|--------------|--------|--------------|
| 1 | **RCT** | ✅ Complete | ATE, IPW, stratified, permutation, regression-adjusted |
| 2 | **Observational** | ✅ Complete | IPW, DR, outcome regression |
| 3 | **PSM** | ✅ Complete | Nearest neighbor, Abadie-Imbens variance, balance diagnostics |
| 4 | **DiD** | ✅ Complete | Classic 2x2, TWFE, Callaway-Sant'Anna, Sun-Abraham, event study |
| 5 | **IV** | ✅ Complete | 2SLS, LIML, GMM, AR/CLR weak instrument tests |
| 6 | **RDD** | ✅ Complete | Sharp, fuzzy, bandwidth (IK, CCT approx), McCrary density test |
| 7 | **SCM** | ✅ Complete | Basic, augmented, placebo inference, donor diagnostics |
| 8 | **CATE** | ✅ Complete | Causal forest, DML, meta-learners, neural CATE |
| 9 | **Sensitivity** | ✅ Complete | E-value, Rosenbaum bounds |
| 10 | **RKD** | ✅ Complete | Sharp kink, fuzzy kink, bandwidth selection |
| 11 | **Bunching** | ✅ Complete | Excess mass, counterfactual estimation |
| 12 | **Selection** | ✅ Complete | Heckman two-step, MLE |
| 13 | **Bounds** | ✅ Complete | Manski bounds, Lee bounds |
| 14 | **Mediation** | ✅ Complete | Baron-Kenny, causal mediation |
| 15 | **Time Series** | ✅ Complete | VAR, SVAR, IRF, Granger, VECM, cointegration |
| + | **Additional** | ✅ Complete | QTE, MTE, principal stratification, shift-share, panel |

### Julia Implementation (Cross-Language Parity)

All major method families implemented with cross-language validation tests.
See `julia/src/` for implementations and `julia/test/` for validation.

---

## Project Structure

```
causal_inference_mastery/
├── src/causal_inference/          # Python modules
│   ├── rct/                       # RCT estimators
│   ├── observational/             # IPW, DR, outcome regression
│   ├── psm/                       # Propensity score matching
│   ├── did/                       # Difference-in-differences
│   ├── iv/                        # Instrumental variables
│   ├── rdd/                       # Regression discontinuity
│   ├── scm/                       # Synthetic control
│   ├── cate/                      # Treatment effect heterogeneity
│   ├── timeseries/                # VAR, SVAR, IRF, Granger
│   └── [15 more families...]      # See docs/METRICS_CURRENT.md
├── julia/                         # Julia implementation
│   ├── src/                       # Julia modules
│   └── test/                      # Julia tests
├── tests/                         # Python test suite
│   ├── test_*/                    # Method-specific tests
│   └── validation/                # 4-layer validation
│       ├── monte_carlo/           # Statistical simulations
│       ├── adversarial/           # Edge case tests
│       ├── cross_language/        # Python ↔ Julia parity
│       └── audit/                 # Bug exposure tests
├── docs/                          # Documentation (70+ files)
│   ├── KNOWN_BUGS.md              # Bug tracking
│   ├── METRICS_CURRENT.md         # Verified metrics
│   ├── METHODOLOGICAL_CONCERNS.md # Implementation notes
│   └── plans/                     # Session plans
├── book/                          # LaTeX textbook (1MB PDF)
│   ├── main.tex                   # Book source
│   ├── chapters/                  # 7 parts (LaTeX)
│   └── main.pdf                   # Compiled book
├── scripts/                       # Automation
│   └── update_metrics.py          # Metrics generator
└── benchmarks/                    # Performance testing
```

---

## Validation Architecture (6 Layers)

| Layer | Name | Purpose | Status |
|-------|------|---------|--------|
| 1 | Known-Answer | Hand-calculated expected values | ✅ VERIFIED |
| 2 | Adversarial | Edge cases, boundary conditions | ✅ VERIFIED |
| 3 | Monte Carlo | 500-5000 run simulations | ⚠️ PARTIAL (205 of 227 tests pass, [#14](https://github.com/brandon-behring/causal_inference_mastery/issues/14)) |
| 4 | Cross-Language | Python ↔ Julia parity | ⚠️ PARTIAL (230 of 344 tests pass, [#14](https://github.com/brandon-behring/causal_inference_mastery/issues/14)) |
| 5 | R Triangulation | External reference | ⚠️ PARTIAL (10/25 families) |
| 6 | Golden Reference | Frozen JSON results | ✅ ACTIVE (35 tests) |

---

## Quality Standards

### Test Coverage
- Modules: **84%+** (enforced by the Full Test Suite)
- Collection errors: **0**

### Validation Requirements

Before any method is considered complete:
- All Python tests pass
- All Julia tests pass
- Known-answer validation passes
- Monte Carlo: bias within method-specific thresholds
- Monte Carlo: coverage 93-97%
- Cross-language agreement (rtol < 1e-10)

---

## Development Workflow

### Test-First Cycle

1. **Write tests** with known answers (tests should FAIL)
2. **Implement** function to pass tests
3. **Run tests** until passing
4. **Validate** with Monte Carlo
5. **Cross-validate** Julia and Python
6. **Document** with proofs and notebooks
7. **Commit** with meaningful message

### Git Workflow

```bash
# Run quality checks
pre-commit run ruff-format --all-files
pre-commit run ruff-check --all-files
pytest tests/ -n auto -m "not slow and not monte_carlo"

# Commit
git add .
git commit -m "feat(method): Description"
```

---

## Book

A comprehensive LaTeX book accompanies this codebase:

**Causal Inference Mastery: A Computational Approach**

| Part | Topics |
|------|--------|
| 1. Foundations | Potential outcomes, identification, estimation |
| 2. Selection on Observables | IPW, matching, doubly robust |
| 3. Selection on Unobservables | IV, control function |
| 4. Natural Experiments | DiD, RDD, SCM |
| 5. Advanced Methods | CATE, heterogeneous effects |
| 6. Implementation | Computational approaches |
| 7. Time Series | VAR, SVAR, causal discovery |

**Location**: `book/main.pdf` (compiled), `book/chapters/` (LaTeX source)

---

## References

- Imbens & Rubin (2015) — *Causal Inference for Statistics, Social, and Biomedical Sciences*
- Angrist & Pischke (2009) — *Mostly Harmless Econometrics*
- Cunningham (2021) — *Causal Inference: The Mixtape*

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, code style, and PR guidelines.

---

## License

MIT License — Brandon Behring (2024-2026)

See [LICENSE](LICENSE) for details.
