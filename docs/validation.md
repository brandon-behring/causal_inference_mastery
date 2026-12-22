# 6-Layer Validation Architecture

The tests of causal-inference-mastery have six layers. The code on this page is schematic: it shows the pattern, not the interface.

## Layer 1: Known-Answer Validation

Hand-calculated results for simple cases. The estimator must reproduce exact values.

```python
# Example: DiD 2x2 with known ATE = 2.0
result = estimator.fit(known_data)
assert abs(result.ate - 2.0) < 1e-10
```

**Coverage**: All 25 method families.

## Layer 2: Adversarial Testing

Edge cases and boundary conditions:

- Single observation (n=1)
- All treated / all control
- NaN and missing values
- Perfect collinearity
- Zero variance
- Extreme outliers

**Purpose**: Ensure graceful failure with informative error messages, not silent wrong answers.

## Layer 3: Monte Carlo Validation

Statistical validation via repeated simulation (500–5000 runs):

- **Bias**: Mean estimate should converge to true parameter
- **Coverage**: 95% CI should contain true parameter ~95% of the time
- **Type I error**: Rejection rate under null should be ~5% at α=0.05
- **Power**: Rejection rate under alternative should increase with n

```python
@pytest.mark.monte_carlo
def test_did_coverage():
    """95% CI should contain true ATE ~95% of the time."""
    hits = sum(run_simulation() for _ in range(1000))
    assert 0.92 < hits / 1000 < 0.98  # Allow Monte Carlo noise
```

## Layer 4: Cross-Language Validation

The Python and Julia implementations are compared on the same data. The tolerance depends on the comparison: a relative 1e-10 in some, 1% to 30% in most, up to 50% in a few.

**State** (December 2026): of 341 comparison tests 223 pass, 115 fail and 3 are skipped; [#14](https://github.com/brandon-behring/causal_inference_mastery/issues/14) lists the causes. No workflow runs them.

## Layer 5: R Triangulation

These tests compare with established R packages (e.g., `fixest`, `rdrobust`, `AER`, `grf`):

```python
def test_iv_matches_r():
    """2SLS should match R's AER::ivreg to 6 decimals."""
    python_result = TwoStageLeastSquares().fit(data)
    r_result = run_r_ivreg(data)
    assert abs(python_result.coefficient - r_result) < 1e-6
```

**State**: They run only where R, `rpy2` and the R packages are installed, and no workflow runs them. The comparisons for MTE, QTE, VAR and VECM are always skipped, because of a missing import ([#14](https://github.com/brandon-behring/causal_inference_mastery/issues/14)).

## Layer 6: Golden Reference

Frozen JSON test results that never change. Any change in output triggers a test failure.

```python
def test_golden_reference():
    result = estimator.fit(canonical_data)
    expected = load_golden("iv_2sls_canonical.json")
    assert result.to_dict() == expected
```

**Coverage**: 35 tests of frozen results.

## Validation Metrics

| Metric | Target | Current |
|--------|--------|---------|
| Test functions | — | 4,209 |
| Julia assertions | — | 5,213 |
| Coverage | ≥ 84% | 84.8% |
| Monte Carlo tests that pass | 227 | 205 |
| Python–Julia comparisons that pass | 341 | 223 |
| Known bugs | 0 | [open issues](https://github.com/brandon-behring/causal_inference_mastery/issues?q=is%3Aissue+is%3Aopen+label%3Atracked) |

## Test Markers

```bash
# Everything but the long simulations
pytest tests/ -n auto -m "not slow and not monte_carlo"

# One part at a time: --no-cov, because a part alone does not reach the coverage gate
pytest tests/validation/monte_carlo --no-cov
pytest tests/validation/cross_language --no-cov   # needs Julia and juliacall
pytest tests/validation/r_triangulation --no-cov  # needs R and rpy2
```
