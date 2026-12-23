# Repository Metrics

**Generated**: 2026-12-22 10:56
**Generator**: `scripts/update_metrics.py`

---

## Test Counts

| Metric | Count |
|--------|-------|
| Python test functions (`def test_*`) | 4,223 |
| Julia test assertions (`@test`) | 5,225 |
| Total test assertions | 9,448 |
| Pytest collected (actual runnable) | 4,389 |
| Collection errors | 0 |

---

## Source Line Counts

| Language | Directory | Lines (non-empty) |
|----------|-----------|-------------------|
| Python | `src/` | 54,333 |
| Julia | `julia/src/` | 43,566 |
| **Total** | | **97,899** |

---

## Method Families (25)

- `bayesian`
- `bounds`
- `bunching`
- `cate`
- `control_function`
- `did`
- `discovery`
- `dtr`
- `dynamic`
- `iv`
- `mediation`
- `mte`
- `observational`
- `panel`
- `principal_stratification`
- `psm`
- `qte`
- `rct`
- `rdd`
- `rkd`
- `scm`
- `selection`
- `sensitivity`
- `shift_share`
- `timeseries`

---

## Methodology

- **Python tests**: `grep -rE "^\s*def test_" tests/`
- **Julia assertions**: `grep -rE "@test\s" julia/test/`
- **Source lines**: Non-empty lines in `.py` and `.jl` files
- **Method families**: Directories in `src/causal_inference/` with implementation files

---

## Usage

Regenerate this file:
```bash
python scripts/update_metrics.py --output
```

Check metrics without writing:
```bash
python scripts/update_metrics.py
```
