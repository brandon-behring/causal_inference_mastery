# Repository Metrics

**Generated**: 2026-12-22 09:31
**Generator**: `scripts/update_metrics.py`

---

## Test Counts

| Metric | Count |
|--------|-------|
| Python test functions (`def test_*`) | 4,209 |
| Julia test assertions (`@test`) | 5,213 |
| Total test assertions | 9,422 |
| Pytest collected (actual runnable) | 4,350 |
| Collection errors | 0 |

---

## Source Line Counts

| Language | Directory | Lines (non-empty) |
|----------|-----------|-------------------|
| Python | `src/` | 54,363 |
| Julia | `julia/src/` | 43,576 |
| **Total** | | **97,939** |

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
