"""Every registered benchmark calls a function that exists, with arguments it accepts."""

import inspect

import pytest

from benchmarks.methods import IMPLEMENTED_FAMILIES, get_all_benchmarks

REGISTRY = get_all_benchmarks()
SMALL = {
    "n": 200,
    "n_units": 30,
    "n_control": 8,
    "n_periods": 8,
    "n_regions": 30,
    "n_industries": 5,
    "n_trees": 8,
    "n_bootstrap": 20,
    "n_repetitions": 1,
    "n_warmup": 0,
}


def test_every_family_has_benchmarks():
    """get_all_benchmarks() returns an empty dict for a module it cannot import."""
    assert [family for family in IMPLEMENTED_FAMILIES if not REGISTRY[family]] == []


@pytest.mark.benchmark
@pytest.mark.parametrize(
    ("family", "method"), [(f, m) for f, methods in REGISTRY.items() for m in methods]
)
def test_benchmark_runs(family, method):
    """The benchmark returns a timing at a small sample size."""
    benchmark = REGISTRY[family][method]
    accepted = inspect.signature(benchmark).parameters

    result = benchmark(**{k: v for k, v in SMALL.items() if k in accepted})

    assert result.family == family
    assert result.median_time_ms > 0
