"""Benchmarks for Sensitivity Analysis Methods.

Methods benchmarked:
- e_value: VanderWeele-Ding E-value for unmeasured confounding
- rosenbaum_bounds: Rosenbaum sensitivity bounds
"""

from __future__ import annotations

from benchmarks.dgp import generate_observational_data
from benchmarks.utils import BenchmarkResult, benchmark_method


def benchmark_e_value(
    n: int = 1000,
    seed: int = 42,
    n_repetitions: int = 10,
    n_warmup: int = 1,
) -> BenchmarkResult:
    """Benchmark E-value calculation.

    E-value computation is O(1) after effect estimation,
    but includes point estimate and confidence interval E-values.

    Parameters
    ----------
    n : int
        Sample size.
    seed : int
        Random seed.
    n_repetitions : int
        Number of timing repetitions.
    n_warmup : int
        Number of warmup runs.

    Returns
    -------
    BenchmarkResult
        Benchmark result.
    """
    from src.causal_inference.sensitivity import e_value
    from src.causal_inference.observational import dr_ate

    data = generate_observational_data(n=n, seed=seed)

    # Pre-compute effect estimate
    result = dr_ate(
        outcomes=data["outcome"],
        treatment=data["treatment"],
        covariates=data["covariates"],
    )

    # A continuous outcome: the E-value needs the effect in standard deviations
    sd = data["outcome"].std(ddof=1)

    def run_e_value():
        return e_value(
            estimate=result["estimate"] / sd,
            ci_lower=result["ci_lower"] / sd,
            ci_upper=result["ci_upper"] / sd,
            effect_type="smd",
        )

    return benchmark_method(
        func=run_e_value,
        method_name="e_value",
        family="sensitivity",
        sample_size=n,
        n_repetitions=n_repetitions,
        n_warmup=n_warmup,
    )


def benchmark_rosenbaum_bounds(
    n: int = 1000,
    seed: int = 42,
    n_repetitions: int = 10,
    n_warmup: int = 1,
    gamma_max: float = 2.0,
) -> BenchmarkResult:
    """Benchmark Rosenbaum sensitivity bounds.

    Computes bounds on the p-value of the Wilcoxon signed-rank test under hidden bias,
    on simulated matched pairs.

    Parameters
    ----------
    n : int
        Sample size.
    seed : int
        Random seed.
    n_repetitions : int
        Number of timing repetitions.
    n_warmup : int
        Number of warmup runs.
    gamma_max : float
        Maximum sensitivity parameter.

    Returns
    -------
    BenchmarkResult
        Benchmark result.
    """
    from src.causal_inference.sensitivity import rosenbaum_bounds
    import numpy as np

    # Simulated matched pairs, with differences ~ N(2, 1)
    rng = np.random.default_rng(seed)
    n_pairs = min(100, n // 4)
    control_outcomes = rng.normal(0.0, 1.0, n_pairs)
    treated_outcomes = control_outcomes + rng.normal(2.0, 1.0, n_pairs)

    def run_rosenbaum():
        return rosenbaum_bounds(
            treated_outcomes=treated_outcomes,
            control_outcomes=control_outcomes,
            gamma_range=(1.0, gamma_max),
            n_gamma=10,
        )

    return benchmark_method(
        func=run_rosenbaum,
        method_name="rosenbaum_bounds",
        family="sensitivity",
        sample_size=n_pairs,
        n_repetitions=n_repetitions,
        n_warmup=n_warmup,
    )


BENCHMARKS = {
    "e_value": benchmark_e_value,
    "rosenbaum_bounds": benchmark_rosenbaum_bounds,
}
