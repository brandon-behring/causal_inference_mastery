"""
Regression tests for the bugs listed in repo_review_codex.md

Each test passes while its bug stays fixed. Until December 2026 the file asserted the
opposite, that the bugs exist, and so it failed once they were repaired (Sessions 106-109,
docs/KNOWN_BUGS.md).

Run: pytest tests/validation/audit/test_codex_bugs.py -v
"""

import importlib
from types import SimpleNamespace

import numpy as np
import pytest


class TestBug1FuzzyRDDKernel:
    """BUG-1: the `kernel` argument of FuzzyRDD had no effect."""

    def test_kernel_changes_the_estimate(self):
        """The triangular and the rectangular kernel give different estimates."""
        from src.causal_inference.rdd.fuzzy_rdd import FuzzyRDD

        np.random.seed(42)
        n = 500
        X = np.random.uniform(-2, 2, n)
        Z = (X >= 0).astype(float)
        D = (np.random.rand(n) < (0.2 + 0.6 * Z)).astype(float)
        Y = X + 2.0 * D + np.random.normal(0, 1, n)

        triangular = FuzzyRDD(cutoff=0.0, bandwidth=1.0, kernel="triangular").fit(Y, X, D)
        rectangular = FuzzyRDD(cutoff=0.0, bandwidth=1.0, kernel="rectangular").fit(Y, X, D)

        assert not np.isclose(triangular.coef_, rectangular.coef_, rtol=1e-3)


class TestBug2CCTBandwidth:
    """BUG-2: cct_bandwidth() is a scaled IK bandwidth, and nothing said so."""

    def test_cct_warns_that_it_is_an_approximation(self):
        """The function returns IK and 1.5 * IK, and its warning names a real CCT package."""
        from src.causal_inference.rdd.bandwidth import (
            imbens_kalyanaraman_bandwidth,
            cct_bandwidth,
        )

        np.random.seed(42)
        X = np.random.uniform(-5, 5, 500)
        Y = X + 2 * (X >= 0) + np.random.normal(0, 1, 500)

        h_ik = imbens_kalyanaraman_bandwidth(Y, X, cutoff=0.0)
        with pytest.warns(UserWarning, match="rdrobust"):
            h_main, h_bias = cct_bandwidth(Y, X, cutoff=0.0)

        assert np.isclose(h_main, h_ik)
        assert np.isclose(h_bias, 1.5 * h_ik)


class TestBug5TypeIErrorImports:
    """BUG-5: test_type_i_error.py imported modules that do not exist."""

    def test_module_can_be_imported(self):
        """Importing the module raises nothing."""
        importlib.import_module("tests.validation.monte_carlo.test_type_i_error")


class TestBug6StratifiedATE:
    """BUG-6: a stratum with one treated or one control unit contributed zero variance."""

    def test_single_treated_unit_has_positive_se(self):
        """With one treated unit per stratum, every stratum still has a standard error."""
        from src.causal_inference.rct.estimators_stratified import stratified_ate

        outcomes = np.array([10.0, 2.0, 3.0, 20.0, 12.0, 13.0])
        treatment = np.array([1, 0, 0, 1, 0, 0])
        strata = np.array([1, 1, 1, 2, 2, 2])

        result = stratified_ate(outcomes, treatment, strata)

        # Variance of the two controls alone: s^2 / 2 = 0.25, so 0.5 if n1 = 1 adds nothing
        assert all(se > 0.5 for se in result["stratum_ses"])


class TestBug7ASCMJackknife:
    """BUG-7: the jackknife rescaled the original weights instead of computing them again."""

    def test_weights_are_recomputed_for_each_left_out_control(self, monkeypatch):
        """One fit for the estimate and one per left-out control."""
        from src.causal_inference.scm import augmented_scm

        calls = []
        original = augmented_scm.compute_scm_weights

        def counted(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        monkeypatch.setattr(augmented_scm, "compute_scm_weights", counted)
        rng = np.random.default_rng(0)
        n_control, n_periods = 6, 12
        outcomes = rng.normal(size=(n_control + 1, 1)) + rng.normal(size=(n_control + 1, n_periods))
        treatment = np.array([1] + [0] * n_control)

        augmented_scm.augmented_synthetic_control(
            outcomes, treatment, treatment_period=8, inference="jackknife"
        )

        assert len(calls) >= n_control + 1


class TestBug8SCMOptimizer:
    """BUG-8: when both optimizers failed, the weights were returned without a word."""

    def test_failure_of_both_optimizers_raises(self, monkeypatch):
        """compute_scm_weights raises instead of returning the last iterate."""
        from src.causal_inference.scm import weights

        failed = SimpleNamespace(
            success=False, message="stopped", fun=1.0, nit=1, x=np.full(4, 0.25)
        )
        monkeypatch.setattr(weights, "minimize", lambda *args, **kwargs: failed)
        rng = np.random.default_rng(0)

        with pytest.raises(ValueError, match="optimization failed"):
            weights.compute_scm_weights(rng.normal(size=8), rng.normal(size=(4, 8)))
