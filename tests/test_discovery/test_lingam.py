"""Tests for LiNGAM (Linear Non-Gaussian Acyclic Model).

Session 133: Validation of functional causal discovery.

Test Layers:
1. Known-answer: Simple structures with known causal order
2. Adversarial: Edge cases, near-Gaussian violations
3. Monte Carlo: Statistical performance across random DAGs
"""

import warnings

import numpy as np
import pytest

from causal_inference.discovery import (
    ica_lingam,
    direct_lingam,
    bootstrap_lingam,
    check_non_gaussianity,
    generate_random_dag,
    generate_dag_data,
)
from causal_inference.discovery.lingam import _find_causal_order, _likelihood_ratio


def edges_forward(result, dag):
    """For each edge of the true DAG: does the estimated order put the cause first?

    Several orders can fit one DAG, so a comparison with one of them can count a right
    result as wrong. A random order gets half of the edges right.
    """
    order = result.causal_order
    return [order.index(i) < order.index(j) for i, j in np.argwhere(dag.adjacency)]


both_variants = pytest.mark.parametrize("lingam", [direct_lingam, ica_lingam])


# =============================================================================
# Layer 1: Known-Answer Tests (Simple Structures)
# =============================================================================


class TestLiNGAMKnownStructures:
    """Test LiNGAM on known DAG structures."""

    def test_chain_causal_order(self, chain_data_laplace):
        """Chain X0 -> X1 -> X2: order should be [0, 1, 2] or consistent."""
        data, B, dag = chain_data_laplace
        result = direct_lingam(data, seed=42)

        # Causal order should place X0 before X1 before X2
        order = result.causal_order
        assert order.index(0) < order.index(1), "X0 should come before X1"
        assert order.index(1) < order.index(2), "X1 should come before X2"

    def test_chain_adjacency_recovery(self, chain_data_laplace):
        """Chain adjacency matrix should have correct structure."""
        data, B, dag = chain_data_laplace
        result = direct_lingam(data, seed=42)

        assert result.dag.has_edge(0, 1) and result.dag.has_edge(1, 2)
        np.testing.assert_allclose(result.adjacency_matrix, B, atol=0.1)

    def test_collider_detection(self, collider_data_laplace):
        """Collider X0 -> X1 <- X2: should detect both edges into X1."""
        data, B, dag = collider_data_laplace
        result = direct_lingam(data, seed=42)

        assert result.causal_order[-1] == 1, "X1 should be after both parents"
        assert result.dag.has_edge(0, 1) and result.dag.has_edge(2, 1)

    def test_fork_detection(self, fork_dag):
        """Fork X0 <- X1 -> X2: X1 should be first in order."""
        data, B = generate_dag_data(fork_dag, n_samples=1000, noise_type="laplace", seed=42)
        result = direct_lingam(data, seed=42)

        # X1 is the root, should be first
        order = result.causal_order
        assert order[0] == 1, f"Fork root X1 should be first, got order {order}"

    def test_five_node_dag(self, five_node_data_laplace):
        """5-node DAG order validation."""
        data, B, dag = five_node_data_laplace
        result = direct_lingam(data, seed=42)

        assert all(edges_forward(result, dag)), f"got order {result.causal_order}"


# =============================================================================
# Layer 1: ICA-LiNGAM vs DirectLiNGAM
# =============================================================================


class TestLiNGAMVariants:
    """Compare ICA-LiNGAM and DirectLiNGAM."""

    def test_both_variants_recover_effects(self, five_node_data_laplace):
        """Both variants should find the edges and estimate their effects."""
        data, B, dag = five_node_data_laplace

        for lingam in (direct_lingam, ica_lingam):
            result = lingam(data, seed=42)
            assert all(result.dag.has_edge(i, j) for i, j in np.argwhere(B))
            np.testing.assert_allclose(result.adjacency_matrix, B, atol=0.15)

    def test_both_variants_on_chain(self, chain_data_laplace):
        """Both variants should work on chain structure."""
        data, B, dag = chain_data_laplace

        assert direct_lingam(data, seed=42).causal_order == [0, 1, 2]
        assert ica_lingam(data, seed=42).causal_order == [0, 1, 2]

    @both_variants
    def test_absent_effect_is_rarely_reported(self, lingam, chain_dag):
        """X0 -> X2 is absent. The test at two standard errors errs in 1 of 20 samples."""
        found = 0
        for seed in range(100):
            data, _ = generate_dag_data(chain_dag, 500, noise_type="laplace", seed=seed)
            found += lingam(data, seed=seed).dag.has_edge(0, 2)

        assert 1 <= found <= 12


# =============================================================================
# Layer 1: The Causal Order
# =============================================================================


class TestLiNGAMCausalOrder:
    """The order must come from the data, not from rounding errors or from units."""

    @both_variants
    @pytest.mark.parametrize("noise_type", ["laplace", "uniform", "exponential"])
    def test_order_is_right_in_every_sample(self, lingam, noise_type, chain_dag, fork_dag):
        """20 samples of a chain and of a fork; a random order fits 1 in 6 and 1 in 3."""
        for dag in (chain_dag, fork_dag):
            for seed in range(20):
                data, _ = generate_dag_data(dag, 1000, noise_type=noise_type, seed=seed)
                assert all(edges_forward(lingam(data, seed=seed), dag)), f"seed {seed}"

    @both_variants
    def test_order_is_right_with_strong_effects(self, lingam):
        """Most of the variation of a variable is then that of its causes.

        ICA estimates each noise term with a small error in the direction of the others,
        and strong effects enlarge that error in the unmixing matrix.
        """
        for seed in range(20):
            dag = generate_random_dag(5, edge_prob=0.8, seed=seed)
            data, _ = generate_dag_data(
                dag, 2000, noise_type="exponential", coefficient_range=(3, 5), seed=seed
            )
            assert all(edges_forward(lingam(data, seed=seed), dag)), f"seed {seed}"

    @both_variants
    def test_units_do_not_matter(self, lingam, five_node_dag):
        """Other units rescale the effects and change nothing else."""
        units = np.array([1e-6, 1e3, 1.0, 1e6, 1e-3])
        for seed in range(10):
            data, _ = generate_dag_data(five_node_dag, 1000, noise_type="laplace", seed=seed)
            result, rescaled = lingam(data, seed=0), lingam(data * units, seed=0)

            assert rescaled.causal_order == result.causal_order
            np.testing.assert_allclose(
                rescaled.adjacency_matrix, result.adjacency_matrix * units / units[:, None]
            )

    @both_variants
    def test_large_mean_does_not_matter(self, lingam, chain_data_laplace):
        """The mean of 1,000 numbers near 1e15 is off by up to a tenth of their spread."""
        data = np.round(chain_data_laplace[0] * 8) / 8  # exact after the shift, too
        result, shifted = lingam(data, seed=0), lingam(data + 1e15, seed=0)

        assert shifted.causal_order == result.causal_order
        np.testing.assert_allclose(shifted.adjacency_matrix, result.adjacency_matrix, atol=1e-9)

    def test_position_of_the_columns_does_not_matter(self, five_node_dag):
        """Shuffled columns: the same variables in the same order."""
        for seed in range(10):
            data, _ = generate_dag_data(five_node_dag, 1000, noise_type="laplace", seed=seed)
            columns = np.random.default_rng(seed).permutation(5)
            shuffled = direct_lingam(data[:, columns]).causal_order

            assert [columns[i] for i in shuffled] == direct_lingam(data).causal_order

    @pytest.mark.parametrize(
        "noise_type, seed, order",
        [
            ("gaussian", 0, [7, 6, 2, 0, 5, 3, 4, 1]),
            ("gaussian", 4, [0, 2, 5, 7, 4, 1, 6, 3]),
            ("gaussian", 18, [5, 0, 3, 1, 6, 4, 7, 2]),
            ("laplace", 9, [7, 3, 0, 5, 2, 1, 4, 6]),
            ("uniform", 3, [6, 7, 2, 1, 5, 4, 3, 0]),
        ],
    )
    def test_same_order_as_reference_package(self, noise_type, seed, order):
        """Orders of `DirectLiNGAM` in the package `lingam` 1.13.0, with its defaults.

        With Gaussian noise the order is not identified. It then depends on small
        differences of the scores, so these samples show that the scores are the same.
        """
        dag = generate_random_dag(8, edge_prob=0.4, seed=seed)
        data, _ = generate_dag_data(dag, 500, noise_type=noise_type, seed=seed)

        assert direct_lingam(data).causal_order == order

    def test_same_likelihood_ratio_as_reference_package(self):
        """The value is that of `DirectLiNGAM._diff_mutual_info` in `lingam` 1.13.0."""
        t = np.arange(1, 501)
        e1, e2 = (-np.log(1 - t * np.sqrt(k) % 1) for k in (2, 3))
        x, y = ((v - v.mean()) / v.std() for v in (e1, e1 + e2))

        assert _likelihood_ratio(x, y) == pytest.approx(0.406786314287185, rel=1e-9)
        assert _likelihood_ratio(y, x) == -_likelihood_ratio(x, y)

    def test_order_from_exact_unmixing_matrix(self):
        """ICA returns the rows of W in any order, with any sign."""
        for seed in range(20):
            rng = np.random.default_rng(seed)
            dag = generate_random_dag(6, edge_prob=0.5, seed=seed)
            _, B = generate_dag_data(dag, 10, seed=seed)
            W = (np.eye(6) - B).T[rng.permutation(6)] * rng.choice([-1, 1], size=(6, 1))

            order = _find_causal_order(W)
            assert all(order.index(i) < order.index(j) for i, j in np.argwhere(B))


# =============================================================================
# Layer 1: Non-Gaussianity Diagnostics
# =============================================================================


class TestNonGaussianity:
    """Test non-Gaussianity checking."""

    def test_laplace_is_non_gaussian(self, chain_data_laplace):
        """Laplace noise should be detected as non-Gaussian."""
        data, B, dag = chain_data_laplace
        diag = check_non_gaussianity(data, alpha=0.05)

        assert diag["n_non_gaussian"] >= 1, "Laplace should be non-Gaussian"
        assert diag["lingam_applicable"], "LiNGAM should be applicable"

    def test_gaussian_detected(self, chain_data_gaussian):
        """Gaussian data should be detected."""
        data, B, dag = chain_data_gaussian
        diag = check_non_gaussianity(data, alpha=0.05)

        # Most variables should be Gaussian
        assert diag["n_gaussian"] >= 1, "Gaussian data not detected"

    def test_kurtosis_sign(self, chain_data_laplace):
        """Laplace has positive excess kurtosis."""
        data, B, dag = chain_data_laplace
        diag = check_non_gaussianity(data)

        # Laplace has kurtosis = 3 (excess = 0 is Gaussian, Laplace > 0)
        mean_kurtosis = np.mean(diag["kurtosis"])
        assert mean_kurtosis > 0, "Laplace should have positive excess kurtosis"


# =============================================================================
# Layer 2: Adversarial Tests
# =============================================================================


class TestLiNGAMAdversarial:
    """Adversarial tests for edge cases."""

    @both_variants
    @pytest.mark.parametrize(
        "column, message",
        [
            (lambda x: np.where(x == x.max(), np.nan, x), "missing or infinite"),
            (lambda x: np.full_like(x, 0.1), r"variables \[2\] are constant"),
            (lambda x: 3 * x + 1, "linear combination"),
        ],
    )
    def test_unusable_data_is_an_error(self, lingam, column, message, chain_data_laplace):
        """Missing values, a constant, and a copy of another variable in other units."""
        data = chain_data_laplace[0].copy()
        data[:, 2] = column(data[:, 0])

        with pytest.raises(ValueError, match=message):
            lingam(data)

    @both_variants
    def test_nearly_collinear_variables(self, lingam, chain_data_laplace):
        """Two variables that agree to nine digits: no direction, but a known effect."""
        x, e1, e2 = chain_data_laplace[0].T
        data = np.column_stack([x, 2 * x + 1e-9 * e1, x + e2])

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = lingam(data, seed=0)

        B = result.adjacency_matrix
        first, second = sorted((0, 1), key=result.causal_order.index)
        assert B[first, second] == pytest.approx(2 if first == 0 else 0.5, rel=1e-6)
        assert np.isfinite(B).all()

    def test_ica_warns_when_it_did_not_converge(self, chain_data_laplace):
        """The order is then not reliable, and the caller must know."""
        with pytest.warns(UserWarning, match="ICA did not converge in 1 iterations"):
            ica_lingam(chain_data_laplace[0], seed=42, max_iter=1)

    def test_small_sample_handling(self, chain_dag):
        """LiNGAM should handle small samples."""
        data, B = generate_dag_data(chain_dag, n_samples=100, noise_type="laplace", seed=42)
        result = direct_lingam(data, seed=42)

        # Should complete without error
        assert len(result.causal_order) == 3

    def test_near_gaussian_data(self, chain_dag):
        """LiNGAM performance degrades with Gaussian data."""
        data, B = generate_dag_data(chain_dag, n_samples=1000, noise_type="gaussian", seed=42)

        # Should still run, but may give poor results
        result = direct_lingam(data, seed=42)
        assert result.dag is not None

    def test_weak_effects(self, five_node_dag):
        """LiNGAM may miss weak edges."""
        data, B = generate_dag_data(
            five_node_dag,
            n_samples=1000,
            noise_type="laplace",
            coefficient_range=(0.1, 0.2),
            seed=42,
        )
        result = direct_lingam(data, seed=42)

        # Should complete, may have lower accuracy
        assert result.causal_order is not None

    def test_exponential_noise(self, chain_dag):
        """LiNGAM should work with exponential noise (asymmetric)."""
        data, B = generate_dag_data(chain_dag, n_samples=1000, noise_type="exponential", seed=42)
        result = direct_lingam(data, seed=42)

        # Exponential is strongly non-Gaussian - should complete without error
        assert result.dag is not None
        assert len(result.causal_order) == 3

    def test_uniform_noise(self, chain_dag):
        """LiNGAM with uniform noise (platykurtic)."""
        data, B = generate_dag_data(chain_dag, n_samples=1000, noise_type="uniform", seed=42)
        result = direct_lingam(data, seed=42)

        # Uniform is non-Gaussian
        assert result.dag is not None


# =============================================================================
# Layer 2: Bootstrap Confidence
# =============================================================================


class TestBootstrapLiNGAM:
    """Test bootstrap confidence estimation."""

    def test_bootstrap_returns_frequencies(self, chain_data_laplace):
        """Bootstrap should return edge frequency matrix."""
        data, B, dag = chain_data_laplace

        result, freqs = bootstrap_lingam(data, n_bootstrap=20, method="direct", seed=42)

        # Frequency matrix should be n_vars x n_vars
        assert freqs.shape == (3, 3)

        # Frequencies should be between 0 and 1
        assert np.all(freqs >= 0) and np.all(freqs <= 1)

    def test_high_confidence_edges(self, chain_data_laplace):
        """Strong edges should have high bootstrap frequency."""
        data, B, dag = chain_data_laplace

        result, freqs = bootstrap_lingam(data, n_bootstrap=30, method="direct", seed=42)

        assert np.all(freqs[B != 0] >= 0.9)
        assert np.all(freqs[B == 0] <= 0.5)

    def test_unusable_samples_are_skipped(self):
        """An event that occurs once is missing in a third of the bootstrap samples."""
        rng = np.random.default_rng(0)
        x = rng.laplace(size=100)
        data = np.column_stack([x, x + 0.1 * rng.laplace(size=100), np.arange(100) == 0])

        with pytest.warns(UserWarning, match=r"[1-9]\d* of 50 bootstrap samples were skipped"):
            _, freqs = bootstrap_lingam(data, n_bootstrap=50, seed=0)

        # Every sample that counts has an edge between the first two variables
        assert freqs[0, 1] + freqs[1, 0] == pytest.approx(1)

    def test_no_usable_sample_is_an_error(self):
        """Ten variables need all eleven rows, and a bootstrap sample repeats some."""
        data = np.random.default_rng(0).laplace(size=(11, 10))

        with pytest.raises(ValueError, match="no bootstrap sample could be used"):
            bootstrap_lingam(data, n_bootstrap=10, seed=0)


# =============================================================================
# Layer 3: Monte Carlo Validation
# =============================================================================


class TestLiNGAMMonteCarlo:
    """Monte Carlo tests for statistical validation."""

    @pytest.mark.slow
    @both_variants
    def test_causal_order_accuracy_monte_carlo(self, lingam):
        """Monte Carlo: nearly every edge points forward in the estimated order."""
        forward = []

        for seed in range(30):
            dag = generate_random_dag(5, edge_prob=0.4, seed=seed)
            data, B = generate_dag_data(dag, n_samples=1000, noise_type="laplace", seed=seed)
            forward += edges_forward(lingam(data, seed=seed), dag)

        assert np.mean(forward) >= 0.95, f"{np.mean(forward):.2f} of the edges point forward"

    @pytest.mark.slow
    def test_edge_recovery_monte_carlo(self):
        """Monte Carlo: Edge recovery should be reasonable."""
        n_runs = 30
        recalls = []

        for seed in range(n_runs):
            dag = generate_random_dag(5, edge_prob=0.4, seed=seed)
            data, B = generate_dag_data(dag, n_samples=1000, noise_type="laplace", seed=seed)

            result = direct_lingam(data, seed=seed)

            # Count true positive edges
            B_est = result.adjacency_matrix
            B_true = B  # From DGP

            # True edges
            true_edges = np.sum(np.abs(B_true) > 0.1)
            detected = 0
            for i in range(5):
                for j in range(5):
                    if np.abs(B_true[i, j]) > 0.1 and np.abs(B_est[i, j]) > 0.1:
                        detected += 1

            recall = detected / true_edges if true_edges > 0 else 1.0
            recalls.append(recall)

        mean_recall = np.mean(recalls)
        assert mean_recall >= 0.95, f"Mean edge recall = {mean_recall:.2f} < 0.95"

    @pytest.mark.slow
    @pytest.mark.parametrize("noise_type", ["laplace", "uniform", "exponential"])
    def test_performance_by_noise_type(self, noise_type):
        """LiNGAM should work with each kind of non-Gaussian noise."""
        dag = generate_random_dag(5, edge_prob=0.4, seed=42)
        forward = []

        for seed in range(20):
            data, B = generate_dag_data(dag, n_samples=1000, noise_type=noise_type, seed=seed)
            forward += edges_forward(direct_lingam(data, seed=seed), dag)

        assert np.mean(forward) >= 0.95


# =============================================================================
# Layer 3: Sample Size Sensitivity
# =============================================================================


class TestLiNGAMSampleSize:
    """Test LiNGAM performance vs sample size."""

    @pytest.mark.slow
    def test_accuracy_improves_with_n(self):
        """Order accuracy should improve with larger samples."""
        accuracies = []

        for n in [50, 1000]:
            forward = []
            for seed in range(40):
                dag = generate_random_dag(5, edge_prob=0.6, seed=seed)
                data, B = generate_dag_data(dag, n_samples=n, noise_type="laplace", seed=seed)
                forward += edges_forward(direct_lingam(data, seed=seed), dag)
            accuracies.append(np.mean(forward))

        assert accuracies[1] >= 0.95
        assert accuracies[1] >= accuracies[0] + 0.05


# =============================================================================
# Regression Tests
# =============================================================================


class TestLiNGAMRegression:
    """Regression tests with fixed seeds."""

    def test_deterministic_with_seed(self, five_node_dag):
        """LiNGAM should give same result with same seed."""
        data, B = generate_dag_data(five_node_dag, n_samples=1000, noise_type="laplace", seed=42)

        result1 = direct_lingam(data, seed=42)
        result2 = direct_lingam(data, seed=42)

        assert result1.causal_order == result2.causal_order
        np.testing.assert_array_almost_equal(
            result1.adjacency_matrix, result2.adjacency_matrix, decimal=5
        )
