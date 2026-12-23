"""LiNGAM - Linear Non-Gaussian Acyclic Model.

Session 133: Functional causal discovery using independent component analysis.

Unlike PC algorithm which outputs an equivalence class (CPDAG), LiNGAM
identifies a UNIQUE causal DAG by exploiting non-Gaussianity of noise terms.

Key insight: If X = B*X + E where E has non-Gaussian independent components,
then the causal structure is uniquely identifiable via ICA.

Both functions find a causal order first. Then they regress each variable on those
before it. Neither step depends on the units of the variables.

References
----------
- Shimizu et al. (2006). A linear non-Gaussian acyclic model for causal discovery.
- Shimizu et al. (2011). DirectLiNGAM: A direct method for learning a linear
  non-Gaussian structural equation model.
- Hyvärinen and Smith (2013). Pairwise likelihood ratios for estimation of
  non-Gaussian structural equation models.

Functions
---------
ica_lingam : ICA-based LiNGAM
direct_lingam : DirectLiNGAM (no ICA iteration)
"""

from __future__ import annotations

import warnings
from typing import List, Optional, Tuple

import numpy as np
from scipy import linalg, stats

from .types import DAG, LiNGAMResult


def ica_lingam(
    data: np.ndarray,
    seed: Optional[int] = None,
    max_iter: int = 1000,
    tol: float = 1e-6,
    verbose: bool = False,
) -> LiNGAMResult:
    """ICA-based LiNGAM for causal discovery.

    Identifies unique causal DAG from observational data by:
    1. Performing ICA to estimate unmixing matrix W
    2. Reading a causal order from the zeros of W
    3. Regressing each variable on those before it

    Assumptions:
    - Linear relationships: X_j = sum_i B[i,j] * X_i + E_j
    - Acyclic structure (DAG)
    - Non-Gaussian noise (at most one Gaussian allowed)
    - No hidden confounders

    Parameters
    ----------
    data : np.ndarray
        Data matrix of shape (n_samples, n_variables).
    seed : int, optional
        Random seed for ICA initialization.
    max_iter : int
        Maximum ICA iterations. A warning says if they were not enough.
    tol : float
        Convergence tolerance.
    verbose : bool
        Print progress.

    Returns
    -------
    LiNGAMResult
        Result containing unique DAG, causal order, and adjacency matrix.

    Raises
    ------
    ValueError
        If a value is missing or infinite, a variable is constant, or a variable
        is a linear combination of the others.

    Example
    -------
    >>> from causal_inference.discovery import generate_dag_data, generate_random_dag
    >>> dag = generate_random_dag(5, edge_prob=0.3, seed=42)
    >>> data, B_true = generate_dag_data(dag, n_samples=1000,
    ...                                   noise_type="laplace", seed=42)
    >>> result = ica_lingam(data, seed=42)
    >>> print(f"Causal order: {result.causal_order}")
    >>> print(f"Order accuracy: {result.causal_order_accuracy(dag.topological_order()):.2f}")

    Notes
    -----
    ICA-LiNGAM may be sensitive to:
    - Sample size (needs sufficient data for ICA)
    - Weak edges (small coefficients may not be detected)
    - Near-Gaussian distributions
    - Skewed noise with the kurtosis of a Gaussian, because this ICA does not use
      skewness. With 0/1 noise that is 1 in 20% of the cases, five variables, an edge
      between 40% of the pairs and effects of 0.5 to 1.5, the order was right in 21% of
      samples of 1,000, and that of `direct_lingam` in more than 99%.
    - Variables that their causes determine almost completely. In a chain of three
      variables with 1,000 observations and noise of the same size in every equation, the
      order was right in 98 to 100% of samples with effects of 5, in 73 to 96% with
      effects of 10 and in 29 to 48% with effects of 30, depending on the distribution of
      the noise.

    There is no warning in the last two cases.
    """
    rng = np.random.default_rng(seed)
    Z, scale = _standardize(data)

    if verbose:
        print("=" * 60)
        print("ICA-LiNGAM")
        print("=" * 60)
        print(f"Data shape: {Z.shape}")

    X_whitened, whitening_matrix = _whiten(Z)
    W = _fastica(X_whitened, rng, max_iter, tol) @ whitening_matrix
    causal_order = _find_causal_order(W)
    B = _estimate_effects(Z, scale, causal_order)

    if verbose:
        print(f"Causal order: {causal_order}")
        print(f"Edges detected: {np.sum(B != 0)}")

    return LiNGAMResult(
        dag=_matrix_to_dag(B),
        causal_order=causal_order,
        adjacency_matrix=B,
    )


def _standardize(data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Check the data. Return them with mean 0 and standard deviation 1, and the deviations."""
    data = np.asarray(data, dtype=float)
    if data.ndim != 2:
        raise ValueError(f"data must be 2D, got {data.ndim}D")
    if not np.isfinite(data).all():
        raise ValueError("data contains missing or infinite values")
    constant = np.flatnonzero(np.ptp(data, axis=0) == 0)
    if constant.size:
        raise ValueError(f"variables {constant.tolist()} are constant")
    centered = data - data.mean(axis=0)
    centered = centered - centered.mean(axis=0)  # a large mean leaves a rounding error
    scale = centered.std(axis=0)
    Z = centered / scale
    if np.linalg.matrix_rank(Z) < Z.shape[1]:
        raise ValueError(
            "a variable is a linear combination of the others, or there are too few samples"
        )
    return Z, scale


def _whiten(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Whiten centered data to have identity covariance.

    Uses the symmetric inverse root of the covariance. Unlike one made of eigenvectors
    alone, it does not change when rounding flips the sign of an eigenvector. It is made
    from the data, because their covariance loses digits if variables are nearly collinear.
    """
    U, singular_values, Vt = linalg.svd(X, full_matrices=False)
    root_n = np.sqrt(len(X))
    return root_n * U @ Vt, root_n * (Vt.T / singular_values) @ Vt


def _fastica(
    X: np.ndarray, rng: np.random.Generator, max_iter: int = 1000, tol: float = 1e-6
) -> np.ndarray:
    """FastICA with log-cosh non-linearity, for all components at the same time."""

    def nearest_orthogonal(M: np.ndarray) -> np.ndarray:
        U, _, Vt = linalg.svd(M)
        return U @ Vt

    n_samples, n_components = X.shape
    W = nearest_orthogonal(rng.standard_normal((n_components, n_components)))

    for _ in range(max_iter):
        W_old = W
        # Newton iteration with G(u) = log(cosh(u)), g(u) = tanh(u)
        g = np.tanh(X @ W.T)
        W = nearest_orthogonal(g.T @ X / n_samples - (1 - g**2).mean(axis=0)[:, None] * W)
        # Converged when every component keeps its direction, up to sign
        if np.all(np.abs(np.sum(W * W_old, axis=1)) > 1 - tol):
            return W

    warnings.warn(
        f"ICA did not converge in {max_iter} iterations. The causal order is not reliable; "
        "the noise may be close to Gaussian.",
        stacklevel=3,
    )
    return W


def _find_causal_order(W: np.ndarray) -> List[int]:
    """Read a causal order from the unmixing matrix W, last variable first.

    Row k of W writes one noise term as a combination of the variables. The last
    variable of a causal order is a cause of nothing, so it enters only the equation of
    its own noise: its column of W has a single non-zero entry. Take the column that is
    closest to this, remove its direction from the other columns, and repeat. The other
    columns are then those of an unmixing matrix for the other variables. Dropping a row
    instead would leave the estimation error of that row, which is large if effects are.

    Directions of columns do not depend on units. The rule of Shimizu et al. (2006)
    compares entries of W directly. It gives an order too when W is exact, but with an
    estimated W its result changes with the units of the variables.
    """
    remaining = list(range(len(W)))
    causal_order: List[int] = []
    while remaining:
        directions = W[:, remaining] / np.linalg.norm(W[:, remaining], axis=0)
        position = int(np.argmax(np.max(directions**2, axis=0)))
        causal_order.insert(0, remaining.pop(position))
        last = directions[:, position]
        W = W - np.outer(last, last @ W)
    return causal_order


def _matrix_to_dag(B: np.ndarray) -> DAG:
    """Convert adjacency matrix to DAG structure."""
    dag = DAG(n_nodes=len(B))
    for i, j in np.argwhere(B != 0):
        dag.add_edge(int(i), int(j))  # B[i,j] != 0 means i -> j
    return dag


def direct_lingam(
    data: np.ndarray,
    seed: Optional[int] = None,
    verbose: bool = False,
) -> LiNGAMResult:
    """DirectLiNGAM: Direct method without ICA iteration.

    Determines causal order by iteratively finding exogenous variables (no parents).

    Algorithm:
    1. Compare the two directions of every pair of variables by their likelihoods
    2. Select the variable with the least evidence that another one causes it
    3. Remove its effect from all variables
    4. Repeat until all variables ordered

    Parameters
    ----------
    data : np.ndarray
        Data matrix of shape (n_samples, n_variables).
    seed : int, optional
        Not used: the method draws no random numbers. It is here so that both
        LiNGAM functions take it.
    verbose : bool
        Print progress.

    Returns
    -------
    LiNGAMResult
        Result with unique DAG and causal ordering.

    Raises
    ------
    ValueError
        If a value is missing or infinite, a variable is constant, or a variable
        is a linear combination of the others.

    Example
    -------
    >>> result = direct_lingam(data, verbose=True)
    >>> print(f"Causal order: {result.causal_order}")

    Notes
    -----
    The framework is that of Shimizu et al. (2011). The measure of direction and the way
    to add it up over pairs are those of Hyvärinen and Smith (2013), section 3.2, which
    need no kernel and no tuning.

    The order can be wrong, without a warning, in these cases:
    - Causes determine a variable almost completely. In a chain of three variables with
      1,000 observations and noise of the same size in every equation, the order was right
      in 99 to 100% of samples with effects of 5, in 83 to 97% with effects of 10 and in
      45 to 57% with effects of 30, depending on the distribution of the noise.
    - Two paths cancel, so that a cause and its effect are uncorrelated.
    - There are many variables and most pairs have an edge. With 12 variables, an edge
      between 90% of the pairs, effects of 0.5 to 1.5, 1,000 observations and noise of the
      same size in every equation, the order was right in 78 to 89% of samples; that of
      `ica_lingam` was right in more than 99%.
    """
    Z, scale = _standardize(data)
    n_samples, n_vars = Z.shape

    if verbose:
        print("=" * 60)
        print("DirectLiNGAM")
        print("=" * 60)
        print(f"Data shape: {Z.shape}")

    # Track remaining variables and what the ordered ones do not explain of them
    remaining = list(range(n_vars))
    causal_order: List[int] = []
    residuals = Z

    while remaining:
        # ratio[a, b] > 0: a causes b is more likely than b causes a
        ratio = np.zeros((len(remaining), len(remaining)))
        for a in range(len(remaining)):
            for b in range(a):
                ratio[a, b] = _likelihood_ratio(residuals[:, a], residuals[:, b])
                ratio[b, a] = -ratio[a, b]

        # A variable without parents among the remaining ones has no negative ratio
        scores = np.sum(np.minimum(ratio, 0) ** 2, axis=1)
        position = int(np.argmin(scores))
        causal_order.append(remaining.pop(position))

        if verbose:
            print(
                f"  Step {len(causal_order)}: selected variable {causal_order[-1]} "
                f"(score={scores[position]:.4g})"
            )

        # Remove its effect from all remaining variables
        x_next = residuals[:, position]
        others = np.delete(residuals, position, axis=1)
        residuals = others - np.outer(x_next, x_next @ others / n_samples)
        residuals = residuals / residuals.std(axis=0)

    B = _estimate_effects(Z, scale, causal_order)

    if verbose:
        print(f"Causal order: {causal_order}")
        print(f"Edges detected: {np.sum(B != 0)}")
        print("=" * 60)

    return LiNGAMResult(
        dag=_matrix_to_dag(B),
        causal_order=causal_order,
        adjacency_matrix=B,
    )


def _entropy(u: np.ndarray) -> float:
    """Entropy of a standardized variable, less that of a normal one.

    Hyvärinen and Smith (2013), equation 3.
    """
    log_cosh = np.logaddexp(u, -u) - np.log(2)
    return (
        -79.047 * (np.mean(log_cosh) - 0.37457) ** 2
        - 7.4129 * np.mean(u * np.exp(-(u**2) / 2)) ** 2
    )


def _likelihood_ratio(x: np.ndarray, y: np.ndarray) -> float:
    """Log-likelihood per sample of "x causes y", less that of "y causes x".

    Both variables are standardized. Hyvärinen and Smith (2013), equation 2.
    """
    r = np.mean(x * y)
    x_given_y, y_given_x = x - r * y, y - r * x
    return (_entropy(y) + _entropy(x_given_y / x_given_y.std())) - (
        _entropy(x) + _entropy(y_given_x / y_given_x.std())
    )


def _estimate_effects(Z: np.ndarray, scale: np.ndarray, causal_order: List[int]) -> np.ndarray:
    """Estimate adjacency matrix given causal ordering.

    For each variable in order, regress on all prior variables. Coefficients above two
    standard errors (~95% significance) indicate edges. The regressions use the
    standardized data Z; the result is in the units of the data.
    """
    n_samples, n_vars = Z.shape
    B = np.zeros((n_vars, n_vars))

    for k in range(1, n_vars):
        j, parents = causal_order[k], causal_order[:k]
        pseudo_inverse = np.linalg.pinv(Z[:, parents])
        coeffs = pseudo_inverse @ Z[:, j]
        residuals = Z[:, j] - Z[:, parents] @ coeffs
        mse = residuals @ residuals / (n_samples - k - 1)
        se = np.sqrt(mse) * np.linalg.norm(pseudo_inverse, axis=1)
        significant = np.abs(coeffs) > 2 * se
        B[parents, j] = np.where(significant, coeffs * scale[j] / scale[parents], 0)

    return B


def bootstrap_lingam(
    data: np.ndarray,
    n_bootstrap: int = 100,
    method: str = "direct",
    seed: Optional[int] = None,
    verbose: bool = False,
) -> Tuple[LiNGAMResult, np.ndarray]:
    """Bootstrap LiNGAM for edge confidence estimation.

    Runs LiNGAM on bootstrap samples and returns edge frequencies.

    Parameters
    ----------
    data : np.ndarray
        Data matrix.
    n_bootstrap : int
        Number of bootstrap samples.
    method : str
        "direct" for DirectLiNGAM, "ica" for ICA-LiNGAM.
    seed : int, optional
        Random seed.
    verbose : bool
        Print progress.

    Returns
    -------
    result : LiNGAMResult
        Result from full data.
    edge_frequencies : np.ndarray
        Matrix of edge detection frequencies (0 to 1). Bootstrap samples in which a
        variable is constant, or a linear combination of the others, do not count; a
        warning says how many there were.

    Example
    -------
    >>> result, freqs = bootstrap_lingam(data, n_bootstrap=100)
    >>> # High confidence edges
    >>> high_conf = np.where(freqs > 0.8)
    >>> for i, j in zip(*high_conf):
    ...     print(f"Edge {i} -> {j}: {freqs[i,j]:.0%} confidence")
    """
    rng = np.random.default_rng(seed)
    n_samples, n_vars = data.shape

    # Select method
    lingam_func = direct_lingam if method == "direct" else ica_lingam

    # Run on full data
    full_result = lingam_func(data, seed=seed, verbose=verbose)

    # Bootstrap
    edge_counts = np.zeros((n_vars, n_vars))
    n_skipped = 0

    for b in range(n_bootstrap):
        # Bootstrap sample
        indices = rng.choice(n_samples, size=n_samples, replace=True)
        data_boot = data[indices]

        # Run LiNGAM. The full data passed its checks, so an error is about this sample
        try:
            boot_result = lingam_func(data_boot, seed=seed if seed is None else seed + b)
        except ValueError:
            n_skipped += 1
            continue

        # Count edges
        B_boot = boot_result.adjacency_matrix
        edge_counts += B_boot != 0

        if verbose and (b + 1) % 20 == 0:
            print(f"Bootstrap {b + 1}/{n_bootstrap}")

    if n_skipped == n_bootstrap:
        raise ValueError("no bootstrap sample could be used")
    if n_skipped:
        warnings.warn(
            f"{n_skipped} of {n_bootstrap} bootstrap samples were skipped: in them, a variable "
            "is constant or a linear combination of the others.",
            stacklevel=2,
        )
    edge_frequencies = edge_counts / (n_bootstrap - n_skipped)

    return full_result, edge_frequencies


# =============================================================================
# Non-Gaussianity Diagnostics
# =============================================================================


def check_non_gaussianity(data: np.ndarray, alpha: float = 0.05) -> dict:
    """Check non-Gaussianity assumption for LiNGAM.

    LiNGAM requires at most one Gaussian variable. This function
    tests each variable for Gaussianity.

    Parameters
    ----------
    data : np.ndarray
        Data matrix.
    alpha : float
        Significance level for normality tests.

    Returns
    -------
    dict
        Diagnostic results including:
        - 'gaussian_vars': Indices of Gaussian variables
        - 'non_gaussian_vars': Indices of non-Gaussian variables
        - 'kurtosis': Excess kurtosis for each variable
        - 'skewness': Skewness for each variable
        - 'lingam_applicable': Whether LiNGAM assumptions hold
    """
    n_vars = data.shape[1]

    gaussian_vars = []
    non_gaussian_vars = []
    kurtosis = []
    skewness = []

    for j in range(n_vars):
        x = data[:, j]

        # Shapiro-Wilk test (if n <= 5000)
        if len(x) <= 5000:
            _, p_value = stats.shapiro(x)
        else:
            # Use D'Agostino-Pearson for larger samples
            _, p_value = stats.normaltest(x)

        if p_value > alpha:
            gaussian_vars.append(j)
        else:
            non_gaussian_vars.append(j)

        kurtosis.append(stats.kurtosis(x))
        skewness.append(stats.skew(x))

    # LiNGAM requires at most 1 Gaussian variable
    lingam_applicable = len(gaussian_vars) <= 1

    return {
        "gaussian_vars": gaussian_vars,
        "non_gaussian_vars": non_gaussian_vars,
        "kurtosis": np.array(kurtosis),
        "skewness": np.array(skewness),
        "lingam_applicable": lingam_applicable,
        "n_gaussian": len(gaussian_vars),
        "n_non_gaussian": len(non_gaussian_vars),
    }
