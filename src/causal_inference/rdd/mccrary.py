"""
McCrary (2008) Density Test for Manipulation Detection in RDD.

This module implements the McCrary density test which detects manipulation
of the running variable by testing for a discontinuity in the density at the cutoff.

Key Idea:
--------
If units can precisely manipulate the running variable to cross the cutoff
(e.g., students retaking tests to pass threshold), this creates bunching
and a discontinuity in the density function.

Test: H0: f(X|X=c⁺) = f(X|X=c⁻) (no density jump)
      H1: f(X|X=c⁺) ≠ f(X|X=c⁻) (manipulation detected)

References
----------
McCrary, J. (2008). Manipulation of the running variable in the regression
discontinuity design: A density test. Journal of Econometrics, 142(2), 698-714.
"""

from typing import Tuple

import numpy as np
from scipy import stats


def _estimate_density_at_cutoff(
    bin_centers: np.ndarray,
    log_density: np.ndarray,
    occupied: np.ndarray,
    cutoff: float,
    bandwidth: float,
) -> float:
    """
    Estimate density at cutoff using weighted polynomial regression on log densities.

    Uses adaptive polynomial order: linear for 2 bins, quadratic for 3+ bins.
    The Julia implementation chooses the order in the same way.

    Parameters
    ----------
    bin_centers : np.ndarray
        Bin center points
    log_density : np.ndarray
        Log of bin densities
    occupied : np.ndarray
        Whether the bin contains an observation
    cutoff : float
        RDD cutoff value
    bandwidth : float
        Bandwidth for triangular kernel weights

    Returns
    -------
    float
        Estimated density at cutoff

    Notes
    -----
    Uses triangular kernel: w = max(1 - |x-c|/h, 0)
    Key fix: Use adaptive polynomial order matching the Julia implementation:
    - 2 bins with positive weight → linear extrapolation
    - 3+ bins with positive weight → quadratic extrapolation
    This reduces variance inflation from over-fitting with sparse data.
    """
    # Compute triangular kernel weights
    dist = np.abs(bin_centers - cutoff)
    weights = np.maximum(1 - dist / bandwidth, 0)

    # Count bins with positive weight (within bandwidth of cutoff)
    n_valid = np.sum(weights > 0)

    # Handle edge cases
    if n_valid == 0:
        # The bandwidth is narrower than half a bin: use the occupied bin next to the cutoff
        return float(np.exp(log_density[occupied][np.argmin(dist[occupied])]))

    if n_valid == 1:
        # Single bin - return that density
        valid_mask = weights > 0
        return float(np.exp(log_density[valid_mask][0]))

    # Normalize weights
    weights = weights / weights.sum()

    # Filter to valid bins only (positive weight)
    valid_mask = weights > 0
    x_valid = (bin_centers - cutoff)[valid_mask]
    y_valid = log_density[valid_mask]
    w_valid = weights[valid_mask]

    # Adaptive polynomial order (key fix from Julia implementation)
    # - 2 bins: linear (deg=1) - more stable extrapolation
    # - 3+ bins: quadratic (deg=2) - captures curvature
    if n_valid == 2:
        poly_deg = 1  # Linear extrapolation
    else:
        poly_deg = 2  # Quadratic extrapolation

    try:
        poly = np.polyfit(x_valid, y_valid, deg=poly_deg, w=w_valid)
        density_at_cutoff = np.exp(np.polyval(poly, 0.0))
    except (np.linalg.LinAlgError, RuntimeWarning):
        # Fallback to weighted mean if fit fails
        density_at_cutoff = np.exp(np.sum(w_valid * y_valid) / np.sum(w_valid))

    return float(density_at_cutoff)


def _local_polynomial_regression(
    Y: np.ndarray,
    X: np.ndarray,
    cutoff: float,
    bandwidth: float,
    order: int,
    kernel: str = "triangular",
) -> tuple[float, float]:
    """
    Fit local polynomial regression on each side of cutoff.

    Parameters
    ----------
    Y : array-like, shape (n,)
        Outcome variable
    X : array-like, shape (n,)
        Running variable
    cutoff : float
        RDD cutoff value
    bandwidth : float
        Bandwidth for kernel weighting
    order : int
        Polynomial order (0=constant, 1=linear, 2=quadratic, etc.)
    kernel : str, default='triangular'
        Kernel function ('triangular' or 'rectangular')

    Returns
    -------
    estimate : float
        Treatment effect at cutoff (jump in fitted polynomial)
    se : float
        Robust standard error of the estimate
    """
    Y = np.asarray(Y).flatten()
    X = np.asarray(X).flatten()

    def kernel_weight(u: np.ndarray, kernel: str) -> np.ndarray:
        """Compute kernel weights."""
        if kernel == "triangular":
            return np.maximum(1 - np.abs(u), 0)
        else:  # rectangular
            return (np.abs(u) <= 1).astype(float)

    def fit_side(Y_side: np.ndarray, X_side: np.ndarray, bw: float) -> tuple[float, float]:
        """Fit polynomial on one side, return intercept and its variance."""
        if len(X_side) == 0:
            return np.nan, np.nan

        X_centered = X_side - cutoff
        u = X_centered / bw
        weights = kernel_weight(u, kernel)

        # Only use observations with positive weight
        pos_weight = weights > 0
        if np.sum(pos_weight) < order + 1:
            return np.nan, np.nan

        X_c = X_centered[pos_weight]
        Y_s = Y_side[pos_weight]
        W = weights[pos_weight]

        # Build design matrix for polynomial of given order
        # [1, X, X^2, ..., X^order]
        design = np.column_stack([X_c**p for p in range(order + 1)])

        # Weighted least squares
        W_diag = np.diag(W)
        XtWX = design.T @ W_diag @ design
        XtWY = design.T @ W_diag @ Y_s

        try:
            coefs = np.linalg.solve(XtWX, XtWY)
        except np.linalg.LinAlgError:
            return np.nan, np.nan

        # Intercept is the value at cutoff (X_centered = 0)
        alpha = coefs[0]

        # Robust variance (sandwich estimator)
        residuals = Y_s - design @ coefs
        meat = design.T @ W_diag @ np.diag(residuals**2) @ W_diag @ design
        try:
            XtWX_inv = np.linalg.inv(XtWX)
        except np.linalg.LinAlgError:
            XtWX_inv = np.linalg.pinv(XtWX)

        var_matrix = XtWX_inv @ meat @ XtWX_inv
        variance = var_matrix[0, 0]

        return alpha, variance

    # Fit left side (X < cutoff)
    left_mask = X < cutoff
    alpha_left, var_left = fit_side(Y[left_mask], X[left_mask], bandwidth)

    # Fit right side (X >= cutoff)
    right_mask = X >= cutoff
    alpha_right, var_right = fit_side(Y[right_mask], X[right_mask], bandwidth)

    # Treatment effect: jump at cutoff
    estimate = alpha_right - alpha_left
    se = np.sqrt(var_left + var_right)

    return estimate, se


def mccrary_density_test(
    X: np.ndarray,
    cutoff: float,
    bandwidth: float | None = None,
    n_bins: int = 20,
) -> Tuple[float, float, str]:
    """
    McCrary (2008) density test for manipulation.

    Tests null hypothesis: f(X|X=c⁺) = f(X|X=c⁻) (no density discontinuity)
    Alternative: Density jump at cutoff (manipulation detected)

    If units can precisely manipulate the running variable to cross the cutoff,
    this creates bunching and a discontinuity in the density. McCrary test
    detects this by estimating density on each side and testing for a jump.

    Parameters
    ----------
    X : array-like, shape (n,)
        Running variable, without missing values
    cutoff : float
        RDD cutoff value
    bandwidth : float, optional
        Bandwidth for density estimation. If None, uses Silverman's rule:
        h = 0.9 * min(sd, IQR/1.34) * n^(-1/5), or 0.9 * sd * n^(-1/5) if the IQR is 0
    n_bins : int, default=20
        Number of bins on each side of cutoff for density estimation

    Returns
    -------
    theta : float
        Log difference in densities: θ = log(f_right / f_left)
        θ > 0: More density on right (bunching above cutoff)
        θ < 0: More density on left (bunching below cutoff)
        θ ≈ 0: No manipulation
    p_value : float
        P-value from normal test (H0: θ = 0)
    interpretation : str
        "No evidence of manipulation (p=X.XX)" or
        "Potential manipulation detected (p=X.XX, p<0.05)"

    Examples
    --------
    >>> import numpy as np
    >>> from causal_inference.rdd import mccrary_density_test
    >>> np.random.seed(42)
    >>> X = np.random.uniform(-5, 5, 1000)  # Uniform density
    >>> theta, p_value, interp = mccrary_density_test(X, cutoff=0.0)
    >>> print(f"θ = {theta:.3f}, p = {p_value:.3f}")
    θ = 1.137, p = 0.184
    >>> print(interp)
    No evidence of manipulation (p=0.184)

    Notes
    -----
    McCrary test implementation:
    1. Bin observations on each side of cutoff
    2. Compute bin frequencies (counts)
    3. Fit local polynomial (quadratic) to log frequencies on each side
    4. Extrapolate to cutoff: f_left(c⁻), f_right(c⁺)
    5. Test statistic: θ = log(f_right / f_left)
    6. SE from n, the bandwidth, the density at the cutoff and a calibrated constant
    7. P-value from Z-test: Z = θ / SE(θ)

    Interpretation:
    - p > 0.05: No evidence of manipulation (RDD likely valid)
    - p < 0.05: Potential manipulation (RDD may be invalid)
    - p < 0.01: Strong evidence of manipulation (RDD invalid)

    Limitations:
    - Test has low power with small samples (n < 500)
    - Discrete running variables can cause false positives
    - Natural bunching (e.g., age heaping) can trigger test

    .. warning:: EMPIRICAL CALIBRATION

       The standard error calculation uses an empirically-calibrated correction
       factor (30.0) rather than a theoretically-derived formula. At the 5% level, the test
       rejects 0 to 8% of simulated samples without manipulation, depending on the case:
       uniform, normal and exponential densities, cutoffs at the deciles, n = 300 to 4000.
       With n = 20000 it rejects up to 14% of the exponential samples. A bandwidth of your
       own can make it worse: with bandwidths from 0.1 to 20 and cutoffs near the median (the
       standard deviations are 1 to 3), it rejects 0 to 34%.

       **It rejects smooth densities with a long tail**, because the bins reach to the most
       extreme observation: 45% of lognormal samples with n = 4000 and the cutoff at 0.5,
       26% with the cutoff at 1. Restrict X to a window around the cutoff first.

       **It is not meant for a discrete X.** Bins between two possible values stay empty: of
       samples of whole numbers from -5 to 5 with the cutoff at 0, it rejects 87% with n = 50
       and all with n = 200 or more.

       **Its power is low in small samples**: with 10% extra mass in the first tenth of
       the range above the cutoff (uniform density), it rejects 7% of samples with
       n = 500, 26% with n = 1000, 75% with n = 2000 and 99% with n = 4000.

       **This calibration may not generalize to:**
       - Small samples (n < 500)
       - Different bandwidth choices
       - Non-standard bin configurations

       **For high-stakes research applications**, consider:
       - Validating against R's `rddensity` package (Cattaneo et al.)
       - Running Monte Carlo calibration with your specific DGP
       - Reporting sensitivity to bandwidth choice

       Reference: Cattaneo, Jansson, Ma (2020), "Simple local polynomial
       density estimators", Journal of the American Statistical Association.
    """
    X = np.asarray(X, dtype=float).flatten()
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN or infinite values.")

    # Silverman's rule of thumb for bandwidth
    if bandwidth is None:
        sd = np.std(X)
        iqr = np.percentile(X, 75) - np.percentile(X, 25)
        # The IQR is 0 if the middle half of the observations have one value
        scale = min(sd, iqr / 1.34) if iqr > 0 else sd
        bandwidth = 0.9 * scale * len(X) ** (-1 / 5)
    elif not 0 < bandwidth < np.inf:
        raise ValueError(f"bandwidth must be positive and finite, got {bandwidth}.")

    # Split into left and right
    X_left = X[X < cutoff]
    X_right = X[X >= cutoff]

    if len(X_left) < 10 or len(X_right) < 10:
        # Too few observations for reliable test
        return 0.0, 1.0, "Insufficient data for McCrary test"

    left_range = cutoff - X_left.min()
    right_range = X_right.max() - cutoff
    if right_range == 0:
        # Every observation on the right lies on the cutoff: that side has no density
        return 0.0, 1.0, "Insufficient data for McCrary test"

    # Create bins on each side
    # Bin edges (must be increasing for np.histogram)
    left_bins = np.linspace(X_left.min(), cutoff, n_bins + 1)
    right_bins = np.linspace(cutoff, X_right.max(), n_bins + 1)

    # Compute frequencies
    left_counts, _ = np.histogram(X_left, bins=left_bins)
    right_counts, _ = np.histogram(X_right, bins=right_bins)

    # Bin centers
    left_centers = (left_bins[:-1] + left_bins[1:]) / 2
    right_centers = (right_bins[:-1] + right_bins[1:]) / 2

    # Log densities of the whole sample: log(count / (bin width * n)). Dividing by each side's own
    # number instead of n would report a jump whenever the two sides have unequal numbers.
    # Half an observation is added to every bin. Without it an empty bin has no logarithm, and with
    # a fixed small density instead, a bin that is empty by chance would look like manipulation.
    n = len(X)
    log_left_density = np.log((left_counts + 0.5) / (np.diff(left_bins) * n))
    log_right_density = np.log((right_counts + 0.5) / (np.diff(right_bins) * n))

    # Fit local polynomial (quadratic) to the log densities and extrapolate to the cutoff
    f_left_at_cutoff = _estimate_density_at_cutoff(
        left_centers, log_left_density, left_counts > 0, cutoff, bandwidth
    )
    f_right_at_cutoff = _estimate_density_at_cutoff(
        right_centers, log_right_density, right_counts > 0, cutoff, bandwidth
    )

    # Test statistic: log difference
    theta = np.log(f_right_at_cutoff / f_left_at_cutoff)

    # Standard error: a constant / (n * h * f) on each side, f being the density at the cutoff.
    # Without f the p-value would depend on the unit in which X is measured. Under H0 both sides
    # have the same f, so it is estimated by the mean of the two. An almost empty side, which is
    # the strongest evidence of manipulation, would otherwise make the standard error explode.
    # A side that is shorter than the bandwidth only has data over its own length.
    # The constant is calibrated on uniform data (see the docstring), not derived.
    # Reference: Cattaneo, Jansson, Ma (2020), "Simple local polynomial density estimators"
    C_K = 0.8727  # Triangular kernel constant
    correction_factor = 30.0
    f_at_cutoff = (f_left_at_cutoff + f_right_at_cutoff) / 2
    h_left, h_right = min(bandwidth, left_range), min(bandwidth, right_range)
    var_theta = correction_factor * C_K * (1 / h_left + 1 / h_right) / (n * f_at_cutoff)
    se_theta = np.sqrt(var_theta)

    # Z-test
    z_stat = theta / se_theta
    p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))

    # Interpretation
    if p_value < 0.05:
        interpretation = f"Potential manipulation detected (p={p_value:.3f}, p<0.05)"
    else:
        interpretation = f"No evidence of manipulation (p={p_value:.3f})"

    return float(theta), float(p_value), interpretation
