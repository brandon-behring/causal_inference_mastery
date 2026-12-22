"""
Weak Instrument Diagnostics for Instrumental Variables.

This module provides diagnostic tools for detecting and handling weak instruments
in IV regression. Key diagnostics include Stock-Yogo critical values, Cragg-Donald
statistic, and Anderson-Rubin confidence intervals.

References
----------
- Stock, J. H., & Yogo, M. (2005). Testing for weak instruments in linear IV regression.
  In D. W. K. Andrews & J. H. Stock (Eds.), Identification and Inference for Econometric
  Models: Essays in Honor of Thomas Rothenberg (pp. 80-108). Cambridge University Press.
- Anderson, T. W., & Rubin, H. (1949). Estimation of the parameters of a single equation
  in a complete system of stochastic equations. Annals of Mathematical Statistics, 20(1), 46-63.
- Angrist & Pischke (2009). Mostly Harmless Econometrics, Section 4.6.
"""

from typing import Callable, Dict, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import linalg, stats

from ..utils.validation import validate_iv_inputs


# Stock-Yogo (2005) Critical Values for Weak Instrument Test
# Table shows critical values for first-stage F-statistic
# Null hypothesis: Maximum bias of 2SLS estimator exceeds r% of OLS bias
# Rows: Number of instruments (q)
# Columns: Number of endogenous regressors (p)
# Values: Critical values at 10% maximal bias

STOCK_YOGO_CRITICAL_VALUES = {
    "10pct_maximal_bias": {
        # q instruments, p endogenous → critical value
        (1, 1): 16.38,  # 1 instrument, 1 endogenous
        (2, 1): 19.93,
        (3, 1): 22.30,
        (4, 1): 24.58,
        (5, 1): 26.87,
        (10, 1): 38.54,
        (1, 2): 7.03,  # 1 instrument, 2 endogenous (underidentified)
        (2, 2): 11.04,
        (3, 2): 13.43,
        (4, 2): 15.09,
        (5, 2): 16.76,
    },
    "15pct_maximal_bias": {
        (1, 1): 8.96,
        (2, 1): 11.59,
        (3, 1): 12.83,
        (4, 1): 13.96,
        (5, 1): 15.09,
        (10, 1): 22.30,
        (2, 2): 7.56,
        (3, 2): 9.48,
        (4, 2): 10.83,
        (5, 2): 12.20,
    },
    "20pct_maximal_bias": {
        (1, 1): 6.66,
        (2, 1): 8.75,
        (3, 1): 9.93,
        (4, 1): 11.04,
        (5, 1): 12.20,
        (10, 1): 18.37,
        (2, 2): 6.28,
        (3, 2): 8.00,
        (4, 2): 9.31,
        (5, 2): 10.63,
    },
}


def classify_instrument_strength(
    f_statistic: float,
    n_instruments: int = 1,
    n_endogenous: int = 1,
    bias_threshold: Literal["10pct", "15pct", "20pct"] = "10pct",
) -> Tuple[str, float, str]:
    """
    Classify instrument strength using Stock-Yogo critical values.

    Parameters
    ----------
    f_statistic : float
        First-stage F-statistic for joint significance of instruments.
    n_instruments : int, default=1
        Number of instrumental variables (q).
    n_endogenous : int, default=1
        Number of endogenous regressors (p).
    bias_threshold : {"10pct", "15pct", "20pct"}, default="10pct"
        Maximal bias threshold (10%, 15%, or 20% of OLS bias).

    Returns
    -------
    classification : str
        One of: "strong", "weak", "very_weak"
    critical_value : float
        Stock-Yogo critical value for given (q, p) and bias threshold.
        Returns np.nan if no critical value available.
    interpretation : str
        Human-readable interpretation of the result.

    Notes
    -----
    Classification rules:
    - Strong: F > critical value (instruments pass Stock-Yogo test)
    - Weak: 10 < F <= critical value (instruments fail Stock-Yogo test)
    - Very weak: F <= 10 (instruments are severely weak)

    If no critical value is available (e.g., q=1, p>2), uses rule of thumb:
    - Strong: F > 20 (conventional threshold from Angrist & Pischke)
    - Weak: 10 < F <= 20
    - Very weak: F <= 10

    Examples
    --------
    >>> classify_instrument_strength(f_statistic=25.0, n_instruments=1, n_endogenous=1)
    ('strong', 16.38, 'Instruments pass Stock-Yogo test (F=25.00 > 16.38)')

    >>> classify_instrument_strength(f_statistic=12.0, n_instruments=1, n_endogenous=1)
    ('weak', 16.38, 'Instruments fail Stock-Yogo test (F=12.00 <= 16.38)')

    >>> classify_instrument_strength(f_statistic=8.0, n_instruments=1, n_endogenous=1)
    ('very_weak', 16.38, 'Instruments are severely weak (F=8.00 <= 10)')
    """
    # Get critical value from Stock-Yogo table
    key = f"{bias_threshold}_maximal_bias"
    critical_value = STOCK_YOGO_CRITICAL_VALUES[key].get((n_instruments, n_endogenous), np.nan)

    # Classify using critical value if available
    if not np.isnan(critical_value):
        if f_statistic > critical_value:
            classification = "strong"
            interpretation = (
                f"Instruments pass Stock-Yogo test (F={f_statistic:.2f} > {critical_value:.2f})"
            )
        elif f_statistic > 10:
            classification = "weak"
            interpretation = (
                f"Instruments fail Stock-Yogo test (F={f_statistic:.2f} <= {critical_value:.2f})"
            )
        else:
            classification = "very_weak"
            interpretation = f"Instruments are severely weak (F={f_statistic:.2f} <= 10)"
    else:
        # Fallback to rule of thumb (Angrist & Pischke 2009)
        if f_statistic > 20:
            classification = "strong"
            interpretation = f"Instruments likely strong (F={f_statistic:.2f} > 20, rule of thumb)"
        elif f_statistic > 10:
            classification = "weak"
            interpretation = (
                f"Instruments may be weak (10 < F={f_statistic:.2f} <= 20, rule of thumb)"
            )
        else:
            classification = "very_weak"
            interpretation = f"Instruments are severely weak (F={f_statistic:.2f} <= 10)"

    return classification, critical_value, interpretation


def _as_matrices(
    Y: np.ndarray, D: np.ndarray, Z: np.ndarray, X: Optional[np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Convert the inputs to float arrays, all but Y with two dimensions, and validate them."""
    if X is not None and np.size(X) == 0:
        X = None
    Y = np.asarray(Y, dtype=float).flatten()
    D, Z, X = (
        None if A is None else np.asarray(A, dtype=float).reshape(len(A), -1) for A in (D, Z, X)
    )
    validate_iv_inputs(Y, D, Z, X)
    return Y, D, Z, X


# The share of its length below which a column counts as zero. The rounding errors of a column are
# proportional to its length, whatever the number of rows. What they leave of a column that is zero
# in exact arithmetic is less than 10 eps, so 100 eps is a safe limit.
_ROUNDING_LEVEL = 100 * np.finfo(float).eps


def _basis(A: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """
    Orthonormal basis of the columns of A, which is `reference` with other columns partialled out.

    A column is redundant, and adds nothing to the basis, if it is zero up to rounding, compared
    with its length in `reference`, once the columns kept before it are partialled out.
    """
    lengths = np.linalg.norm(reference, axis=0)
    Q, R, _ = linalg.qr(A / np.where(lengths > 0, lengths, 1), mode="economic", pivoting=True)
    return Q[:, np.abs(np.diag(R)) > _ROUNDING_LEVEL]


def _iv_projections(
    Z: np.ndarray, X: Optional[np.ndarray]
) -> tuple[Callable[[np.ndarray], np.ndarray], np.ndarray, int]:
    """
    The projections behind the weak-instrument statistics.

    Returns
    -------
    partial_out : callable
        Residuals of the columns of an array after a regression on the constant and the controls X.
    instruments : ndarray, shape (n, q)
        Orthonormal basis of partial_out(Z).
    df : int
        n - q - rank(X) - 1

    Raises
    ------
    ValueError
        If there are too few observations, or if the instruments are collinear, with each other or
        with the controls.
    """
    n, q = Z.shape
    controls = np.zeros((n, 0)) if X is None else _basis(X - X.mean(axis=0), X)

    def partial_out(A: np.ndarray) -> np.ndarray:
        centered = A - A.mean(axis=0)
        return centered - controls @ (controls.T @ centered)

    df = n - q - controls.shape[1] - 1
    if df <= 0:
        raise ValueError(
            f"{n} observations are too few for {q} instruments and "
            f"{0 if X is None else X.shape[1]} controls."
        )
    instruments = _basis(partial_out(Z), Z)
    if instruments.shape[1] < q:
        raise ValueError("The instruments are collinear, with each other or with the controls.")
    return partial_out, instruments, df


def _split_moments(V: np.ndarray, instruments: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return V'P_Z V and V'(I - P_Z)V: the part that the instruments explain, and the rest."""
    loadings = instruments.T @ V
    residuals = V - instruments @ loadings
    return loadings.T @ loadings, residuals.T @ residuals


def _f_statistic(explained: float, unexplained: float) -> float:
    """Ratio of two mean squares. 0 / 0 is 0: rounding errors alone are no evidence."""
    if explained <= 0:
        return 0.0
    return float(explained / unexplained) if unexplained > 0 else np.inf


def _partial_out_treatment(
    partial_out: Callable[[np.ndarray], np.ndarray], D: np.ndarray
) -> np.ndarray:
    """Partial out the constant and the controls, and check that D still varies."""
    D_partialled = partial_out(D)
    if np.any(np.linalg.norm(D_partialled, axis=0) <= _ROUNDING_LEVEL * np.linalg.norm(D, axis=0)):
        raise ValueError("D does not vary once the controls are partialled out.")
    return D_partialled


def cragg_donald_statistic(
    Y: np.ndarray,
    D: np.ndarray,
    Z: np.ndarray,
    X: Optional[np.ndarray] = None,
) -> float:
    """
    Compute Cragg-Donald statistic for weak instrument test.

    The Cragg-Donald (CD) statistic is a multivariate generalization of the
    first-stage F-statistic. It tests whether instruments are weak when there
    are multiple endogenous regressors (p > 1).

    Parameters
    ----------
    Y : array-like, shape (n,)
        Outcome variable (not used in calculation, but kept for API consistency).
    D : array-like, shape (n, p)
        Endogenous regressors (p endogenous variables).
    Z : array-like, shape (n, q)
        Instrumental variables (q instruments).
    X : array-like, shape (n, k), optional
        Exogenous controls.

    Returns
    -------
    cd_stat : float
        Cragg-Donald statistic. Compare to Stock-Yogo critical values.

    Notes
    -----
    The Cragg-Donald statistic is defined as:

        CD = min eigenvalue of Σ̂⁻¹ (D' P_Z D / q)

    where the constant and the controls are partialled out of D and Z, and:
    - P_Z is the projection onto the q instruments
    - Σ̂ is the residual covariance matrix of the first stage, with n - q - k - 1 degrees of freedom

    With one endogenous variable, CD is the first-stage F-statistic.

    References
    ----------
    Cragg, J. G., & Donald, S. G. (1993). Testing identifiability and
    specification in instrumental variable models. Econometric Theory, 9(2), 222-240.

    Examples
    --------
    >>> import numpy as np
    >>> from causal_inference.iv import cragg_donald_statistic
    >>> rng = np.random.default_rng(42)
    >>> Z = rng.normal(size=(1000, 2))  # 2 instruments
    >>> D = Z @ [[0.5, 0.1], [0.1, 0.4]] + rng.normal(size=(1000, 2))  # 2 endogenous
    >>> Y = D @ [0.2, 0.1] + rng.normal(size=1000)
    >>> print(f"Cragg-Donald: {cragg_donald_statistic(Y, D, Z):.1f}")
    Cragg-Donald: 50.1
    """
    _, D, Z, X = _as_matrices(Y, D, Z, X)
    partial_out, instruments, df = _iv_projections(Z, X)
    # The statistic depends only on the space of the endogenous variables, so a basis will do
    basis = _basis(_partial_out_treatment(partial_out, D), D)
    if basis.shape[1] < D.shape[1]:
        raise ValueError("The endogenous variables are collinear, given the controls.")
    explained, unexplained = _split_moments(basis, instruments)

    # The combination v that the instruments explain least. explained + unexplained is the identity
    v = linalg.eigh(unexplained)[1][:, -1]
    return _f_statistic(v @ explained @ v / Z.shape[1], v @ unexplained @ v / df)


def anderson_rubin_test(
    Y: np.ndarray,
    D: np.ndarray,
    Z: np.ndarray,
    X: Optional[np.ndarray] = None,
    alpha: float = 0.05,
) -> Tuple[float, float, Tuple[float, float]]:
    """
    Anderson-Rubin test and confidence interval for IV regression.

    The Anderson-Rubin (AR) test is robust to weak instruments. It inverts
    the AR statistic to construct a confidence interval for the treatment effect.

    Parameters
    ----------
    Y : array-like, shape (n,)
        Outcome variable.
    D : array-like, shape (n,) or (n, 1)
        Endogenous treatment variable (currently supports p=1 only).
    Z : array-like, shape (n,) or (n, q)
        Instrumental variables.
    X : array-like, shape (n, k), optional
        Exogenous controls.
    alpha : float, default=0.05
        Significance level (default: 95% CI).

    Returns
    -------
    ar_statistic : float
        Anderson-Rubin test statistic for H₀: β = 0 (F-distributed).
    p_value : float
        P-value for test of H₀: β = 0.
    ci : tuple of (float, float)
        (1 - alpha) confidence interval for treatment effect. It is (-inf, inf) if the confidence
        set is unbounded, and (nan, nan) if the set is empty. An unbounded set can be every β
        outside an interval, so (-inf, inf) can contain 0 although p_value < alpha.

    Notes
    -----
    The AR statistic tests the null hypothesis H₀: β = β₀ by checking
    whether the reduced-form residuals (Y - β₀ D) are uncorrelated with
    instruments Z.

    AR statistic:
        AR(β₀) = [ũ' P_Z ũ / q] / [ũ' (I - P_Z) ũ / (n - q - k - 1)],  ũ = Y - β₀ D

    where the constant and the k controls are partialled out of Y, D and Z, and P_Z is the
    projection onto the q instruments. It is the F statistic of the instruments in the regression
    of Y - β₀ D on the constant, the controls and the instruments. Redundant controls do not count.

    Under H₀, AR(β₀) ~ F(q, n - q - k - 1), however weak the instruments are.

    The confidence set {β : AR(β) <= F_{1-α}(q, n - q - k - 1)} solves a quadratic inequality. If
    the first-stage F does not exceed that critical value either, the set is unbounded: every β, or
    every β outside an interval. If no β fits the instruments, the set is empty.

    **Important**: AR test is robust to weak instruments but has lower power
    than 2SLS when instruments are strong.

    References
    ----------
    Anderson, T. W., & Rubin, H. (1949). Estimation of the parameters of a single
    equation in a complete system of stochastic equations. Annals of Mathematical
    Statistics, 20(1), 46-63.

    Examples
    --------
    >>> import numpy as np
    >>> from causal_inference.iv import anderson_rubin_test
    >>> rng = np.random.default_rng(42)
    >>> Z = rng.normal(size=500)
    >>> D = 0.15 * Z + rng.normal(size=500)  # Weak instrument
    >>> Y = 0.5 * D + rng.normal(size=500)
    >>> ar_stat, p_val, ci = anderson_rubin_test(Y, D, Z)
    >>> print(f"AR CI: [{ci[0]:.2f}, {ci[1]:.2f}]")
    AR CI: [0.20, 2.25]
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}.")
    Y, D, Z, X = _as_matrices(Y, D, Z, X)
    if D.shape[1] > 1:
        raise ValueError(f"One endogenous variable is supported, got {D.shape[1]}.")

    partial_out, instruments, df = _iv_projections(Z, X)
    q = Z.shape[1]
    Y, D = partial_out(Y), _partial_out_treatment(partial_out, D[:, 0])

    # Y - βD = U + (center - β)D, where U is the OLS residual. The moments of U and D, each brought
    # to unit length, keep their digits in any unit, however small the noise in Y or in D.
    center = float(D @ Y / (D @ D))
    U = Y - center * D
    length_U, length_D = np.linalg.norm(U), np.linalg.norm(D)
    if length_U <= len(Y) * np.finfo(float).eps * np.linalg.norm(Y):
        U, length_U = np.zeros_like(U), 0.0  # Y is an exact linear function of D
    scale = float(length_U / length_D)
    moments = _split_moments(np.column_stack([U / (length_U or 1.0), D / length_D]), instruments)
    explained, unexplained = moments[0] / q, moments[1] / df

    # Test H₀: β = 0
    v = np.array([scale, center])
    ar_stat_zero = _f_statistic(v @ explained @ v, v @ unexplained @ v)
    p_value = float(stats.f.sf(ar_stat_zero, q, df))

    # Invert the test. With β = center + scale * δ, AR(β) <= critical value is the quadratic
    # inequality c_dd δ² - 2 c_ud δ + c_uu <= 0
    c = explained - stats.f.ppf(1 - alpha, q, df) * unexplained
    c_uu, c_ud, c_dd = c[0, 0], c[0, 1], c[1, 1]
    discriminant = c_ud**2 - c_uu * c_dd

    if c_dd <= 0:
        ci = (-np.inf, np.inf)
    elif discriminant < 0:
        ci = (np.nan, np.nan)
    else:
        middle, half_width = c_ud / c_dd, np.sqrt(discriminant) / c_dd
        ci = (
            float(center + scale * (middle - half_width)),
            float(center + scale * (middle + half_width)),
        )

    return ar_stat_zero, p_value, ci


def weak_instrument_summary(
    f_statistic: float,
    n_instruments: int,
    n_endogenous: int,
    cragg_donald: Optional[float] = None,
    ar_ci: Optional[Tuple[float, float]] = None,
) -> pd.DataFrame:
    """
    Generate comprehensive weak instrument diagnostic summary.

    Parameters
    ----------
    f_statistic : float
        First-stage F-statistic.
    n_instruments : int
        Number of instruments (q).
    n_endogenous : int
        Number of endogenous regressors (p).
    cragg_donald : float, optional
        Cragg-Donald statistic (for p > 1).
    ar_ci : tuple of (float, float), optional
        Anderson-Rubin confidence interval.

    Returns
    -------
    summary : pd.DataFrame
        Table with diagnostic results and interpretation.

    Examples
    --------
    >>> summary = weak_instrument_summary(
    ...     f_statistic=25.0,
    ...     n_instruments=1,
    ...     n_endogenous=1,
    ...     ar_ci=(0.08, 0.12)
    ... )
    >>> print(summary)
    """
    # Stock-Yogo classification
    classification, critical_value, interpretation = classify_instrument_strength(
        f_statistic, n_instruments, n_endogenous
    )

    # Build summary rows
    rows = []

    # First-stage F-statistic
    rows.append(
        {
            "Diagnostic": "First-Stage F-Statistic",
            "Value": f"{f_statistic:.2f}",
            "Interpretation": interpretation,
        }
    )

    # Stock-Yogo critical value
    if not np.isnan(critical_value):
        rows.append(
            {
                "Diagnostic": "Stock-Yogo Critical Value (10% bias)",
                "Value": f"{critical_value:.2f}",
                "Interpretation": f"Reject weak IV if F > {critical_value:.2f}",
            }
        )

    # Cragg-Donald statistic
    if cragg_donald is not None:
        rows.append(
            {
                "Diagnostic": "Cragg-Donald Statistic",
                "Value": f"{cragg_donald:.2f}",
                "Interpretation": "Multivariate weak IV test (compare to Stock-Yogo)",
            }
        )

    # Anderson-Rubin CI
    if ar_ci is not None:
        ci_lower, ci_upper = ar_ci
        if not (np.isnan(ci_lower) or np.isnan(ci_upper)):
            rows.append(
                {
                    "Diagnostic": "Anderson-Rubin 95% CI",
                    "Value": f"[{ci_lower:.3f}, {ci_upper:.3f}]",
                    "Interpretation": "Robust to weak instruments",
                }
            )

    # Overall recommendation
    if classification == "strong":
        recommendation = "✓ Instruments appear strong. 2SLS estimates are reliable."
    elif classification == "weak":
        recommendation = "⚠ Instruments may be weak. Consider LIML or AR CI."
    else:
        recommendation = "✗ Instruments are very weak. Use AR CI or find better instruments."

    rows.append({"Diagnostic": "Recommendation", "Value": "", "Interpretation": recommendation})

    return pd.DataFrame(rows)
