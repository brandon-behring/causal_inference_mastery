"""
Weak IV Robust Inference for Instrumental Variables

Implements inference procedures that remain valid even when instruments are weak
(first-stage F-statistic < 10). Unlike 2SLS/LIML/GMM which can have poor finite-sample
properties with weak instruments, these tests provide correct Type I error control
regardless of instrument strength.

# Implemented Tests

1. **Anderson-Rubin (AR) Test**: Tests H₀: β = β₀ using reduced-form F-statistic
   - Valid for any instrument strength
   - Conservative (lower power than Wald test when instruments are strong)
   - Can be inverted to form confidence sets

2. **Conditional Likelihood Ratio (CLR) Test** (Moreira, 2003): Tests H₀: β = β₀
   - Optimal power properties under weak instruments
   - Conditionally unbiased and similar
   - More powerful than AR test in many settings

# References

- Anderson, T. W., & Rubin, H. (1949). "Estimation of the parameters of a single
  equation in a complete system of stochastic equations." *Annals of Mathematical
  Statistics*, 20(1), 46-63.

- Moreira, M. J. (2003). "A conditional likelihood ratio test for structural models."
  *Econometrica*, 71(4), 1027-1048.

- Andrews, D. W., Moreira, M. J., & Stock, J. H. (2006). "Optimal two-sided invariant
  similar tests for instrumental variables regression." *Econometrica*, 74(3), 715-752.

- Stock, J. H., & Yogo, M. (2005). "Testing for Weak Instruments in Linear IV
  Regression." In *Identification and Inference for Econometric Models* (pp. 80-108).
  Cambridge University Press.
"""

using LinearAlgebra
using Distributions
using Statistics

"""
    AndersonRubin(; alpha=0.05)

Anderson-Rubin test for weak IV robust inference.

Tests H₀: β = β₀ by examining whether the reduced-form residuals have
zero projection onto the instruments. The test statistic is:

    AR(β₀) = (n-K-p-1) / K * (Y - β₀*D)'P_Z(Y - β₀*D) / [(Y - β₀*D)'M_Z(Y - β₀*D)]

Under H₀, AR ~ F(K, n-K-p-1) regardless of instrument strength.

# Fields
- `alpha`: Significance level for testing (default: 0.05)
- `grid_size`: Number of grid points at which `ci_set` is evaluated (default: 100)

# Advantages
- Valid for any instrument strength (including very weak instruments)
- Exact finite-sample size control under homoskedasticity
- Simple to compute

# Disadvantages
- Conservative (low power) when instruments are strong
- Confidence sets can be unbounded with very weak instruments
- Requires specifying null value β₀ (not a point estimator)

# Usage

```julia
# Test specific null hypothesis
estimator = AndersonRubin(alpha=0.05)
result = solve(problem, estimator, 2.0)

# Construct confidence set
ci = ar_confidence_set(problem, estimator)
```
"""
struct AndersonRubin <: AbstractIVEstimator
    alpha::Float64
    grid_size::Int

    function AndersonRubin(; alpha::Float64=0.05, grid_size::Int=100)
        if !(0 < alpha < 1)
            throw(ArgumentError("alpha must be in (0,1), got $alpha"))
        end
        if grid_size < 10
            throw(ArgumentError("grid_size must be at least 10, got $grid_size"))
        end
        new(alpha, grid_size)
    end
end

"""
    ConditionalLR(; alpha=0.05)

Conditional Likelihood Ratio (CLR) test for weak IV robust inference (Moreira, 2003).

More powerful than Anderson-Rubin test while maintaining validity under weak instruments.
The test statistic conditions on a sufficient statistic for the nuisance parameter
(reduced-form coefficients on instruments).

# Fields
- `alpha`: Significance level for testing (default: 0.05)
- `grid_size`: Number of grid points at which `ci_set` is evaluated (default: 100)

# Advantages
- Optimal power properties under weak instruments
- More powerful than AR test in most settings
- Conditional p-value by numerical integration

# Disadvantages
- More complex to compute than AR test
- Confidence sets can be unbounded with very weak instruments
- Its size is approximate in very small samples: at the 5% level it rejects a true hypothesis in
  5 to 6% of samples with n ≥ 50 and up to 10 instruments, in 8% with n = 20 and 10 instruments

# Usage

```julia
estimator = ConditionalLR(alpha=0.05)
result = solve(problem, estimator, 2.0)
```
"""
struct ConditionalLR <: AbstractIVEstimator
    alpha::Float64
    grid_size::Int

    function ConditionalLR(; alpha::Float64=0.05, grid_size::Int=100)
        if !(0 < alpha < 1)
            throw(ArgumentError("alpha must be in (0,1), got $alpha"))
        end
        if grid_size < 10
            throw(ArgumentError("grid_size must be at least 10, got $grid_size"))
        end
        new(alpha, grid_size)
    end
end

"""
    ar_test_statistic(y, d, Z, X, β₀)

Compute Anderson-Rubin test statistic for H₀: β = β₀.

# Arguments
- `y`: Outcome vector (n × 1)
- `d`: Treatment vector (n × 1)
- `Z`: Instrument matrix (n × K)
- `X`: Covariate matrix (n × p) or nothing
- `β₀`: Null hypothesis value

# Returns
- `ar_stat`: AR test statistic ~ F(K, n-K-p-1) under H₀
- `p_value`: P-value for one-sided upper-tail test (reject for large AR)
"""
function ar_test_statistic(
    y::Vector{T},
    d::Vector{T},
    Z::Matrix{T},
    X::Union{Matrix{T}, Nothing},
    β₀::T
) where {T<:Real}
    return float(T).(_ar_test(_structural_moments(y, d, Z, X), β₀))
end

# 0/0 counts as 0: rounding errors alone give no evidence against a hypothesis
_ratio(a, b) = a <= 0 ? zero(a) : a / b

"""
    _structural_moments(y, d, Z, X)

The second moments of `[U D]` that the Anderson-Rubin and CLR tests need, as a named tuple. The
constant and the covariates are partialled out, `U = Y - center * D` is the OLS residual, and both
columns have unit length. The moments therefore keep their digits in any unit, however small the
noise in Y or in D:

- `explained = [U D]'P_Z[U D]`: the part that the instruments explain
- `Ω = [U D]'M_Z[U D] / df`: the residual covariance
- `center`, and `scale = |U| / |D|`, which is zero if Y is an exact linear function of D
- `K` and `df`: number of instruments and residual degrees of freedom
"""
function _structural_moments(y, d, Z, X)
    partial_out, instruments, df = _iv_projections(Z, X)
    ỹ, d̃ = partial_out(y), partial_out(d)
    norm(d̃) > _rounding_level(eltype(d)) * norm(d) || throw(
        ArgumentError("The treatment does not vary once the covariates are partialled out"),
    )

    center = dot(d̃, ỹ) / dot(d̃, d̃)
    u = ỹ - center * d̃
    exact = norm(u) <= length(u) * eps() * norm(ỹ)
    UD = hcat(exact ? zero(u) : u / norm(u), d̃ / norm(d̃))

    loadings = instruments' * UD
    residuals = UD - instruments * loadings
    return (
        explained=loadings' * loadings,
        Ω=residuals' * residuals / df,
        center=center,
        scale=exact ? 0.0 : norm(u) / norm(d̃),
        K=size(Z, 2),
        df=df,
    )
end

# Y - βD as a combination of [U D], up to a factor
function _combination(m, β)
    # The slope of an exact linear function is known up to rounding
    m.scale == 0 && isapprox(β, m.center; rtol=1e-12) && return [1.0, 0.0]
    return [m.scale, m.center - β]
end

"""
    _ar_test(m, β) -> (F statistic, p-value)

Anderson-Rubin test of H₀: β = `β`, with the moments `m` of `_structural_moments`.
"""
function _ar_test(m, β)
    b = _combination(m, β)
    ar_stat = _ratio(b' * m.explained * b / m.K, max(b' * m.Ω * b, 0))
    return ar_stat, ccdf(FDist(m.K, m.df), ar_stat)
end

"""
    _ar_bounds(m, alpha) -> (lower, upper)

Bounds of the Anderson-Rubin confidence set. AR(β) ≤ F(1-alpha; K, df) is a quadratic inequality
in β, so no grid is needed. The bounds are (-Inf, Inf) if the set is unbounded (every β, or every
β outside an interval), and (NaN, NaN) if no β fits the instruments.
"""
function _ar_bounds(m, alpha)
    # With β = center + scale * δ, AR(β) ≤ critical value is c_dd δ² - 2 c_ud δ + c_uu ≤ 0
    c = m.explained / m.K - quantile(FDist(m.K, m.df), 1 - alpha) * m.Ω
    c_uu, c_ud, c_dd = c[1, 1], c[1, 2], c[2, 2]
    c_dd <= 0 && return (-Inf, Inf)

    discriminant = c_ud^2 - c_uu * c_dd
    discriminant < 0 && return (NaN, NaN)

    half_width = sqrt(discriminant) / c_dd
    middle = c_ud / c_dd
    return (m.center + m.scale * (middle - half_width), m.center + m.scale * (middle + half_width))
end

"""
    ar_confidence_set(problem::IVProblem, estimator::AndersonRubin; grid_min=-10, grid_max=10)

Construct confidence set for β by inverting Anderson-Rubin test.

# Arguments
- `problem`: IVProblem specification
- `estimator`: AndersonRubin estimator
- `grid_min`, `grid_max`: Range of the grid for `ci_set` (default: -10, 10). The bounds do not
  depend on it.

# Returns
Named tuple with:
- `ci_set`: Vector of the grid points in the confidence set
- `ci_lower`, `ci_upper`: Exact bounds: (-Inf, Inf) if the set is unbounded, which also stands
  for every β outside an interval, and (NaN, NaN) if it is empty
- `is_bounded`: Whether both bounds are finite
"""
function ar_confidence_set(
    problem::IVProblem{T,P},
    estimator::AndersonRubin;
    grid_min::Real=-10.0,
    grid_max::Real=10.0
) where {T<:Real, P<:NamedTuple}
    y = problem.outcomes
    d = problem.treatment
    Z = problem.instruments
    X = problem.covariates

    moments = _structural_moments(y, d, Z, X)
    β_grid = range(T(grid_min), T(grid_max), length=estimator.grid_size)
    ci_set = [β₀ for β₀ in β_grid if _ar_test(moments, β₀)[2] > estimator.alpha]

    ci_lower, ci_upper = T.(_ar_bounds(moments, estimator.alpha))

    return (ci_set=ci_set, ci_lower=ci_lower, ci_upper=ci_upper, is_bounded=isfinite(ci_lower))
end

"""
    solve(problem::IVProblem, estimator::AndersonRubin, β₀::Real)

Perform Anderson-Rubin test for H₀: β = β₀.

Returns IVSolution with:
- `estimate`: Center of the confidence set, or the 2SLS estimate if the set is unbounded or empty
- `se`: Half-width of the confidence set (not a standard error), or Inf
- `ci_lower`, `ci_upper`: Confidence set bounds
- `p_value`: P-value for testing H₀: β = β₀

# Note
Anderson-Rubin is a testing procedure, not a point estimator. The "estimate"
returned is the midpoint of a bounded confidence set for convenience.
"""
function solve(
    problem::IVProblem{T,P},
    estimator::AndersonRubin,
    β₀::Real=0.0
) where {T<:Real, P<:NamedTuple}
    y = problem.outcomes
    d = problem.treatment
    Z = problem.instruments
    X = problem.covariates
    alpha = estimator.alpha

    n = length(y)
    K = size(Z, 2)
    p = isnothing(X) ? 0 : size(X, 2)

    # ========================================================================
    # Test H₀: β = β₀
    # ========================================================================

    ar_stat, p_value_test = ar_test_statistic(y, d, Z, X, T(β₀))

    # ========================================================================
    # Construct Confidence Set
    # ========================================================================

    # The grid only serves ci_set; the bounds are exact
    tsls_sol = solve(problem, TSLS())
    grid_min = tsls_sol.estimate - 5 * tsls_sol.se
    grid_max = tsls_sol.estimate + 5 * tsls_sol.se

    cs = ar_confidence_set(problem, estimator; grid_min=grid_min, grid_max=grid_max)

    # Point estimate: midpoint of confidence set
    β_hat = cs.is_bounded ? (cs.ci_lower + cs.ci_upper) / 2 : tsls_sol.estimate

    # "SE": half-width of confidence set (not a true standard error)
    se_ar = cs.is_bounded ? (cs.ci_upper - cs.ci_lower) / 2 : T(Inf)

    # ========================================================================
    # Weak IV Diagnostics
    # ========================================================================

    fstat, _ = first_stage_fstat(d, Z, X)
    cd_stat = cragg_donald_stat(d, Z, X)
    is_weak, weak_warning = weak_iv_warning(fstat, cd_stat, K)

    # ========================================================================
    # Diagnostics
    # ========================================================================

    diagnostics = (
        ar_statistic=ar_stat,
        ci_set_bounded=cs.is_bounded,
        ci_set_size=length(cs.ci_set),
        tsls_estimate=tsls_sol.estimate,
        tsls_se=tsls_sol.se,
        first_stage_fstat=fstat,
        cragg_donald=cd_stat,
        n_instruments=K,
        n_covariates=p,
    )

    # ========================================================================
    # Return Solution
    # ========================================================================

    return IVSolution{T}(
        β_hat,
        se_ar,
        cs.ci_lower,
        cs.ci_upper,
        p_value_test,
        n,
        K,
        p,
        fstat,
        nothing,  # No overidentification test for AR
        is_weak,
        "Anderson-Rubin",
        T(alpha),
        diagnostics,
    )
end

"""
    clr_test_statistic(y, d, Z, X, β₀)

Compute the Conditional Likelihood Ratio (CLR) test statistic for H₀: β = β₀.

Based on Moreira (2003) "A Conditional Likelihood Ratio Test for Structural Models".

# Arguments
- `y`: Outcome vector (n × 1)
- `d`: Treatment vector (n × 1)
- `Z`: Instrument matrix (n × K)
- `X`: Covariate matrix (n × p) or nothing
- `β₀`: Null hypothesis value

# Returns
Named tuple with:
- `lr_stat`: LR test statistic
- `qS`: QS statistic
- `qT`: QT statistic (used for conditioning)
- `p_value`: Conditional p-value

# Theory
The CLR statistic is:
    LR = 0.5 * (QS - QT + √((QS + QT)² - 4*(QS*QT - QTS²)))

where QS and QT are quadratic forms that decompose the likelihood.
"""
function clr_test_statistic(
    y::Vector{T},
    d::Vector{T},
    Z::Matrix{T},
    X::Union{Matrix{T}, Nothing},
    β₀::T
) where {T<:Real}
    return map(float(T), _clr_test(_structural_moments(y, d, Z, X), β₀))
end

"""
    _clr_test(m, β) -> (lr_stat, qS, qT, p_value)

CLR test of H₀: β = `β`, with the moments `m` of `_structural_moments`.
"""
_clr_test(m, β) = _clr_statistic(m, _combination(m, β))

# The same for a combination b of [U D]; [0, 1] stands for β = ±∞
function _clr_statistic(m, b)
    # v is the combination whose residuals are uncorrelated with those of b
    Ωb = m.Ω * b
    v = [-Ωb[2], Ωb[1]]
    var_b = max(b' * Ωb, 0)
    var_v = max(m.Ω[1, 1] * m.Ω[2, 2] - m.Ω[1, 2]^2, 0) * var_b

    # QS: reduced form of b. QT: that of v, the strength of the first stage. The cross term QTS
    # enters as QTS² * var_v
    qS = _ratio(b' * m.explained * b, var_b)
    explained_v = v' * m.explained * v
    qT = _ratio(explained_v, var_v)
    cross = _ratio((b' * m.explained * v)^2, var_b)

    # Moreira (2003): LR = (QS - QT + √((QS + QT)² - 4*(QS*QT - QTS²))) / 2, where the root is
    # √((QS - QT)² + 4*QTS²). If QT is the larger one, the difference is avoided: with a nearly
    # perfect first stage it would have no digits left.
    lr_stat = if qT > qS
        gap = explained_v - var_v * qS
        2 * cross / (gap + sqrt(gap^2 + 4 * var_v * cross))
    else
        (qS - qT + hypot(qS - qT, 2 * sqrt(_ratio(cross, var_v)))) / 2
    end

    return (lr_stat=lr_stat, qS=qS, qT=qT, p_value=cond_pvalue(lr_stat, qT, m.K, m.df))
end

"""
    _clr_bounds(m, alpha) -> (lower, upper)

Bounds of the CLR confidence set, found by bisection. The set contains the LIML estimate, where
the LR statistic is zero. It is an interval, every β, or every β outside an interval (Mikusheva,
2010, Journal of Econometrics 157, 236-247); in the last two cases the bounds are (-Inf, Inf).
"""
function _clr_bounds(m, alpha)
    accepted(b) = _clr_statistic(m, b).p_value > alpha
    accepted([0.0, 1.0]) && return (-Inf, Inf)
    m.scale == 0 && return (m.center, m.center)

    # β = center + scale * δ. LIML minimizes b'(explained)b / b'Ωb over b = [1, -δ]. As the moments
    # of [U D] add up to the identity, it is the eigenvector of the smallest eigenvalue.
    b = eigen(Symmetric(m.explained)).vectors[:, 1]
    liml = -b[2] / b[1]

    # First step: about one standard error of the estimate
    first_step = sqrt(m.Ω[1, 1] / max(m.explained[2, 2], m.Ω[2, 2]))

    function edge(direction)
        inside, step = liml, direction * first_step
        while accepted([1, -(inside + step)])
            inside += step
            step *= 2
        end
        outside = inside + step
        for _ in 1:60
            middle = (inside + outside) / 2
            accepted([1, -middle]) ? (inside = middle) : (outside = middle)
        end
        return m.center + m.scale * inside
    end

    return (edge(-1), edge(1))
end


"""
    clr_confidence_set(problem::IVProblem, estimator::ConditionalLR; grid_min=-10, grid_max=10)

Construct confidence set for β by inverting CLR test.

# Arguments
- `problem`: IVProblem specification
- `estimator`: ConditionalLR estimator
- `grid_min`, `grid_max`: Range of the grid for `ci_set` (default: -10, 10). The bounds do not
  depend on it.

# Returns
Named tuple with:
- `ci_set`: Vector of the grid points in the confidence set
- `ci_lower`, `ci_upper`: Bounds: (-Inf, Inf) if the set is unbounded, which also stands for
  every β outside an interval
- `is_bounded`: Whether both bounds are finite
"""
function clr_confidence_set(
    problem::IVProblem{T,P},
    estimator::ConditionalLR;
    grid_min::Real=-10.0,
    grid_max::Real=10.0
) where {T<:Real, P<:NamedTuple}
    y = problem.outcomes
    d = problem.treatment
    Z = problem.instruments
    X = problem.covariates

    moments = _structural_moments(y, d, Z, X)
    β_grid = range(T(grid_min), T(grid_max), length=estimator.grid_size)
    ci_set = [β₀ for β₀ in β_grid if _clr_test(moments, β₀).p_value > estimator.alpha]

    ci_lower, ci_upper = T.(_clr_bounds(moments, estimator.alpha))

    return (ci_set=ci_set, ci_lower=ci_lower, ci_upper=ci_upper, is_bounded=isfinite(ci_lower))
end


"""
    solve(problem::IVProblem, estimator::ConditionalLR, β₀::Real)

Perform Conditional Likelihood Ratio test for H₀: β = β₀.

Implements Moreira (2003) CLR test with conditional critical values following
Andrews, Moreira, Stock (2006).

# Arguments
- `problem`: IVProblem specification
- `estimator`: ConditionalLR estimator with alpha and grid_size
- `β₀`: Null hypothesis value (default: 0.0)

# Returns
IVSolution with CLR test results including:
- Point estimate: midpoint of the interval, or the 2SLS estimate if the interval is unbounded
- Standard error: from the width of the interval, or NaN if it is unbounded
- Confidence interval from test inversion: (-Inf, Inf) if the set is unbounded
- P-value for H₀: β = β₀

# Theory
The CLR test is the optimal weak-IV-robust test, more powerful than
Anderson-Rubin while maintaining correct size under weak instruments.

# References
- Moreira (2003) Econometrica 71, 1027-1048
- Andrews, Moreira, Stock (2006) Econometrica 74, 715-752
"""
function solve(
    problem::IVProblem{T,P},
    estimator::ConditionalLR,
    β₀::Real=0.0
) where {T<:Real, P<:NamedTuple}
    y = problem.outcomes
    d = problem.treatment
    Z = problem.instruments
    X = problem.covariates
    alpha = estimator.alpha

    n = length(y)
    K = size(Z, 2)
    p = isnothing(X) ? 0 : size(X, 2)

    # Compute CLR test statistic for the null
    moments = _structural_moments(y, d, Z, X)
    clr_result = map(T, _clr_test(moments, β₀))

    # Confidence set by test inversion
    ci_lower, ci_upper = T.(_clr_bounds(moments, alpha))
    is_bounded = isfinite(ci_lower)

    # Point estimate: midpoint of the interval, or 2SLS if it is unbounded
    if is_bounded
        estimate = (ci_lower + ci_upper) / 2
        se = T((ci_upper - ci_lower) / (2 * quantile(Normal(), 1 - alpha/2)))
    else
        estimate = solve(problem, TSLS()).estimate
        se = T(NaN)
    end

    # First-stage F-statistic for diagnostics
    fstat, _ = first_stage_fstat(d, Z, X)

    # Weak instrument warning
    weak_iv_warning = fstat < 10

    # With one endogenous variable, the Cragg-Donald statistic is the first-stage F
    cragg_donald = fstat

    diagnostics = (
        clr_statistic=clr_result.lr_stat,
        qS=clr_result.qS,
        qT=clr_result.qT,
        ar_approximation=false,
        first_stage_fstat=fstat,
        cragg_donald=cragg_donald,
        n_instruments=K,
        n_covariates=p,
        ci_is_bounded=is_bounded,
    )

    return IVSolution{T}(
        estimate,
        se,
        ci_lower,
        ci_upper,
        T(clr_result.p_value),
        n,
        K,
        p,
        fstat,
        T(NaN),  # overid_pvalue not applicable for CLR
        weak_iv_warning,
        "CLR (Moreira 2003)",
        T(alpha),
        diagnostics,
    )
end
