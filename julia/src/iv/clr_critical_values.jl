# ============================================================================
# CLR Critical Values and Conditional P-Value Functions
# ============================================================================
#
# Implementation of conditional p-value calculations for the Conditional
# Likelihood Ratio (CLR) test following:
#   - Moreira (2003) "A Conditional Likelihood Ratio Test for Structural Models"
#   - Andrews, Moreira, Stock (2006) "Optimal Two-Sided Invariant Similar Tests"
#
# The CLR test is the optimal weak-IV-robust test with better power than
# Anderson-Rubin while maintaining correct size under weak instruments.
#
# ============================================================================

using Distributions
using QuadGK  # For numerical integration
using SpecialFunctions  # For beta function

"""
    cond_pvalue(m::Real, qT::Real, k::Int, df::Int)

Compute the conditional p-value for the CLR test.

The conditional p-value is: P(LR > m | QT = qT)

# Arguments
- `m`: LR test statistic value
- `qT`: Conditioning value of the QT statistic
- `k`: Number of instruments (k ≥ 1)
- `df`: Degrees of freedom (n - p - L, where p = exogenous, L = endogenous)

# Returns
- `pval`: Conditional p-value in [0, 1]

# Theory
For k=1 instruments, the LR statistic follows an F distribution. For k≥2, with θ on [0, π/2] and
a density proportional to cos(θ)^(k-2) (Andrews, Moreira, Stock 2006),

    P(LR > m | QT = qT) = E[ P(χ²_k > (qT + m) / (1 + qT sin(θ)² / m)) ]

F(k, df) stands in for χ²_k / k, because the error covariance is estimated. This is an
approximation: with 20 observations and 10 instruments the test at the 5% level rejects 8%.

# References
- Moreira, M. J. (2003). Econometrica 71, 1027-1048.
- Andrews, D. W. K., Moreira, M. J., Stock, J. H. (2006). Econometrica 74, 715-752.
"""
function cond_pvalue(m::Real, qT::Real, k::Int, df::Int)
    # Input validation
    k < 1 && throw(ArgumentError("Number of instruments k must be ≥ 1, got $k"))
    df < 1 && throw(ArgumentError("Degrees of freedom df must be ≥ 1, got $df"))

    # Handle edge cases
    m ≤ 0 && return 1.0
    qT < 0 && return 1.0  # QT should be non-negative

    # The statistic is infinite if the hypothesis contradicts a reduced form without noise
    isinf(m) && return 0.0

    # Case k = 1: Simple F distribution
    if k == 1
        # Under H₀, LR ~ F(1, df)
        return 1.0 - cdf(FDist(1, df), m)
    end

    # (qT + m) / (1 + qT sin(θ)² / m); the second form also holds for qT = Inf, a perfect first stage
    threshold(s²) = qT < 1 ? (qT + m) / (1 + qT * s² / m) : (1 + m / qT) / (1 / qT + s² / m)

    # Case k ≥ 2: average over θ. The weights cos(θ)^(k-2) integrate to B((k-1)/2, 1/2) / 2.
    result, _ = quadgk(0, π/2, rtol=1e-10) do θ
        ccdf(FDist(k, df), threshold(sin(θ)^2) / k) * cos(θ)^(k - 2)
    end
    return result / (beta((k - 1) / 2, 0.5) / 2)
end


"""
    clr_critical_value(qT::Real, k::Int, df::Int, alpha::Float64=0.05;
                       tol::Float64=1e-6, maxiter::Int=100)

Compute the CLR critical value by inverting the conditional p-value function.

Finds C such that: cond_pvalue(maxEigen - C, qT, k, df) = alpha

# Arguments
- `qT`: Conditioning value of QT statistic
- `k`: Number of instruments
- `df`: Degrees of freedom
- `alpha`: Significance level (default 0.05)
- `tol`: Tolerance for root-finding (default 1e-6)
- `maxiter`: Maximum iterations for bisection (default 100)

# Returns
- `C`: Critical value for the CLR test

# Notes
The critical value depends on qT, making the test conditional.
This is computed via bisection search since cond_pvalue is monotonic in m.
"""
function clr_critical_value(qT::Real, k::Int, df::Int, alpha::Float64=0.05;
                            tol::Float64=1e-6, maxiter::Int=100)
    # Input validation
    0 < alpha < 1 || throw(ArgumentError("alpha must be in (0,1), got $alpha"))

    # For k=1, use simple F critical value
    if k == 1
        return quantile(FDist(1, df), 1 - alpha)
    end

    # Initial bounds for bisection
    # Lower bound: at m=0, p-value=1 > alpha
    # Upper bound: need to find m where p-value < alpha
    lower = 0.0
    upper = quantile(Chisq(k), 1 - alpha/10)  # Start with approximate χ² quantile

    # Expand upper bound if needed
    while cond_pvalue(upper, qT, k, df) > alpha && upper < 1000
        upper *= 2
    end

    if upper >= 1000
        @warn "Could not find upper bound for CLR critical value (qT=$qT, k=$k)"
        return upper
    end

    # Bisection search
    for _ in 1:maxiter
        mid = (lower + upper) / 2
        pval = cond_pvalue(mid, qT, k, df)

        if abs(pval - alpha) < tol
            return mid
        elseif pval > alpha
            lower = mid
        else
            upper = mid
        end

        if upper - lower < tol
            return mid
        end
    end

    @warn "CLR critical value search did not converge (qT=$qT, k=$k)"
    return (lower + upper) / 2
end


"""
    clr_test_pvalue(lr_stat::Real, qT::Real, k::Int, df::Int)

Compute the p-value for a CLR test statistic.

This is a convenience wrapper around cond_pvalue.

# Arguments
- `lr_stat`: The computed LR test statistic
- `qT`: The conditioning QT statistic value
- `k`: Number of instruments
- `df`: Degrees of freedom (n - p - L)

# Returns
- `pval`: Two-sided p-value for the CLR test
"""
function clr_test_pvalue(lr_stat::Real, qT::Real, k::Int, df::Int)
    return cond_pvalue(lr_stat, qT, k, df)
end


# ============================================================================
# Precomputed Critical Value Tables (for efficiency)
# ============================================================================

"""
Precomputed CLR critical values for common configurations.
Format: CLR_CRITICAL_VALUES[(k, alpha)] returns function qT -> critical_value

These are computed via simulation/integration and cached for efficiency.
For qT values not in table, interpolation or direct computation is used.
"""
const CLR_CRITICAL_VALUES_CACHE = Dict{Tuple{Int,Float64,Int}, Float64}()

"""
    get_clr_critical_value_cached(qT::Real, k::Int, df::Int, alpha::Float64)

Get CLR critical value, using cache if available.
"""
function get_clr_critical_value_cached(qT::Real, k::Int, df::Int, alpha::Float64)
    # Round qT to nearest 0.1 for caching
    qT_rounded = round(qT, digits=1)
    key = (k, alpha, Int(qT_rounded * 10))

    if haskey(CLR_CRITICAL_VALUES_CACHE, key)
        return CLR_CRITICAL_VALUES_CACHE[key]
    end

    # Compute and cache
    cv = clr_critical_value(qT, k, df, alpha)
    CLR_CRITICAL_VALUES_CACHE[key] = cv
    return cv
end
