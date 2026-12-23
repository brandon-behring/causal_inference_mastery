"""
Two-Stage Least Squares (2SLS) estimator for instrumental variables.

Implements the classic Theil (1953) and Basmann (1957) two-stage procedure
with robust inference following White (1980) and Stock & Watson (2008).

# References
- Theil, H. (1953). "Repeated Least Squares Applied to Complete Equation Systems."
  Central Planning Bureau, The Hague.
- Basmann, R. L. (1957). "A Generalized Classical Method of Linear Estimation of
  Coefficients in a Structural Equation." *Econometrica*, 25(1), 77-83.
- White, H. (1980). "A Heteroskedasticity-Consistent Covariance Matrix Estimator."
  *Econometrica*, 48(4), 817-838.
- Stock, J. H., & Watson, M. W. (2008). "Heteroskedasticity-Robust Standard Errors
  for Fixed Effects Panel Data Regression." *Econometrica*, 76(1), 155-174.
"""

using LinearAlgebra
using Statistics
using Distributions

"""
    TSLS <: AbstractIVEstimator

Two-Stage Least Squares estimator.

# Fields
- `robust::Bool`: Use heteroskedasticity-robust standard errors (default: true)

# Method

## Stage 1: First-Stage Regression
Regress endogenous variable D on instruments Z and exogenous covariates X:
```
D = Z'π + X'γ + ε
```

Obtain predicted values D̂ = Z'π̂ + X'γ̂

## Stage 2: Second-Stage Regression
Regress outcome Y on predicted D̂ and exogenous covariates X:
```
Y = β₀ + βD̂ + X'δ + u
```

The coefficient β is the 2SLS estimate of the treatment effect.

## Standard Errors

**Robust (default)**: Heteroskedasticity-robust (White 1980):
```
V_robust = (X̂'X̂)^(-1) X̂'ΩX̂ (X̂'X̂)^(-1)
```
where Ω = diag(û²) and û = Y - β̂₀ - β̂D - X'δ̂ are the residuals of the structural equation,
with the observed D. (The residuals of the second-stage regression contain D̂ instead of D, and
give wrong standard errors.)

**Non-robust**: Homoskedastic (classical):
```
V_classic = σ̂² (X̂'X̂)^(-1)
```
where σ̂² = û'û / (n - k).

# Properties

**Consistency**: Under valid instruments, 2SLS is consistent for β.

**Asymptotic Normality**: √n(β̂ - β) → N(0, V) as n → ∞.

**Weak IV Bias**: With weak instruments (F < 10), 2SLS is biased toward OLS.
- Use LIML for better finite-sample properties
- Use Anderson-Rubin test for robust inference

# Example
```julia
problem = IVProblem(outcomes, treatment, instruments, covariates, (alpha=0.05,))
estimator = TSLS(robust=true)  # Heteroskedasticity-robust SEs
solution = solve(problem, estimator)

if solution.weak_iv_warning
    @warn "Weak instruments detected. Consider LIML or weak IV robust inference."
end
```

# References
- Stock, J. H., & Watson, M. W. (2015). *Introduction to Econometrics* (3rd ed.).
  Pearson. Chapter 12.
- Angrist, J. D., & Pischke, J. S. (2008). *Mostly Harmless Econometrics*.
  Princeton University Press. Chapter 4.
"""
struct TSLS <: AbstractIVEstimator
    robust::Bool

    function TSLS(; robust::Bool = true)
        new(robust)
    end
end


"""
    solve(problem::IVProblem, estimator::TSLS)

Estimate treatment effect using Two-Stage Least Squares.

# Arguments
- `problem::IVProblem`: IV problem specification
- `estimator::TSLS`: 2SLS estimator configuration

# Returns
- `solution::IVSolution`: Solution with estimate, SE, CI, diagnostics

# Algorithm

1. **First Stage**: Regress D on [1 Z X]
   - Obtain fitted values D̂
   - Compute first-stage F-statistic
   - Check for weak instruments

2. **Second Stage**: Regress Y on [1 D̂ X]
   - Obtain 2SLS estimate β̂
   - Compute robust or classical standard errors
   - Construct confidence intervals

3. **Diagnostics**:
   - First-stage F-statistic
   - Cragg-Donald statistic
   - Weak IV warning
   - Overidentification test (if K > L)

# Returns

Solution contains:
- `estimate`: 2SLS estimate of treatment effect
- `se`: Standard error (robust or classical)
- `ci_lower`, `ci_upper`: (1-α)% confidence interval
- `p_value`: Two-sided p-value for H₀: β = 0
- `first_stage_fstat`: First-stage F-statistic
- `weak_iv_warning`: True if F < 10 or CD < Stock-Yogo threshold
- `overid_pvalue`: Sargan test p-value (if K > L)
- `diagnostics`: Additional diagnostic information

# Example
```julia
# Simple 2SLS
problem = IVProblem(y, d, Z, nothing, (alpha=0.05,))
solution = solve(problem, TSLS())

println("2SLS estimate: \$(solution.estimate)")
println("Robust SE: \$(solution.se)")
println("95% CI: [\$(solution.ci_lower), \$(solution.ci_upper)]")
println("First-stage F: \$(solution.first_stage_fstat)")

if solution.weak_iv_warning
    println("⚠️  Weak instruments detected!")
end
```
"""
function solve(problem::IVProblem{T,P}, estimator::TSLS) where {T<:Real,P<:NamedTuple}
    # Extract problem data
    y = problem.outcomes
    d = problem.treatment
    Z = problem.instruments
    X = problem.covariates
    alpha = problem.parameters.alpha

    n = length(y)
    K = size(Z, 2)
    p = isnothing(X) ? 0 : size(X, 2)

    # ========================================================================
    # Weak IV Diagnostics
    # ========================================================================

    # First-stage F-statistic
    fstat, fstat_pval = first_stage_fstat(d, Z, X)

    # Cragg-Donald statistic
    cd_stat = cragg_donald_stat(d, Z, X)

    # Check for weak instruments
    is_weak, weak_warning = weak_iv_warning(fstat, cd_stat, K)

    # ========================================================================
    # The Two Stages
    # ========================================================================

    # Partial out the constant and the covariates. Both stages then give the same β as with the
    # design matrices [1 Z X] and [1 D̂ X], also if X has redundant columns or a large mean.
    partial_out, instruments, df = _iv_projections(Z, X)
    ỹ, d̃ = partial_out(y), partial_out(d)

    # Stage 1: D̂ is the projection of D onto the instruments
    d̂ = instruments * (instruments' * d̃)

    # Stage 2: regress Y on D̂
    bread = 1 / sum(abs2, d̂)
    β_tsls = bread * dot(d̂, ỹ)

    # Residuals of the structural equation, with the observed D. The residuals of the
    # second-stage regression contain D̂ instead, which adds β(D - D̂) to the error.
    u = ỹ - β_tsls * d̃

    # ========================================================================
    # Standard Errors
    # ========================================================================

    if estimator.robust
        # Heteroskedasticity-robust (White 1980): V = (D̂'D̂)^(-1) D̂' diag(u²) D̂ (D̂'D̂)^(-1)
        V = bread^2 * sum(abs2, d̂ .* u)
    else
        # Classical: V = σ² (D̂'D̂)^(-1), where σ² = u'u / (n - rank(X) - 2)
        V = bread * sum(abs2, u) / (df + K - 1)
    end
    se_tsls = sqrt(V)

    # ========================================================================
    # Inference
    # ========================================================================

    # Critical value for (1-α)% CI
    z_crit = quantile(Normal(0, 1), 1 - alpha / 2)

    # Confidence interval
    ci_lower = β_tsls - z_crit * se_tsls
    ci_upper = β_tsls + z_crit * se_tsls

    # P-value for H₀: β = 0
    z_stat = β_tsls / se_tsls
    p_value = 2 * (1 - cdf(Normal(0, 1), abs(z_stat)))

    # ========================================================================
    # Overidentification Test (if K > L=1)
    # ========================================================================

    # Exactly identified (K = L = 1): no overidentification test
    overid_pvalue = K > 1 ? _sargan_pvalue(u, instruments) : nothing

    # ========================================================================
    # Diagnostics
    # ========================================================================

    # Coefficients of [1 Z X] in the first stage, and of [1 D̂ X] in the second
    covariates = isnothing(X) ? zeros(n, 0) : X
    level = _rounding_level(T)
    β_fs, se_fs = _least_squares(hcat(Z, covariates), d, level)
    β_ss, _ = _least_squares(hcat(d - (d̃ - d̂), covariates), y, level)

    diagnostics = (
        first_stage_coef=β_fs[2:(1+K)],  # Coefficients on instruments (excluding intercept)
        first_stage_se=se_fs,
        cragg_donald=cd_stat,
        robust_se=estimator.robust,
        second_stage_coef=β_ss,
        n_instruments=K,
        n_covariates=p,
    )

    # ========================================================================
    # Return Solution
    # ========================================================================

    return IVSolution{T}(
        β_tsls,
        se_tsls,
        ci_lower,
        ci_upper,
        p_value,
        n,
        K,
        p,
        fstat,
        overid_pvalue,
        is_weak,
        "2SLS",
        alpha,
        diagnostics,
    )
end


"""
    _least_squares(A, b, level) -> (coefficients, standard errors)

Least-squares coefficients of `b` on a constant and the columns of `A`, in that order, with
classical standard errors. Of columns that are redundant at the rounding level `level`, as many as
necessary are left out: their coefficients and standard errors are 0.
"""
function _least_squares(A, b, level)
    n, p = size(A)
    # With centered columns, a large mean does not cost digits
    means = mean(A, dims=1)
    Q, R, columns = _pivoted_qr(A .- means, A, level)
    R_inverse = inv(UpperTriangular(R))

    centered = b .- mean(b)
    loadings = Q' * centered
    σ = norm(centered - Q * loadings) / sqrt(n - length(columns) - 1)

    slopes, slopes_se = zeros(p), zeros(p)
    slopes[columns] = R_inverse * loadings
    slopes_se[columns] = σ .* norm.(eachrow(R_inverse))
    intercept = mean(b) - dot(means, slopes)
    intercept_se = σ * sqrt(1 / n + sum(abs2, means[:, columns] * R_inverse))
    return [intercept; slopes], [intercept_se; slopes_se]
end
