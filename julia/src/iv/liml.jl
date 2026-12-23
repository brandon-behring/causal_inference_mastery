"""
Limited Information Maximum Likelihood (LIML) estimator for instrumental variables.

LIML is a k-class estimator with k chosen to minimize the eigenvalue criterion.
It has better finite-sample properties than 2SLS, especially with weak instruments.

# References
- Anderson, T. W., & Rubin, H. (1949). "Estimation of the Parameters of a Single
  Equation in a Complete System of Stochastic Equations." *Annals of Mathematical
  Statistics*, 20(1), 46-63.
- Fuller, W. A. (1977). "Some Properties of a Modification of the Limited Information
  Estimator." *Econometrica*, 45(4), 939-953.
- Stock, J. H., Wright, J. H., & Yogo, M. (2002). "A Survey of Weak Instruments and
  Weak Identification in Generalized Method of Moments." *Journal of Business &
  Economic Statistics*, 20(4), 518-529.
"""

using LinearAlgebra
using Statistics
using Distributions

"""
    LIML <: AbstractIVEstimator

Limited Information Maximum Likelihood estimator (k-class with k = λ_min).

# Fields
- `robust::Bool`: Use heteroskedasticity-robust standard errors (default: true)
- `fuller::Float64`: Fuller's modification parameter (default: 0.0, set to 1.0 for Fuller-LIML)

# Method

LIML is a k-class estimator where k is chosen optimally:

## K-Class Estimator

For k-class estimator:
```
β̂_k = (D'M_k D)^(-1) D'M_k Y
```

where M_k = M_X - k M_Z and:
- M_X = I - X(X'X)^(-1)X' (residual maker for exogenous variables, the constant included)
- M_Z = I - [Z X]([Z X]'[Z X])^(-1)[Z X]' (residual maker for all instruments)

With k = 1 this is 2SLS, with k = 0 it is OLS.

## LIML Choice of k

LIML sets k = λ_min, the smallest eigenvalue of:
```
(Y D)'M_X(Y D) / (Y D)'M_Z(Y D)
```

It is never below 1, and equals 1 with a single instrument, where LIML and 2SLS coincide.

## Fuller's Modification

Fuller (1977) proposes k_Fuller = k_LIML - α/(n - K - p - 1) with α = 1:
- Reduces bias in finite samples
- Better MSE properties
- Set `fuller=1.0` to use Fuller-LIML

# Properties

**Median-Unbiased**: LIML is median-unbiased even with weak instruments.

**Finite-Sample Robustness**: Better properties than 2SLS with weak IVs:
- Smaller bias
- Better MSE
- More reliable inference

**Asymptotic Equivalence**: With strong instruments, LIML ≈ 2SLS asymptotically.

**Trade-off**: Higher variance than 2SLS but lower bias with weak IVs.

# Example
```julia
problem = IVProblem(outcomes, treatment, instruments, covariates, (alpha=0.05,))

# Standard LIML
estimator = LIML(robust=true)
solution = solve(problem, estimator)

# Fuller-LIML (often preferred)
estimator_fuller = LIML(robust=true, fuller=1.0)
solution_fuller = solve(problem, estimator_fuller)

if solution.weak_iv_warning
    println("With weak IVs, LIML preferred over 2SLS")
    println("LIML k = \$(solution.diagnostics.k_liml)")
end
```

# References
- Stock, J. H., & Yogo, M. (2005). Testing for weak instruments.
- Hausman, J. A., Newey, W. K., Woutersen, T., Chao, J. C., & Swanson, N. R. (2012).
  "Instrumental Variable Estimation with Heteroskedasticity and Many Instruments."
  *Quantitative Economics*, 3(2), 211-255.
"""
struct LIML <: AbstractIVEstimator
    robust::Bool
    fuller::Float64

    function LIML(; robust::Bool = true, fuller::Float64 = 0.0)
        if fuller < 0.0
            throw(ArgumentError("Fuller parameter must be non-negative, got $fuller"))
        end
        new(robust, fuller)
    end
end


"""
    solve(problem::IVProblem, estimator::LIML)

Estimate treatment effect using Limited Information Maximum Likelihood.

# Arguments
- `problem::IVProblem`: IV problem specification
- `estimator::LIML`: LIML estimator configuration

# Returns
- `solution::IVSolution`: Solution with estimate, SE, CI, diagnostics

# Algorithm

1. **Compute k**: Solve eigenvalue problem for LIML k
   - k = λ_min of (Y D)'M_X(Y D) / (Y D)'M_Z(Y D)
   - Fuller modification: k → k - α/(n - K - p - 1) if fuller > 0

2. **K-Class Estimation**: β̂_k = D'M_k Y / D'M_k D, where M_k = M_X - k M_Z

3. **Standard Errors**: Robust or classical
   - Adjust for k-class weighting

4. **Diagnostics**: k value, comparison to 2SLS

# Returns

Solution contains:
- `estimate`: LIML estimate of treatment effect
- `se`: Standard error (robust or classical)
- `ci_lower`, `ci_upper`: (1-α)% confidence interval
- `diagnostics.k_liml`: LIML k value
- `diagnostics.fuller_alpha`: Fuller parameter used

# Example
```julia
problem = IVProblem(y, d, Z, nothing, (alpha=0.05,))
solution = solve(problem, LIML())

println("LIML estimate: \$(solution.estimate)")
println("LIML k: \$(solution.diagnostics.k_liml)")
```
"""
function solve(problem::IVProblem{T,P}, estimator::LIML) where {T<:Real,P<:NamedTuple}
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

    fstat, fstat_pval = first_stage_fstat(d, Z, X)
    cd_stat = cragg_donald_stat(d, Z, X)
    is_weak, weak_warning = weak_iv_warning(fstat, cd_stat, K)

    # ========================================================================
    # Compute LIML k
    # ========================================================================

    # Partial out the constant and the covariates. The structural equation becomes
    # ỹ = β d̃ + ũ, so β is estimated with the intercept and the coefficients of X in the model.
    partial_out, instruments, df = _iv_projections(Z, X)
    ỹ, d̃ = partial_out(y), partial_out(d)

    # P_Z A and M_Z A for a partialled-out A: the part that the instruments explain, and the rest
    project(A) = instruments * (instruments' * A)
    residualize(A) = A - project(A)

    # Smallest root of (W'M_X W)v = k (W'M_Z W)v, where W = [Y D]. The root stays the same if Y is
    # replaced by its residual on D and both columns are brought to unit length. Then W'M_X W is
    # the identity, and k is one over the largest eigenvalue of W'M_Z W. This also works if the
    # first stage is perfect, where W'M_Z W is singular.
    u_ols = ỹ - dot(d̃, ỹ) / dot(d̃, d̃) * d̃
    k_liml = if norm(u_ols) <= n * eps() * norm(ỹ)
        1.0  # Y is an exact linear function of D: every k gives the same estimate
    else
        W_res = residualize(hcat(u_ols / norm(u_ols), d̃ / norm(d̃)))
        largest = maximum(eigvals(Symmetric(W_res' * W_res)))
        largest > (n * eps())^2 || throw(
            ArgumentError("LIML needs noise: the instruments explain both Y and D exactly"),
        )
        1 / largest
    end

    # Fuller's modification: k → k - α/(n - K - p - 1); α = 0 is LIML
    k = k_liml - estimator.fuller / df

    # ========================================================================
    # K-Class Estimation
    # ========================================================================

    # β̂_k = (D'M_k D)^(-1) D'M_k Y, where M_k = M_X - k M_Z. For partialled-out data that is
    # P_Z + (1 - k) M_Z. Each part gets its own product, because k is large where M_Z leaves little.
    explained, unexplained = project(hcat(ỹ, d̃)), residualize(hcat(ỹ, d̃))
    moments = explained' * explained + (1 - k) * (unexplained' * unexplained)
    β_liml = moments[1, 2] / moments[2, 2]

    # Residuals of the structural equation, with the observed D
    u = ỹ - β_liml * d̃

    # ========================================================================
    # Standard Errors
    # ========================================================================

    bread = 1 / moments[2, 2]

    if estimator.robust
        # Heteroskedasticity-robust sandwich, with D projected onto the instruments in the meat
        V = bread^2 * sum(abs2, explained[:, 2] .* u)
    else
        # Classical: V = σ² (D'M_k D)^(-1), where σ² = u'u / (n - rank(X) - 2)
        V = bread * sum(abs2, u) / (df + K - 1)
    end
    se_liml = sqrt(V)

    # ========================================================================
    # Inference
    # ========================================================================

    z_crit = quantile(Normal(0, 1), 1 - alpha / 2)
    ci_lower = β_liml - z_crit * se_liml
    ci_upper = β_liml + z_crit * se_liml

    z_stat = β_liml / se_liml
    p_value = 2 * (1 - cdf(Normal(0, 1), abs(z_stat)))

    # ========================================================================
    # Overidentification Test
    # ========================================================================

    # Sargan test with LIML residuals
    overid_pvalue = K > 1 ? _sargan_pvalue(u, instruments) : nothing

    # ========================================================================
    # Diagnostics
    # ========================================================================

    diagnostics = (
        k_liml=k_liml,
        k_used=k,
        fuller_alpha=estimator.fuller,
        cragg_donald=cd_stat,
        robust_se=estimator.robust,
        n_instruments=K,
        n_covariates=p,
    )

    # ========================================================================
    # Return Solution
    # ========================================================================

    estimator_name = estimator.fuller > 0.0 ? "Fuller-LIML" : "LIML"

    return IVSolution{T}(
        β_liml,
        se_liml,
        ci_lower,
        ci_upper,
        p_value,
        n,
        K,
        p,
        fstat,
        overid_pvalue,
        is_weak,
        estimator_name,
        alpha,
        diagnostics,
    )
end
