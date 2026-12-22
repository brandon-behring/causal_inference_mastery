"""
    LiNGAM - Linear Non-Gaussian Acyclic Model

Session 133: Functional causal discovery using ICA.

Both functions find a causal order first. Then they regress each variable on those
before it. Neither step depends on the units of the variables.

# Functions
- `direct_lingam`: DirectLiNGAM algorithm
- `ica_lingam`: ICA-based LiNGAM

# References
- Shimizu et al. (2006). A linear non-Gaussian acyclic model for causal discovery.
- Shimizu et al. (2011). DirectLiNGAM: A direct method for learning a linear
  non-Gaussian structural equation model.
- Hyvärinen and Smith (2013). Pairwise likelihood ratios for estimation of
  non-Gaussian structural equation models.
"""
module LiNGAM

using LinearAlgebra
using Statistics
using Random

# Import from sibling modules (already included by Discovery.jl)
using ..DiscoveryTypes

export direct_lingam, ica_lingam


"""
    direct_lingam(data; seed=nothing)

DirectLiNGAM: Direct method without ICA iteration.

Determines causal order by iteratively finding exogenous variables. For every pair of
variables it compares the likelihoods of the two directions, and it selects the variable
with the least evidence that another one causes it. The framework is that of Shimizu et
al. (2011); the measure, and the way to add it up over pairs, are those of Hyvärinen and
Smith (2013), section 3.2.

# Arguments
- `data::Matrix{Float64}`: Data matrix (n_samples × n_variables)
- `seed::Union{Int,Nothing}`: Not used: the method draws no random numbers. It is here so
  that both LiNGAM functions take it.

# Returns
- `LiNGAMResult`: Result with unique DAG and causal ordering

# Throws
- `ArgumentError`: if a value is missing or infinite, a variable is constant, or a
  variable is a linear combination of the others

# Limits
The order can be wrong, without a warning, in these cases:
- Causes determine a variable almost completely. In a chain of three variables with 1,000
  observations and noise of the same size in every equation, the order was right in 99 to
  100% of samples with effects of 5, in 83 to 97% with effects of 10 and in 45 to 57% with
  effects of 30, depending on the distribution of the noise.
- Two paths cancel, so that a cause and its effect are uncorrelated.
- There are many variables and most pairs have an edge. With 12 variables, an edge between
  90% of the pairs, effects of 0.5 to 1.5, 1,000 observations and noise of the same size
  in every equation, the order was right in 78 to 89% of samples; that of `ica_lingam` was
  right in more than 99%.

# Example
```julia
using Random
data = randexp(1000, 3) * [1 2 2; 0 1 1; 0 0 1]
result = direct_lingam(data)
println("Causal order: ", result.causal_order)  # [1, 2, 3]
```
"""
function direct_lingam(data::Matrix{Float64}; seed::Union{Int,Nothing}=nothing)
    Z, scale = standardize(data)
    n_samples, n_vars = size(Z)

    # Track remaining variables and what the ordered ones do not explain of them
    remaining = collect(1:n_vars)
    causal_order = Int[]
    residuals = Z

    while !isempty(remaining)
        # ratio[a, b] > 0: a causes b is more likely than b causes a
        n_remaining = length(remaining)
        ratio = zeros(n_remaining, n_remaining)
        for a in 1:n_remaining, b in 1:a-1
            ratio[a, b] = likelihood_ratio(residuals[:, a], residuals[:, b])
            ratio[b, a] = -ratio[a, b]
        end

        # A variable without parents among the remaining ones has no negative ratio
        scores = vec(sum(abs2, min.(ratio, 0), dims=2))
        position = argmin(scores)
        push!(causal_order, popat!(remaining, position))

        # Remove its effect from all remaining variables
        x_next = residuals[:, position]
        others = residuals[:, setdiff(1:n_remaining, position)]
        residuals = others - x_next * (x_next' * others) / n_samples
        residuals = residuals ./ std(residuals, dims=1, corrected=false)
    end

    B = estimate_effects(Z, scale, causal_order)
    LiNGAMResult(matrix_to_dag(B), causal_order, B)
end


"""Check the data. Return them with mean 0 and standard deviation 1, and the deviations."""
function standardize(data::Matrix{Float64})
    all(isfinite, data) || throw(ArgumentError("data contains missing or infinite values"))
    constant = findall(allequal, eachcol(data))
    isempty(constant) || throw(ArgumentError("variables $constant are constant"))

    centered = data .- mean(data, dims=1)
    centered = centered .- mean(centered, dims=1)  # a large mean leaves a rounding error
    scale = vec(std(centered, dims=1, corrected=false))
    Z = centered ./ scale'
    rank(Z; rtol=maximum(size(Z)) * eps()) == size(Z, 2) || throw(ArgumentError(
        "a variable is a linear combination of the others, or there are too few samples"))

    Z, scale
end


"""
Entropy of a standardized variable, less that of a normal one.

Hyvärinen and Smith (2013), equation 3.
"""
function entropy(u::Vector{Float64})
    log_cosh = @. abs(u) + log1p(exp(-2 * abs(u))) - log(2)
    -79.047 * (mean(log_cosh) - 0.37457)^2 - 7.4129 * mean(@. u * exp(-u^2 / 2))^2
end


"""
Log-likelihood per sample of "x causes y", less that of "y causes x".

Both variables are standardized. Hyvärinen and Smith (2013), equation 2.
"""
function likelihood_ratio(x::Vector{Float64}, y::Vector{Float64})
    r = mean(x .* y)
    scaled(residual) = residual / std(residual, corrected=false)
    (entropy(y) + entropy(scaled(x - r * y))) - (entropy(x) + entropy(scaled(y - r * x)))
end


"""
Estimate adjacency matrix given causal ordering.

For each variable in order, regress on all prior variables. Coefficients above two
standard errors (~95% significance) indicate edges. The regressions use the standardized
data Z; the result is in the units of the data.
"""
function estimate_effects(Z::Matrix{Float64}, scale::Vector{Float64}, causal_order::Vector{Int})
    n_samples, n_vars = size(Z)
    B = zeros(n_vars, n_vars)

    for k in 2:n_vars
        j, parents = causal_order[k], causal_order[1:k-1]
        pseudo_inverse = pinv(Z[:, parents])
        coeffs = pseudo_inverse * Z[:, j]
        residuals = Z[:, j] - Z[:, parents] * coeffs
        mse = sum(abs2, residuals) / (n_samples - k)
        se = sqrt(mse) .* norm.(eachrow(pseudo_inverse))
        significant = abs.(coeffs) .> 2 .* se
        B[parents, j] = ifelse.(significant, coeffs .* scale[j] ./ scale[parents], 0.0)
    end

    B
end


"""Convert adjacency matrix to DAG structure."""
function matrix_to_dag(B::Matrix{Float64})
    dag = DAG(size(B, 1))
    for edge in findall(!iszero, B)
        add_edge!(dag, Tuple(edge)...)  # B[i,j] != 0 means i -> j
    end
    dag
end


"""
    ica_lingam(data; seed=nothing, max_iter=1000, tol=1e-6)

ICA-based LiNGAM for causal discovery.

# Arguments
- `data::Matrix{Float64}`: Data matrix
- `seed::Union{Int,Nothing}`: Random seed
- `max_iter::Int`: Maximum ICA iterations. A warning says if they were not enough.
- `tol::Float64`: Convergence tolerance

# Returns
- `LiNGAMResult`: Result with unique DAG

# Throws
- `ArgumentError`: as in `direct_lingam`

# Limits
The order can be wrong, without a warning, in these cases:
- Causes determine a variable almost completely. In a chain of three variables with 1,000
  observations and noise of the same size in every equation, the order was right in 98 to
  100% of samples with effects of 5, in 73 to 96% with effects of 10 and in 29 to 48% with
  effects of 30, depending on the distribution of the noise.
- The noise is skewed and has the kurtosis of a Gaussian, because this ICA does not use
  skewness. With 0/1 noise that is 1 in 20% of the cases, five variables, an edge between
  40% of the pairs and effects of 0.5 to 1.5, the order was right in 21% of samples of
  1,000, and that of `direct_lingam` in more than 99%.
"""
function ica_lingam(data::Matrix{Float64};
                    seed::Union{Int,Nothing}=nothing,
                    max_iter::Int=1000,
                    tol::Float64=1e-6)
    !isnothing(seed) && Random.seed!(seed)

    Z, scale = standardize(data)
    X_whitened, whitening_matrix = whiten(Z)
    W = fastica(X_whitened; max_iter=max_iter, tol=tol) * whitening_matrix
    causal_order = find_causal_order(W)

    B = estimate_effects(Z, scale, causal_order)
    LiNGAMResult(matrix_to_dag(B), causal_order, B)
end


"""
Whiten centered data to have identity covariance.

Uses the symmetric inverse root of the covariance. Unlike one made of eigenvectors alone,
it does not change when rounding flips the sign of an eigenvector. It is made from the
data, because their covariance loses digits if variables are nearly collinear.
"""
function whiten(X::Matrix{Float64})
    F = svd(X)
    root_n = sqrt(size(X, 1))
    root_n * F.U * F.Vt, root_n * F.V * Diagonal(1 ./ F.S) * F.Vt
end


"""FastICA with log-cosh non-linearity, for all components at the same time."""
function fastica(X::Matrix{Float64}; max_iter::Int=1000, tol::Float64=1e-6)
    nearest_orthogonal(M) = (F = svd(M); F.U * F.Vt)

    n_samples, n_components = size(X)
    W = nearest_orthogonal(randn(n_components, n_components))

    for _ in 1:max_iter
        W_old = W
        # Newton iteration with G(u) = log(cosh(u)), g(u) = tanh(u)
        g = tanh.(X * W')
        W = nearest_orthogonal(g' * X / n_samples - vec(mean(1 .- g .^ 2, dims=1)) .* W)
        # Converged when every component keeps its direction, up to sign
        all(abs.(sum(W .* W_old, dims=2)) .> 1 - tol) && return W
    end

    @warn "ICA did not converge in $max_iter iterations. The causal order is not reliable; " *
          "the noise may be close to Gaussian."
    W
end


"""
Read a causal order from the unmixing matrix W, last variable first.

Row k of W writes one noise term as a combination of the variables. The last variable of a
causal order is a cause of nothing, so it enters only the equation of its own noise: its
column of W has a single non-zero entry. Take the column that is closest to this, remove
its direction from the other columns, and repeat. The other columns are then those of an
unmixing matrix for the other variables. Dropping a row instead would leave the estimation
error of that row, which is large if effects are.

Directions of columns do not depend on units. The rule of Shimizu et al. (2006) compares
entries of W directly. It gives an order too when W is exact, but with an estimated W its
result changes with the units of the variables.
"""
function find_causal_order(W::Matrix{Float64})
    remaining = collect(axes(W, 2))
    causal_order = Int[]
    while !isempty(remaining)
        directions = mapslices(normalize, W[:, remaining], dims=1)
        position = argmax(vec(maximum(abs2, directions, dims=1)))
        pushfirst!(causal_order, popat!(remaining, position))
        last_direction = directions[:, position]
        W = W - last_direction * (last_direction' * W)
    end
    causal_order
end

end # module
