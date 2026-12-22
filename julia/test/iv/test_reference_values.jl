"""
Every IV estimator against linearmodels 7.1 (Python), an independent implementation.

The data are deterministic, so the test needs neither Python nor a random number generator.
The outcome and the treatment have nonzero means, and the errors are heteroskedastic: an
estimator that leaves out the intercept or the covariate fails here.

The reference values come from this data in Python:
- TSLS, LIML, Fuller: IV2SLS, IVLIML(..., fuller=1) with cov_type="robust" and with
  cov_type="unadjusted", debiased=True
- GMM: IVGMM(...).fit(cov_type="robust"), and its j_stat
- First-stage F and Anderson-Rubin: F-test of the instruments in the regression of D, and of
  Y - β₀D, on the constant, the covariate and the instruments
"""

using Test
using CausalEstimators
using Distributions
using LinearAlgebra
using Statistics

@testset "IV estimators against linearmodels" begin
    i = 1.0:200.0
    z = hcat(sin.(i), cos.(2.3 .* i))
    x = sin.(0.7 .* i .+ 1)
    e = cos.(1.9 .* i .+ 0.5) .+ 0.3 .* sin.(5.1 .* i)
    v = sin.(3.1 .* i .+ 2)
    d = 2 .+ 0.5 .* z[:, 1] .+ 0.3 .* z[:, 2] .+ 0.4 .* x .+ 0.6 .* e .+ 0.5 .* v
    y = 5 .+ 2 .* d .- 1.5 .* x .+ e .* (1 .+ 0.5 .* x) .+ 0.1 .* z[:, 2]

    d_only(z) = 0.5 .* z[:, 1] .+ 0.3 .* z[:, 2]  # the part of d that the instruments move

    # (estimate, robust SE, classical SE)
    with_covariate = (
        tsls=(2.0742365361577426, 0.13383370945584233, 0.1348898376267098),
        liml=(2.063457010675011, 0.13608833597295147, 0.1364041827269024),
        k_liml=1.0057431796746636,
        fuller=(2.073045014864754, 0.13408147843761675, 0.1350565973724125),
        gmm=(2.074101451568131, 0.1338322372362109),
        hansen_j=1.1726363461338742,
        sargan_p=0.2838734719391549,
        first_stage_f=50.8416039496464,
        ar_at_2=0.6641945432648618,
        ar_at_1=11.774340556576046,
    )
    without_covariates = (
        tsls=(2.0273422802400365, 0.21896931756854043, 0.22940301073700395),
        liml=(2.0267774461868333, 0.22058722744597398, 0.2302526313846605),
        k_liml=1.0031603045918491,
        fuller=(2.0276806706126878, 0.2180000288395168, 0.22889252186669076),
        gmm=(2.0374554939316805, 0.21863502851075595),
        hansen_j=0.5766516851798811,
        sargan_p=0.42732752392098106,
        first_stage_f=42.36915507986434,
        ar_at_2=0.31803219010699274,
        ar_at_1=8.117475295956377,
    )
    one_instrument = (
        tsls=(1.9236302256201725, 0.2663999964798256, 0.26524705745741),
        liml=(1.9236302256201716, 0.2663999964798311, 0.26524705745741084),
        k_liml=1.0,
        fuller=(1.9270726662054407, 0.26182293963865505, 0.2629447376770788),
        gmm=(1.9236302256201658, 0.26639999647982315),
        hansen_j=nothing,
        sargan_p=nothing,
        first_stage_f=57.99254291738911,
        ar_at_2=0.08341247025725891,
        ar_at_1=9.319840599382143,
    )

    cases = (
        ("with a covariate", z, reshape(x, :, 1), with_covariate),
        ("without covariates", z, nothing, without_covariates),
        ("one instrument", z[:, 1:1], nothing, one_instrument),
    )

    all_estimators = (
        TSLS(), TSLS(robust=false), LIML(), LIML(robust=false), LIML(fuller=1.0),
        GMM(), GMM(weighting=:hac, bandwidth=3), AndersonRubin(), ConditionalLR(),
    )
    # The numbers of a solution; `nothing` counts as NaN
    function numbers(solution)
        fields = (:estimate, :se, :ci_lower, :ci_upper, :p_value, :overid_pvalue, :first_stage_fstat)
        return [Float64(something(getproperty(solution, field), NaN)) for field in fields]
    end
    same(a, b; rtol) = all(isapprox.(numbers(a), numbers(b); rtol=rtol, atol=1e-12, nans=true))

    @testset "$label" for (label, Z, X, expected) in cases
        problem = IVProblem(y, d, Z, X, (alpha=0.05,))
        estimators = (
            tsls=robust -> TSLS(robust=robust),
            liml=robust -> LIML(robust=robust),
            fuller=robust -> LIML(robust=robust, fuller=1.0),
        )

        for (name, make) in pairs(estimators)
            estimate, se_robust, se_classical = expected[name]
            robust, classical = solve(problem, make(true)), solve(problem, make(false))
            @test robust.estimate ≈ estimate rtol = 1e-8
            @test robust.se ≈ se_robust rtol = 1e-8
            @test classical.se ≈ se_classical rtol = 1e-8
        end
        @test solve(problem, LIML()).diagnostics.k_liml ≈ expected.k_liml rtol = 1e-8

        gmm = solve(problem, GMM(weighting=:optimal))
        @test gmm.estimate ≈ expected.gmm[1] rtol = 1e-8
        @test gmm.se ≈ expected.gmm[2] rtol = 1e-8

        if isnothing(expected.sargan_p)
            @test isnothing(solve(problem, TSLS()).overid_pvalue)
        else
            @test solve(problem, TSLS()).overid_pvalue ≈ expected.sargan_p rtol = 1e-8
            @test gmm.diagnostics.hansen_j ≈ expected.hansen_j rtol = 1e-8
        end

        # With one endogenous variable, the Cragg-Donald statistic is the first-stage F
        @test first_stage_fstat(d, Z, X)[1] ≈ expected.first_stage_f rtol = 1e-8
        @test cragg_donald_stat(d, Z, X) ≈ expected.first_stage_f rtol = 1e-8

        @test ar_test_statistic(y, d, Z, X, 2.0)[1] ≈ expected.ar_at_2 rtol = 1e-8
        @test ar_test_statistic(y, d, Z, X, 1.0)[1] ≈ expected.ar_at_1 rtol = 1e-8

        # With one instrument, the CLR statistic is the F statistic of Anderson-Rubin
        if size(Z, 2) == 1
            @test clr_test_statistic(y, d, Z, X, 1.0).lr_stat ≈ expected.ar_at_1 rtol = 1e-8
        end
    end

    @testset "Bounds of the Anderson-Rubin and CLR confidence sets" begin
        for (Z, X) in ((z, reshape(x, :, 1)), (z, nothing), (z[:, 1:1], nothing))
            problem = IVProblem(y, d, Z, X, (alpha=0.05,))
            ar, clr = solve(problem, AndersonRubin()), solve(problem, ConditionalLR())

            # At a bound, the p-value is alpha
            for β in (ar.ci_lower, ar.ci_upper)
                @test ar_test_statistic(y, d, Z, X, β)[2] ≈ 0.05 rtol = 1e-6
            end
            for β in (clr.ci_lower, clr.ci_upper)
                @test clr_test_statistic(y, d, Z, X, β).p_value ≈ 0.05 rtol = 1e-6
            end

            # With one instrument the two tests are the same
            if size(Z, 2) == 1
                @test [clr.ci_lower, clr.ci_upper] ≈ [ar.ci_lower, ar.ci_upper] rtol = 1e-8
            end
        end

        # Strong instruments: the CLR interval is almost the 2SLS interval
        d_strong = 10 .* d_only(z) .+ d
        y_strong = 2 .* d_strong .+ e
        problem = IVProblem(y_strong, d_strong, z, nothing, (alpha=0.05,))
        clr, tsls = solve(problem, ConditionalLR()), solve(problem, TSLS(robust=false))
        @test (clr.ci_upper - clr.ci_lower) / (tsls.ci_upper - tsls.ci_lower) ≈ 1 atol = 0.05

        # Instruments that do not move the treatment: every β is possible
        problem = IVProblem(y, d .- d_only(z), z, nothing, (alpha=0.05,))
        for estimator in (AndersonRubin(), ConditionalLR())
            solution = solve(problem, estimator)
            @test (solution.ci_lower, solution.ci_upper) == (-Inf, Inf)
            @test isfinite(solution.estimate)
        end

        # Instruments that contradict each other (effects 0 and 20): no β fits both
        problem = IVProblem(10 .* z[:, 2] .+ e, d_only(z) .+ 0.1 .* v, z, nothing, (alpha=0.05,))
        solution = solve(problem, AndersonRubin())
        @test isnan(solution.ci_lower) && isnan(solution.ci_upper)
    end

    @testset "The units of Y and D do not matter" begin
        original = IVProblem(y, d, z, reshape(x, :, 1), (alpha=0.05,))
        for (unit_y, unit_d) in ((1e-6, 1.0), (1.0, 1e-6), (1e6, 1e-6)), estimator in all_estimators
            rescaled = IVProblem(unit_y .* y, unit_d .* d, z, reshape(x, :, 1), (alpha=0.05,))
            ours, reference = solve(rescaled, estimator), solve(original, estimator)
            unit = unit_y / unit_d
            @test [ours.estimate, ours.se, ours.ci_lower, ours.ci_upper] ./ unit ≈
                  [reference.estimate, reference.se, reference.ci_lower, reference.ci_upper] rtol = 1e-6
            @test ours.p_value ≈ reference.p_value rtol = 1e-6
            @test ours.first_stage_fstat ≈ reference.first_stage_fstat rtol = 1e-6
        end
    end

    @testset "A first stage without noise" begin
        # With full compliance, D is an exact function of the instruments. The CLR test is then the
        # t test on the regression of Y on D, with the residual variance of Y given the instruments.
        for Z in (z, z[:, 1:1]), noise in (0.0, 1e-12, 1e-9, 1e-7)
            n, K = size(Z)
            d_exact = 2 .+ vec(sum(Z, dims=2)) .+ noise .* v
            y_exact = 5 .+ 2 .* d_exact .+ e
            problem = IVProblem(y_exact, d_exact, Z, nothing, (alpha=0.05,))

            exogenous = hcat(ones(n), Z)
            σ = norm(y_exact - exogenous * (exogenous \ y_exact)) / sqrt(n - K - 1)
            centered = d_exact .- mean(d_exact)
            estimate = dot(centered, y_exact) / dot(centered, centered)
            half_width = quantile(TDist(n - K - 1), 0.975) * σ / norm(centered)
            bounds = [estimate - half_width, estimate + half_width]

            clr = solve(problem, ConditionalLR(), estimate + half_width)
            @test [clr.ci_lower, clr.ci_upper] ≈ bounds rtol = 1e-6
            @test clr.p_value ≈ 0.05 rtol = 1e-5
            @test solve(problem, LIML()).estimate ≈ estimate rtol = 1e-6

            ar = solve(problem, AndersonRubin(), estimate + half_width)
            if K == 1
                @test [ar.ci_lower, ar.ci_upper] ≈ bounds rtol = 1e-6
                @test ar.p_value ≈ 0.05 rtol = 1e-5
            end
            @test ar.first_stage_fstat > 1e10
        end
    end

    @testset "An outcome without noise" begin
        # Y is an exact linear function of D, up to rounding: each confidence set is one point
        for Z in (z, z[:, 1:1]), β in (2.0, 0.3, -1.7, 123.4)
            problem = IVProblem(5 .+ β .* d, d, Z, nothing, (alpha=0.05,))
            for estimator in (AndersonRubin(), ConditionalLR())
                @test solve(problem, estimator, β).p_value == 1
                @test solve(problem, estimator, 1.1 * β).p_value < 1e-10
                solution = solve(problem, estimator)
                @test [solution.ci_lower, solution.ci_upper] ≈ [β, β] rtol = 1e-10
            end
            @test solve(problem, LIML()).estimate ≈ β rtol = 1e-10
        end
    end

    @testset "An outcome with little noise" begin
        # The intervals shrink with the noise, and p-values stay those of the interval
        problem(noise) = IVProblem(5 .+ 2 .* d .+ noise .* e, d, z, nothing, (alpha=0.05,))
        for estimator in (AndersonRubin(), ConditionalLR())
            reference = solve(problem(1.0), estimator)
            for noise in (1e-6, 1e-9, 2e-12)
                solution = solve(problem(noise), estimator)
                @test (solution.ci_upper - 2) / noise ≈ reference.ci_upper - 2 rtol = 1e-2
                @test solve(problem(noise), estimator, solution.ci_upper).p_value ≈ 0.05 rtol = 1e-2
            end
        end
    end

    @testset "Neither Y nor D has noise" begin
        # Two instruments that disagree and fit exactly: no estimate is better than another
        problem = IVProblem(z[:, 1], z[:, 1] .+ z[:, 2], z, nothing, (alpha=0.05,))
        @test_throws "LIML needs noise" solve(problem, LIML())
    end

    @testset "A control with a large offset and a small spread" begin
        # Some minutes of time stamps in milliseconds
        plain, timestamp = reshape(x, :, 1), reshape(1.7e12 .+ 1e6 .* x, :, 1)
        original, shifted = (IVProblem(y, d, z, X, (alpha=0.05,)) for X in (plain, timestamp))

        for estimator in all_estimators
            @test same(solve(shifted, estimator), solve(original, estimator); rtol=1e-6)
        end
        for statistic in (ar_test_statistic, clr_test_statistic)
            @test statistic(y, d, z, timestamp, 1.5)[1] ≈ statistic(y, d, z, plain, 1.5)[1] rtol = 1e-6
        end
        coefficients = solve(shifted, TSLS()).diagnostics.second_stage_coef
        @test coefficients[[2, 3]] .* [1, 1e6] ≈
              solve(original, TSLS()).diagnostics.second_stage_coef[[2, 3]] rtol = 1e-6

        # The same time in milliseconds and in days is one control
        twice = IVProblem(y, d, z, hcat(timestamp, timestamp ./ 86_400_000), (alpha=0.05,))
        for estimator in all_estimators
            @test same(solve(twice, estimator), solve(original, estimator); rtol=1e-6)
        end

        # The number of rows does not decide whether a control counts
        rows = 1:100_000
        many = (0.5 .* cos.(rows) .+ sin.(1.7 .* rows), reshape(cos.(1.3 .* rows), :, 1), cos.(rows))
        D, Z, X = many[1] .+ many[2][:, 1], many[2], reshape(many[3], :, 1)
        Y = D .+ X[:, 1] .+ cos.(2.1 .* rows)
        ours, reference = (
            solve(IVProblem(Y, D, Z, controls, (alpha=0.05,)), TSLS()) for controls in (1.7e9 .+ 0.01 .* X, X)
        )
        @test same(ours, reference; rtol=1e-3)
    end

    @testset "The units of the instruments and the covariate do not matter" begin
        X = reshape(x, :, 1)
        rescaled = (z .* [1e9 1e-12], 1e17 .* X)
        @test first_stage_fstat(d, rescaled...)[1] ≈ first_stage_fstat(d, z, X)[1] rtol = 1e-8
        for statistic in (ar_test_statistic, clr_test_statistic)
            @test statistic(y, d, rescaled..., 1.5)[1] ≈ statistic(y, d, z, X, 1.5)[1] rtol = 1e-8
        end
    end

    @testset "Collinear columns" begin
        covariate = reshape(x, :, 1)

        # Instruments that are collinear, with each other or with the covariate, identify nothing new
        for (Z, X) in ((hcat(z, z[:, 1] .- 3 .* z[:, 2]), nothing), (hcat(z, 5 .+ 2 .* x), covariate))
            problem = IVProblem(y, d, Z, X, (alpha=0.05,))
            for estimator in (TSLS(), LIML(), GMM(), AndersonRubin(), ConditionalLR())
                @test_throws "collinear" solve(problem, estimator)
            end
        end

        # A redundant covariate changes nothing, not even the degrees of freedom
        redundant = hcat(x, 3 .- 2 .* x, ones(200), zeros(200))
        for Z in (z, z[:, 1:1]), estimator in all_estimators
            ours, reference = (
                solve(IVProblem(y, d, Z, X, (alpha=0.05,)), estimator) for X in (redundant, covariate)
            )
            @test same(ours, reference; rtol=1e-8)
        end
        ours, reference = (
            solve(IVProblem(y, d, z, X, (alpha=0.05,)), TSLS()).diagnostics for X in (redundant, covariate)
        )
        @test ours.first_stage_coef ≈ reference.first_stage_coef rtol = 1e-8
        @test ours.first_stage_se[2:3] ≈ reference.first_stage_se[2:3] rtol = 1e-8
        @test ours.second_stage_coef[2] ≈ reference.second_stage_coef[2] rtol = 1e-8

        # A treatment that is a combination of the covariates has no first stage
        @test_throws "does not vary" first_stage_fstat(3 .- 2 .* x, z, covariate)
        @test_throws "does not vary" ar_test_statistic(y, 3 .- 2 .* x, z, covariate, 1.0)
    end

    @testset "Coefficients and standard errors of the stages" begin
        # Reference: ordinary least squares with full design matrices
        X = reshape(x, :, 1)
        diagnostics = solve(IVProblem(y, d, z, X, (alpha=0.05,)), TSLS()).diagnostics
        first_stage = hcat(ones(200), z, X)
        coefficients = first_stage \ d
        σ² = sum(abs2, d - first_stage * coefficients) / (200 - 4)
        @test diagnostics.first_stage_coef ≈ coefficients[2:3] rtol = 1e-10
        @test diagnostics.first_stage_se ≈ sqrt.(σ² .* diag(inv(first_stage' * first_stage))) rtol = 1e-10
        @test diagnostics.second_stage_coef ≈ hcat(ones(200), first_stage * coefficients, X) \ y rtol = 1e-10

        # The estimate is the second coefficient of the second stage, also if Y has a large mean
        far = solve(IVProblem(y .+ 1e12, d, z, X, (alpha=0.05,)), TSLS())
        @test far.diagnostics.second_stage_coef[2] ≈ far.estimate rtol = 1e-10
    end

    @testset "The first step of GMM is 2SLS" begin
        problem = IVProblem(y, d, z, reshape(x, :, 1), (alpha=0.05,))
        for weighting in (:optimal, :hac)
            first_step = solve(problem, GMM(weighting=weighting)).diagnostics.initial_estimate
            @test first_step ≈ solve(problem, TSLS()).estimate rtol = 1e-10
        end
    end

    @testset "A covariate that marks one observation" begin
        # It makes the residual of this observation zero, so 2SLS is 2SLS without the observation.
        # The optimal weights do not exist: one combination of the moments has no variance.
        marked, others = hcat(x, 1:200 .== 3), setdiff(1:200, 3)
        problem = IVProblem(y, d, z, marked, (alpha=0.05,))
        without = IVProblem(y[others], d[others], z[others, :], reshape(x[others], :, 1), (alpha=0.05,))
        for estimator in (TSLS(), LIML())
            @test solve(problem, estimator).estimate ≈ solve(without, estimator).estimate rtol = 1e-8
            @test solve(problem, estimator).se ≈ solve(without, estimator).se rtol = 1e-8
        end
        for weighting in (:optimal, :hac), columns in (1:2, 2:-1:1), unit in (1, 7)
            rotated = IVProblem(y, d, unit .* z[:, columns], unit .* marked[:, columns], (alpha=0.05,))
            @test_throws "covariance of the moments is singular" solve(rotated, GMM(weighting=weighting))
        end
    end

    @testset "LIML does not depend on the size of noise that the instruments leave" begin
        # β minimizes explained / unexplained variation of Y - βD. The unexplained part is
        # proportional to the square of this noise for every β, so its size drops out.
        A = hcat(ones(200), z)
        unexplained(a) = a - A * (A \ a)
        estimates = map((1, 1e-4, 1e-9)) do size
            D = 2 .+ 3 .* z[:, 1] .+ size .* unexplained(d)
            Y = 5 .+ z[:, 1] .+ z[:, 2] .+ size .* unexplained(y)
            solve(IVProblem(Y, D, z, nothing, (alpha=0.05,)), LIML()).estimate
        end
        @test estimates[2] ≈ estimates[1] rtol = 1e-6
        @test estimates[3] ≈ estimates[1] rtol = 1e-4
    end

    @testset "What the confidence sets and the CLR solution report" begin
        problem = IVProblem(y, d, z, nothing, (alpha=0.05,))
        for (confidence_set, make, p_value) in (
            (ar_confidence_set, AndersonRubin, β -> ar_test_statistic(y, d, z, nothing, β)[2]),
            (clr_confidence_set, ConditionalLR, β -> clr_test_statistic(y, d, z, nothing, β).p_value),
        )
            # The grid points that are not rejected
            result = confidence_set(problem, make(grid_size=41); grid_min=1.0, grid_max=3.0)
            grid = range(1.0, 3.0, length=41)
            @test result.ci_set == [β for β in grid if p_value(β) > 0.05]
            @test 0 < length(result.ci_set) < 41
        end

        # The interval has the width of a normal interval with this standard error
        for alpha in (0.05, 0.2)
            solution = solve(problem, ConditionalLR(alpha=alpha))
            width = solution.ci_upper - solution.ci_lower
            @test solution.se ≈ width / (2 * quantile(Normal(), 1 - alpha / 2)) rtol = 1e-10
            @test solution.estimate ≈ (solution.ci_lower + solution.ci_upper) / 2 rtol = 1e-10
        end
    end

    @testset "The CLR statistics as Moreira (2003) defines them" begin
        # From his sufficient statistics S and T and the covariance of the reduced-form residuals
        centered(a) = a .- mean(a, dims=1)
        for β in (1.5, 2.0, 2.4)
            Z, Y = centered(z), centered(hcat(y, d))
            reduced_form = Z \ Y
            Ω = (Y - Z * reduced_form)' * (Y - Z * reduced_form) / (200 - 3)
            a, b = [β, 1], [1, -β]
            root = inv(sqrt(Symmetric(Z' * Z)))
            S = root * (Z' * Y) * b / sqrt(b' * Ω * b)
            T = root * (Z' * Y) * (Ω \ a) / sqrt(a' * (Ω \ a))
            qS, qT, qST = dot(S, S), dot(T, T), dot(S, T)

            ours = clr_test_statistic(y, d, z, nothing, β)
            @test ours.qS ≈ qS rtol = 1e-8
            @test ours.qT ≈ qT rtol = 1e-8
            @test ours.lr_stat ≈ (qS - qT + sqrt((qS + qT)^2 - 4 * (qS * qT - qST^2))) / 2 rtol = 1e-6
        end
    end

    @testset "Whole numbers and Float32" begin
        # The same numbers as Int and as Float64
        Y, D, Z, X = (round.(Int, 100 .* a) for a in (y, d, z, reshape(x, :, 1)))
        problem = IVProblem(Y, D, Z, X, (alpha=0.05,))
        reference = IVProblem(float(Y), float(D), float(Z), float(X), (alpha=0.05,))
        for estimator in all_estimators
            @test isequal(numbers(solve(problem, estimator)), numbers(solve(reference, estimator)))
        end
        @test first_stage_fstat(D, Z, X) == first_stage_fstat(float(D), float(Z), float(X))
        @test cragg_donald_stat(D, Z, X) == cragg_donald_stat(float(D), float(Z), float(X))
        for statistic in (ar_test_statistic, clr_test_statistic)
            @test statistic(Y, D, Z, X, 2) == statistic(float(Y), float(D), float(Z), float(X), 2.0)
        end

        small = IVProblem(Float32.(y), Float32.(d), Float32.(z), reshape(Float32.(x), :, 1), (alpha=0.05,))
        original = IVProblem(y, d, z, reshape(x, :, 1), (alpha=0.05,))
        for estimator in all_estimators
            solution = solve(small, estimator)
            @test solution isa IVSolution{Float32}
            @test same(solution, solve(original, estimator); rtol=1e-3)
        end

        # A control that is redundant up to the rounding of Float32 is redundant
        control = Float32.(x)
        twice = IVProblem(small.outcomes, small.treatment, small.instruments, hcat(control, control ./ 3), (alpha=0.05,))
        for estimator in all_estimators
            @test same(solve(twice, estimator), solve(small, estimator); rtol=1e-5)
        end
    end

    @testset "The confidence level is that of the estimator" begin
        problem = IVProblem(y, d, z, nothing, (alpha=0.05,))
        for make in (AndersonRubin, ConditionalLR)
            wide, narrow = solve(problem, make(alpha=0.05)), solve(problem, make(alpha=0.2))
            @test (wide.alpha, narrow.alpha) == (0.05, 0.2)
            @test wide.ci_lower < narrow.ci_lower < narrow.ci_upper < wide.ci_upper
        end
    end

    @testset "Adding a constant to Y, D and Z changes nothing" begin
        shifted = IVProblem(y .+ 100, d .- 40, z .+ 7, nothing, (alpha=0.05,))
        original = IVProblem(y, d, z, nothing, (alpha=0.05,))
        for estimator in (TSLS(), LIML(), LIML(fuller=1.0), GMM(), GMM(weighting=:hac, bandwidth=3))
            @test solve(shifted, estimator).estimate ≈ solve(original, estimator).estimate rtol = 1e-6
            @test solve(shifted, estimator).se ≈ solve(original, estimator).se rtol = 1e-6
        end
        # Y - β₀D is shifted by a constant, whatever β₀ is
        for statistic in (ar_test_statistic, clr_test_statistic)
            @test statistic(y .+ 100, d .- 40, z .+ 7, nothing, 1.5)[1] ≈
                  statistic(y, d, z, nothing, 1.5)[1] rtol = 1e-6
        end
    end
end
