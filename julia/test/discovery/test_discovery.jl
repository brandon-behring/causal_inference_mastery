"""
    Tests for Causal Discovery Module

Session 133: Validation of PC algorithm and LiNGAM.
"""

using Test
using Random
using Statistics
using LinearAlgebra

# Include the module
include("../../src/discovery/Discovery.jl")
using .Discovery
using .Discovery.DiscoveryTypes  # add_edge!, is_acyclic and others that Discovery does not export


@testset "Discovery Module" begin

    @testset "Graph Types" begin
        @testset "Graph creation and manipulation" begin
            g = Graph(5)
            @test g.n_nodes == 5
            @test n_edges(g) == 0

            add_edge!(g, 1, 2)
            @test has_edge(g, 1, 2)
            @test has_edge(g, 2, 1)
            @test n_edges(g) == 1

            remove_edge!(g, 1, 2)
            @test !has_edge(g, 1, 2)
        end

        @testset "DAG creation and properties" begin
            dag = DAG(4)
            add_edge!(dag, 1, 2)  # 1 → 2
            add_edge!(dag, 2, 3)  # 2 → 3
            add_edge!(dag, 1, 3)  # 1 → 3

            @test has_edge(dag, 1, 2)
            @test !has_edge(dag, 2, 1)
            @test 1 in parents(dag, 2)
            @test 3 in children(dag, 2)

            order = topological_order(dag)
            @test findfirst(==(1), order) < findfirst(==(2), order)
            @test findfirst(==(2), order) < findfirst(==(3), order)
        end

        @testset "CPDAG operations" begin
            cpdag = CPDAG(3)
            add_undirected_edge!(cpdag, 1, 2)
            @test has_undirected_edge(cpdag, 1, 2)
            @test has_any_edge(cpdag, 1, 2)

            add_directed_edge!(cpdag, 2, 3)
            @test has_directed_edge(cpdag, 2, 3)
            @test !has_undirected_edge(cpdag, 2, 3)
        end
    end

    @testset "DAG Generation" begin
        @testset "Random DAG is acyclic" begin
            for seed in 1:10
                dag = generate_random_dag(8; edge_prob=0.4, seed=seed)
                @test is_acyclic(dag)
            end
        end

        @testset "Data generation from DAG" begin
            dag = generate_random_dag(5; edge_prob=0.3, seed=42)
            data, B = generate_dag_data(dag, 1000; seed=42)

            @test size(data) == (1000, 5)
            @test size(B) == (5, 5)

            # B should have non-zero entries only where DAG has edges
            for i in 1:5, j in 1:5
                if dag.adjacency[i, j] == 0
                    @test B[i, j] == 0
                end
            end
        end

        @testset "Different noise types" begin
            dag = generate_random_dag(3; edge_prob=0.5, seed=42)

            for noise in [:gaussian, :laplace, :uniform, :exponential]
                data, _ = generate_dag_data(dag, 500; noise_type=noise, seed=42)
                @test size(data, 1) == 500
                @test all(isfinite, data)
            end
        end
    end

    @testset "Independence Tests" begin
        Random.seed!(42)
        n = 500

        @testset "Independent variables" begin
            X = randn(n)
            Y = randn(n)
            data = hcat(X, Y)

            result = fisher_z_test(data, 1, 2; alpha=0.05)
            @test result.pvalue > 0.05
            @test result.independent
        end

        @testset "Dependent variables" begin
            X = randn(n)
            Y = 0.8 * X + 0.3 * randn(n)
            data = hcat(X, Y)

            result = fisher_z_test(data, 1, 2; alpha=0.05)
            @test result.pvalue < 0.05
            @test !result.independent
        end

        @testset "Conditional independence" begin
            # Z → X, Z → Y (confounded)
            Z = randn(n)
            X = 0.7 * Z + 0.3 * randn(n)
            Y = 0.7 * Z + 0.3 * randn(n)
            data = hcat(X, Y, Z)

            # Unconditional: X and Y are dependent
            result_unc = fisher_z_test(data, 1, 2; alpha=0.05)
            @test !result_unc.independent

            # Conditional on Z: X ⊥ Y | Z
            result_cond = fisher_z_test(data, 1, 2, [3]; alpha=0.05)
            @test result_cond.independent
        end

        @testset "Partial correlation" begin
            Z = randn(n)
            X = 0.7 * Z + 0.3 * randn(n)
            Y = 0.7 * Z + 0.3 * randn(n)
            data = hcat(X, Y, Z)

            ρ_unc = partial_correlation(data, 1, 2)
            ρ_cond = partial_correlation(data, 1, 2, [3])

            @test abs(ρ_unc) > 0.3
            @test abs(ρ_cond) < 0.15
        end
    end

    @testset "PC Algorithm" begin
        @testset "Chain structure" begin
            # X1 → X2 → X3
            dag = DAG(3)
            add_edge!(dag, 1, 2)
            add_edge!(dag, 2, 3)

            data, _ = generate_dag_data(dag, 1000; seed=42)
            result = pc_algorithm(data; alpha=0.01)

            # Skeleton should recover both edges
            prec, rec, f1 = skeleton_f1(result.skeleton, dag)
            @test f1 >= 0.6
        end

        @testset "Collider (v-structure)" begin
            # X1 → X2 ← X3
            dag = DAG(3)
            add_edge!(dag, 1, 2)
            add_edge!(dag, 3, 2)

            data, _ = generate_dag_data(dag, 1000; seed=42)
            result = pc_algorithm(data; alpha=0.01)

            # V-structure should be detected
            @test has_directed_edge(result.cpdag, 1, 2) || has_directed_edge(result.cpdag, 3, 2)
        end

        @testset "Larger DAG" begin
            dag = generate_random_dag(6; edge_prob=0.3, seed=42)
            data, _ = generate_dag_data(dag, 1000; seed=42)

            result = pc_algorithm(data; alpha=0.01)

            # Should complete without error
            @test result.n_ci_tests > 0
            @test n_edges(result.skeleton) > 0
        end
    end

    @testset "LiNGAM" begin
        chain, fork = DAG(3), DAG(3)
        add_edge!(chain, 1, 2)  # X1 → X2 → X3
        add_edge!(chain, 2, 3)
        add_edge!(fork, 2, 1)   # X1 ← X2 → X3
        add_edge!(fork, 2, 3)

        # Does the estimated order put the cause first in every edge of the true DAG?
        function all_forward(result, dag)
            place = invperm(result.causal_order)
            all(place[i] < place[j] for (i, j) in Tuple.(findall(==(1), dag.adjacency)))
        end

        for lingam in (direct_lingam, ica_lingam)
            @testset "$lingam: order and effects" begin
                # 20 samples each; a random order fits the chain in 1 of 6, the fork in 1 of 3
                for noise_type in (:laplace, :uniform, :exponential), dag in (chain, fork)
                    @test all(1:20) do seed
                        data, _ = generate_dag_data(dag, 1000; noise_type, seed)
                        all_forward(lingam(data; seed), dag)
                    end
                end

                data, B = generate_dag_data(chain, 1000; noise_type=:laplace, seed=42)
                result = lingam(data; seed=42)
                @test result.causal_order == [1, 2, 3]
                @test has_edge(result.dag, 1, 2) && has_edge(result.dag, 2, 3)
                @test result.adjacency_matrix ≈ B atol = 0.1

                # X1 → X3 is absent. The test for an effect errs in about 1 of 20 samples.
                @test count(1:20) do seed
                    data, _ = generate_dag_data(chain, 1000; noise_type=:laplace, seed)
                    has_edge(lingam(data; seed).dag, 1, 3)
                end <= 4
            end

            # Most of the variation of a variable is then that of its causes
            @testset "$lingam: strong effects" begin
                @test all(1:20) do seed
                    dag = generate_random_dag(5; edge_prob=0.8, seed)
                    data, _ = generate_dag_data(
                        dag, 2000; noise_type=:exponential, coef_range=(3.0, 5.0), seed)
                    all_forward(lingam(data; seed), dag)
                end
            end

            # Two variables that agree to nine digits show no direction, but a known effect
            @testset "$lingam: nearly collinear variables" begin
                noise, _ = generate_dag_data(DAG(3), 1000; noise_type=:laplace, seed=42)
                x, e1, e2 = eachcol(noise)
                result = lingam([x 2x + 1e-9 * e1 x + e2]; seed=42)
                first, second = filter(<=(2), result.causal_order)
                @test result.adjacency_matrix[first, second] ≈ (first == 1 ? 2 : 0.5) rtol = 1e-6
                @test all(isfinite, result.adjacency_matrix)
            end

            @testset "$lingam: units do not matter" begin
                units = [1e-6, 1e3, 1.0, 1e6, 1e-3]
                dag = generate_random_dag(5; edge_prob=0.6, seed=42)
                for seed in 1:10
                    data, _ = generate_dag_data(dag, 1000; noise_type=:laplace, seed)
                    result, rescaled = lingam(data; seed), lingam(data .* units'; seed)
                    @test rescaled.causal_order == result.causal_order
                    @test rescaled.adjacency_matrix ./ units' .* units ≈ result.adjacency_matrix
                end
            end

            # The mean of 1,000 numbers near 1e15 is off by up to a tenth of their spread
            @testset "$lingam: a large mean does not matter" begin
                data, _ = generate_dag_data(chain, 1000; noise_type=:laplace, seed=42)
                data = round.(8 .* data) ./ 8  # exact after the shift, too
                result, shifted = lingam(data; seed=1), lingam(data .+ 1e15; seed=1)
                @test shifted.causal_order == result.causal_order
                @test shifted.adjacency_matrix ≈ result.adjacency_matrix atol = 1e-9
            end

            @testset "$lingam: unusable data" begin
                data, _ = generate_dag_data(chain, 100; noise_type=:laplace, seed=42)
                with_column(x) = [data[:, 1:2] x]
                @test_throws "missing or infinite" lingam(with_column(fill(NaN, 100)))
                @test_throws "variables [3] are constant" lingam(with_column(fill(0.1, 100)))
                @test_throws "linear combination" lingam(with_column(3 .* data[:, 1] .+ 1))
            end
        end

        @testset "Likelihood ratio" begin
            likelihood_ratio = Discovery.LiNGAM.likelihood_ratio
            standardized(v) = (v .- mean(v)) ./ std(v, corrected=false)
            e1, e2 = (-log.(1 .- mod.((1:500) .* sqrt(k), 1)) for k in (2, 3))

            # The value is that of `DirectLiNGAM._diff_mutual_info` in Python's `lingam` 1.13.0
            x, y = standardized(e1), standardized(e1 + e2)
            @test likelihood_ratio(x, y) ≈ 0.406786314287185 rtol = 1e-9
            @test likelihood_ratio(y, x) == -likelihood_ratio(x, y)

            # Variables that agree to 8 to 12 digits show no direction
            for d in 10.0 .^ (-12:-8)
                @test likelihood_ratio(x, standardized(e1 + d * e2)) ≈ 0 atol = 1e-3
            end
        end

        @testset "Larger DAG with Laplace noise" begin
            dag = generate_random_dag(8; edge_prob=0.4, seed=42)
            data, _ = generate_dag_data(dag, 2000; noise_type=:laplace, seed=42)

            @test all_forward(direct_lingam(data), dag)
            @test all_forward(ica_lingam(data; seed=42), dag)
        end

        @testset "ICA warns when it did not converge" begin
            data, _ = generate_dag_data(chain, 1000; noise_type=:laplace, seed=42)
            @test_logs (:warn, r"ICA did not converge in 1 iterations") ica_lingam(
                data; seed=42, max_iter=1)
        end
    end

    @testset "Evaluation Metrics" begin
        @testset "Skeleton F1" begin
            true_dag = DAG(4)
            add_edge!(true_dag, 1, 2)
            add_edge!(true_dag, 2, 3)
            add_edge!(true_dag, 3, 4)

            # Perfect skeleton
            skeleton = Graph(4)
            add_edge!(skeleton, 1, 2)
            add_edge!(skeleton, 2, 3)
            add_edge!(skeleton, 3, 4)

            prec, rec, f1 = skeleton_f1(skeleton, true_dag)
            @test prec ≈ 1.0
            @test rec ≈ 1.0
            @test f1 ≈ 1.0
        end

        @testset "SHD" begin
            true_dag = DAG(3)
            add_edge!(true_dag, 1, 2)
            add_edge!(true_dag, 2, 3)

            # Exact match
            cpdag = dag_to_cpdag(true_dag)
            shd = compute_shd(cpdag, true_dag)
            @test shd == 0
        end
    end

end  # main testset

println("All discovery tests passed!")
