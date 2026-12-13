# Poisson solver (issue #104): exact discrete solutions, orders of convergence, singular problems,
# warm starts and the constructors. The full study (iterations, timings, Float32) is
# scripts/37_poisson.jl.
using LatticeBoltzmann, Test

# Plates at the two ends of the last axis (solid nodes 1 and n), fluid y = j - 3/2 ∈ (0, L), L = n - 2
plates(n) = (I...) -> I[end] == 1 || I[end] == n

@testset "Poisson solver" begin
    @testset "parabola between plates: exact solution plus f/(8ε) ($(D)D)" for D in (1, 2, 3)
        n, ε, f = 20, 2.0, 1e-3
        dims = (ntuple(_ -> 3, D - 1)..., n)
        solver = PoissonSolver(dims; T = Float64, ε, solid = plates(n), wall_value = 0.0)
        ψ = zeros(dims)
        stats = solve_poisson!(solver, ψ, f)
        @test stats.converged
        @test stats.background == 0
        L = n - 2
        y = (2:n-1) .- 1.5
        exact = @. f * y * (L - y) / (2ε)
        line(A) = [A[ntuple(_ -> 2, D - 1)..., j] for j in 2:n-1]
        @test maximum(abs, line(ψ) .- exact .- f / (8ε)) < 1e-14
        ## the same everywhere across the plates; wall values on the solid nodes
        @test all(ψ[I] ≈ ψ[ntuple(_ -> 1, D - 1)..., I[D]] for I in CartesianIndices(dims))
        @test all(iszero, selectdim(ψ, D, 1)) && all(iszero, selectdim(ψ, D, n))
        ## the field is exact (the one-sided difference at the walls removes the uniform shift)
        E = zeros(dims..., D)
        electric_field!(E, solver, ψ)
        Ey = [E[ntuple(_ -> 2, D - 1)..., j, D] for j in 2:n-1]
        @test maximum(abs, Ey .+ f .* (L .- 2 .* y) ./ (2ε)) < 1e-14
        @test all(iszero, E[ntuple(_ -> Colon(), D)..., 1:D-1])
        @test all(iszero, selectdim(E, D, 1))
    end

    @testset "flux wall (surface charge)" begin
        n, ε, σ = 18, 0.5, 2e-3
        L = n - 2
        y = (2:n-1) .- 1.5
        for f in (0.0, 1e-4)
            solver = PoissonSolver((2, n); T = Float64, ε, solid = plates(n),
                                   wall_flux = (i, j) -> j == 1 ? σ : nothing,
                                   wall_value = (i, j) -> j == n ? 0.0 : nothing)
            ψ = zeros(2, n)
            @test solve_poisson!(solver, ψ, f).converged
            exact = @. σ * (L - y) / ε + f * (L^2 - y^2) / (2ε)
            ## linear part exact, the quadratic part shifted by f/(8ε) by the fixed value
            @test maximum(abs, ψ[1, 2:n-1] .- exact .- f / (8ε)) < 1e-13
            E = zeros(2, n, 2)
            electric_field!(E, solver, ψ)
            @test maximum(abs, E[1, 2:n-1, 2] .- (σ / ε .+ f .* y ./ ε)) < 1e-14
            @test ψ[1, 1] == 0   # no fixed value: zero on the solid node
        end
    end

    @testset "second order: periodic sines" begin
        err(N) = begin
            k, ε = 2π / N, 1.5
            exact = [sin(k * (i - 1)) * sin(k * (j - 1)) for i in 1:N, j in 1:N]
            solver = PoissonSolver((N, N); T = Float64, ε)
            ψ = zeros(N, N)
            stats = solve_poisson!(solver, ψ, 2ε * k^2 .* exact)
            @test stats.converged && abs(stats.background) < 1e-15
            E = zeros(N, N, 2)
            electric_field!(E, solver, ψ)
            Ey = [-k * sin(k * (i - 1)) * cos(k * (j - 1)) for i in 1:N, j in 1:N]
            maximum(abs, ψ .- exact), maximum(abs, E[:, :, 2] .- Ey) / k
        end
        e = err.((16, 32, 64))
        for a in 1:2
            @test 3.9 < e[1][a] / e[2][a] < 4.1
            @test 3.9 < e[2][a] / e[3][a] < 4.1
        end
    end

    @testset "curved walls: first order staircase, second order with shape ($(D)D)" for D in (2, 3)
        function ball(R; useshape)
            N = 2R + 4
            dims = ntuple(_ -> N, D)
            center = ntuple(d -> N / 2 + (0.31, 0.17, -0.23)[d], D)
            r(I) = sqrt(sum(abs2, Tuple(I) .- 0.5 .- center))
            f = 2D / R^2
            solver = useshape ? PoissonSolver(dims; T = Float64, shape = !Sphere(center, R), wall_value = 0.0) :
                     PoissonSolver(dims; T = Float64, solid = (I...) -> r(CartesianIndex(I)) > R, wall_value = 0.0)
            ψ = zeros(dims)
            @test solve_poisson!(solver, ψ, f).converged
            fluid = .!issolid(solver)
            maximum(abs(ψ[I] - f * (R^2 - r(I)^2) / 2D) for I in CartesianIndices(dims) if fluid[I])
        end
        Rs = D == 2 ? (8, 16, 32) : (6, 12)
        stair = [ball(R; useshape = false) for R in Rs]
        smooth = [ball(R; useshape = true) for R in Rs]
        @test all(1.6 < stair[i] / stair[i+1] < 2.4 for i in 1:length(Rs)-1)
        @test all(3.5 < smooth[i] / smooth[i+1] < 4.5 for i in 1:length(Rs)-1)
    end

    @testset "singular problems" begin
        N = 32
        k = 2π / N
        f = [sin(k * (i - 1)) * cos(2k * (j - 1)) for i in 1:N, j in 1:N]
        solver = PoissonSolver((N, N); T = Float64)
        @test solver.nfloating == N^2
        ψ1, ψ2 = zeros(N, N), zeros(N, N)
        solve_poisson!(solver, ψ1, f)
        stats = solve_poisson!(solver, ψ2, f .+ 0.25)
        @test stats.converged
        @test stats.background ≈ 0.25
        @test maximum(abs, ψ2 .- ψ1) < 1e-12
        @test abs(sum(ψ2)) < 1e-12

        ## a channel periodic along x with charged walls and a neutralizing uniform charge: no fixed value,
        ## the field is exact, E = σ/ε (1 - 2y/L)
        n, ε, σ = 18, 0.8, 1e-3
        L = n - 2
        solver = PoissonSolver((4, n); T = Float64, ε, solid = plates(n), wall_flux = σ)
        ψ = zeros(4, n)
        stats = solve_poisson!(solver, ψ, -2σ / L)
        @test stats.converged && abs(stats.background) < 1e-17
        E = zeros(4, n, 2)
        electric_field!(E, solver, ψ)
        y = (2:n-1) .- 1.5
        @test maximum(abs, E[2, 2:n-1, 2] .- σ / ε .* (1 .- 2 .* y ./ L)) < 1e-14
        @test abs(sum(ψ[:, 2:n-1])) < 1e-14
        ## a net charge is removed as a uniform background (per node, in units of f)
        stats = solve_poisson!(solver, ψ, 0.0)
        @test stats.background ≈ 2σ / L

        ## a large constant in the initial guess of a singular problem is removed first (it would
        ## otherwise hide the update in single-precision rounding)
        s1 = PoissonSolver((4,))
        ψa, ψb = fill(1f8, 4), zeros(Float32, 4)
        sa = solve_poisson!(s1, ψa, Float32[1, -1, 1, -1])
        solve_poisson!(s1, ψb, Float32[1, -1, 1, -1])
        @test sa.converged && sa.residual < 1e-5
        @test ψa ≈ ψb

        ## two parts without a fixed value: a closed pocket inside a periodic box
        ring(i, j) = 4 <= max(abs(i - 8), abs(j - 8)) <= 5
        @test_throws ArgumentError PoissonSolver((16, 16); solid = ring)
        ## a fixed value on the ring anchors both parts
        @test PoissonSolver((16, 16); solid = ring, wall_value = 0.0).nfloating == 0

        ## one floating pocket next to an anchored part: plates with fixed values, a zero-flux ring
        ## around the pocket. Outside: the same as with the pocket filled; inside: zero mean, the
        ## discrete equation with the pocket mean as background
        n = 20
        plates2(i, j) = j == 1 || j == n
        ring2(i, j) = 4 <= max(abs(i - 10), abs(j - 10)) <= 5
        inside(i, j) = max(abs(i - 10), abs(j - 10)) < 4
        fv(i, j) = 1e-3 * (1 + sin(0.7i) * cos(0.4j))
        f = [fv(i, j) for i in 1:n, j in 1:n]
        ε = 2.0
        s = PoissonSolver((n, n); T = Float64, ε, solid = (i, j) -> plates2(i, j) || ring2(i, j),
                          wall_value = (i, j) -> plates2(i, j) ? 0.1 * j : nothing)
        filled = PoissonSolver((n, n); T = Float64, ε,
                               solid = (i, j) -> plates2(i, j) || ring2(i, j) || inside(i, j),
                               wall_value = (i, j) -> plates2(i, j) ? 0.1 * j : nothing)
        @test s.nfloating == count(I -> inside(Tuple(I)...), CartesianIndices((n, n)))
        ψ, ψf = fill(5.0, n, n), zeros(n, n)
        st = solve_poisson!(s, ψ, f; tol = 1e-14)
        solve_poisson!(filled, ψf, f; tol = 1e-14)
        pocket = [inside(i, j) for i in 1:n, j in 1:n]
        outside = .!issolid(s) .& .!pocket
        @test st.converged
        @test st.background ≈ sum(f[pocket]) / count(pocket)
        @test maximum(abs, ψ[outside] - ψf[outside]) < 1e-12
        @test abs(sum(ψ[pocket])) < 1e-12
        lap = [pocket[i, j] ? ε * sum(ψ[i, j] - ψ[i + a, j + b] for (a, b) in ((1, 0), (-1, 0), (0, 1), (0, -1))
                                      if pocket[i + a, j + b]) : 0.0 for i in 1:n, j in 1:n]
        @test maximum(abs, (lap - f .+ st.background)[pocket]) < 1e-12
    end

    @testset "warm start" begin
        n = 66
        solver = PoissonSolver((n, n); T = Float64, solid = (i, j) -> i in (1, n) || j in (1, n), wall_value = 0.0)
        f = [1e-3 * (1 + sin(0.1i) * cos(0.07j)) for i in 1:n, j in 1:n]
        ψ = zeros(n, n)
        cold = solve_poisson!(solver, ψ, f)
        @test cold.converged && cold.iterations > 50
        again = solve_poisson!(solver, ψ, f)
        @test again.converged && again.iterations == 0
        f2 = f .* (1 .+ 1e-3 .* sin.(0.3 .* (1:n) .+ (1:n)'))
        warm = solve_poisson!(solver, copy(ψ), f2)
        @test warm.converged && warm.iterations < cold.iterations
        ## junk on the solid nodes of the initial guess is ignored
        ψnan = copy(ψ)
        ψnan[1, :] .= NaN
        ψref = copy(ψ)
        solve_poisson!(solver, ψref, f2)
        solve_poisson!(solver, ψnan, f2)
        @test ψnan == ψref
    end

    @testset "single precision" begin
        n = 66
        solid = (i, j) -> i in (1, n) || j in (1, n)
        f = [1e-3 * (1 + sin(0.1i) * cos(0.07j)) for i in 1:n, j in 1:n]
        ψ64, ψ32 = zeros(n, n), zeros(Float32, n, n)
        solve_poisson!(PoissonSolver((n, n); T = Float64, solid, wall_value = 0.0), ψ64, f)
        stats = solve_poisson!(PoissonSolver((n, n); solid, wall_value = 0.0), ψ32, f)
        @test stats.converged
        @test maximum(abs, ψ32 .- ψ64) / maximum(abs, ψ64) < 1e-5
    end

    @testset "constructors from Simulation and ScalarField" begin
        n = 20
        sim = Simulation(D2Q9(), (6, n); collision = TRT(ν = 0.1), T = Float64, solid = plates(n))
        a = PoissonSolver(sim; wall_value = 0.0)
        b = PoissonSolver(ScalarField(sim; κ = 0.1); wall_value = 0.0)
        c = PoissonSolver((6, n); T = Float64, solid = plates(n), wall_value = 0.0)
        @test a.flags === sim.flags
        @test issolid(a) == issolid(sim) == issolid(b)
        ψs = [zeros(6, n) for _ in 1:3]
        foreach((s, ψ) -> solve_poisson!(s, ψ, 1e-3), (a, b, c), ψs)
        @test ψs[1] == ψs[2] == ψs[3]
        @test eltype(a) == Float64 && size(a) == (6, n)
        @test occursin("PoissonSolver(6×20", sprint(show, a))

        ## the wall distances of a Simulation built with a shape are those of the shape
        N, R = 36, 15
        shape = !Sphere((N / 2 + 0.3, N / 2 - 0.2), R)
        sim = Simulation(D2Q9(), (N, N); collision = TRT(ν = 0.1), T = Float64, shape)
        s1 = PoissonSolver(sim; wall_value = 0.0)
        s2 = PoissonSolver((N, N); T = Float64, shape, wall_value = 0.0)
        @test s1.dist !== nothing
        @test PoissonSolver(sim; wall_value = 0.0, interpolated = false).dist === nothing
        ψ1, ψ2 = zeros(N, N), zeros(N, N)
        solve_poisson!(s1, ψ1, 1e-3)
        solve_poisson!(s2, ψ2, 1e-3)
        @test ψ1 ≈ ψ2 rtol = 1e-12
        E1, E2 = zeros(N, N, 2), zeros(N, N, 2)
        @test electric_field!(E1, s1, ψ1) ≈ electric_field!(E2, s2, ψ2) rtol = 1e-12

        dsim = DistributedSimulation(D2Q9(), (8, 8); comm = LocalExchange(), halo = :all,
                                     collision = TRT(ν = 0.1))
        @test_throws ArgumentError PoissonSolver(dsim)
    end

    @testset "changing the boundary conditions" begin
        n = 18
        solver = PoissonSolver((2, n); T = Float64, solid = plates(n), wall_value = 0.0)
        set_wall_value!(solver, (i, j) -> j == n ? 1.0 : nothing)
        ## the bottom wall lost its fixed value and became a zero-flux wall: ψ = 1 everywhere
        ψ = zeros(2, n)
        solve_poisson!(solver, ψ, 0.0)
        @test all(≈(1), ψ[:, 2:n])
        @test solver.nfloating == 0
        set_wall_value!(solver, (i, j) -> j == 1 ? 0.0 : 1.0)
        ref = PoissonSolver((2, n); T = Float64, solid = plates(n), wall_value = (i, j) -> j == 1 ? 0.0 : 1.0)
        ψ1, ψ2 = zeros(2, n), zeros(2, n)
        solve_poisson!(solver, ψ1, 1e-3)
        solve_poisson!(ref, ψ2, 1e-3)
        @test ψ1 == ψ2
        ## only fluxes left: singular
        set_wall_flux!(solver, 1e-3)
        @test solver.nfloating == 2 * (n - 2)
        @test isnan(solver.spec_value[1, 1])
        ## `nothing` takes every flux (or value) away
        set_wall_flux!(solver, nothing)
        @test all(isnan, solver.spec_flux) && all(isnan, solver.spec_value)
        set_wall_value!(solver, 0.5)
        set_wall_value!(solver, nothing)
        @test all(isnan, solver.spec_value)
        ## setting the same conditions again gives the same operator (ε as stored)
        s32 = PoissonSolver((2, n); ε = 0.3, solid = plates(n), wall_flux = (i, j) -> j == 1 ? 1e-3 : nothing,
                            wall_value = (i, j) -> j == n ? 0.0 : nothing)
        b0 = copy(s32.bwall)
        set_wall_flux!(s32, (i, j) -> j == 1 ? 1e-3 : nothing)
        @test s32.bwall == b0
    end

    @testset "shape walls with a flux use the faces of the staircase" begin
        ## wall distances only change fixed values: with fluxes alone, a solver with the shape and one
        ## with the same solid nodes give the same potential and field
        N, R = 30, 11
        shape = !Sphere((N / 2 + 0.3, N / 2 - 0.2), R)
        a = PoissonSolver((N, N); T = Float64, shape, wall_flux = 1e-3)
        b = PoissonSolver((N, N); T = Float64, solid = issolid(a), wall_flux = 1e-3)
        @test a.dist !== nothing && b.dist === nothing
        f = [1e-4 * sin(0.3i) for i in 1:N, j in 1:N]
        ψa, ψb = zeros(N, N), zeros(N, N)
        solve_poisson!(a, ψa, f)
        solve_poisson!(b, ψb, f)
        @test ψa ≈ ψb rtol = 1e-12
        Ea, Eb = zeros(N, N, 2), zeros(N, N, 2)
        @test electric_field!(Ea, a, ψa) ≈ electric_field!(Eb, b, ψb) rtol = 1e-10
    end

    @testset "argument checks" begin
        @test_throws ArgumentError PoissonSolver((4, 4); ε = 0)
        @test_throws ArgumentError PoissonSolver((4, 4); ε = -1)
        @test_throws ArgumentError PoissonSolver((4, 4, 4, 4))
        @test_throws ArgumentError PoissonSolver((4, 4); solid = falses(3, 3))
        @test_throws ArgumentError PoissonSolver((4, 6); solid = plates(6), wall_value = 0.0, wall_flux = 1.0)
        @test_throws ArgumentError PoissonSolver((4, 4); grid = Grid((4, 4)))
        @test_throws ArgumentError PoissonSolver((8,); shape = Sphere((4.0,), 2.0))
        s = PoissonSolver((4, 6); solid = plates(6), wall_value = 0.0)
        @test_throws ArgumentError solve_poisson!(s, zeros(Float32, 4, 5), 0.0)
        @test_throws ArgumentError solve_poisson!(s, zeros(Float32, 4, 6), zeros(4, 5))
        @test_throws ArgumentError solve_poisson!(s, zeros(Float32, 4, 6), 0.0; tol = -1)
        @test_throws ArgumentError solve_poisson!(s, zeros(Float32, 4, 6), 0.0; tol = 0)
        @test_throws ArgumentError solve_poisson!(s, zeros(Float32, 4, 6), Inf)
        @test_throws ArgumentError electric_field!(zeros(4, 6, 3), s, zeros(4, 6))
        ## a wall_value given only on fluid nodes is most likely a mistake
        @test_logs (:warn, r"wall_value gives no solid node") PoissonSolver((4, 4); wall_value = (i, j) -> 1.0)
        ## maxiter reached: not converged, no error
        s = PoissonSolver((34, 34); T = Float64, solid = (i, j) -> j in (1, 34), wall_value = 0.0)
        stats = solve_poisson!(s, zeros(34, 34), [sin(0.2i) for i in 1:34, j in 1:34]; maxiter = 2)
        @test !stats.converged && stats.iterations == 2
    end
end
