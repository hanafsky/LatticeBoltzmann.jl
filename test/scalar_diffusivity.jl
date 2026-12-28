# Diffusivity per node of a ScalarField (κ given as an array or a function; issue #191). The measurements are in
# scripts/77_node_diffusivity.jl.
using LatticeBoltzmann, Test

@testset "ScalarField with a diffusivity per node" begin
    ## Steady conduction along the first axis between walls at 1 and 0, halfway outside the nodes 2 and N + 1.
    ## `κ` is a function of x = (i - 3/2) / N
    function conduction(κ, N; Λ, lattice = D2Q5(), nsteps = 30 * N^2, kw...)
        dims = ntuple(d -> d == 1 ? N + 2 : 1, spacedim(lattice))
        field = ScalarField(lattice, dims; κ = (i, _...) -> κ((i - 1.5) / N), Λ, T = Float64,
                            solid = (i, _...) -> i == 1 || i == N + 2, initial = (i, _...) -> 1 - (i - 1.5) / N,
                            wall_value = (i, _...) -> i == 1 ? 1.0 : 0.0, kw...)
        return step!(field, nsteps)
    end
    inner(A, N) = vec(A)[2:N+1]

    ## The scheme is exact for the resistances 1/(2κ_i) + 1/(2κ_{i+1}) between nodes and 1/(2κ_i) at the walls, also
    ## for jumps of κ (what remains is rounding and the approach to the steady state)
    @testset "steady flux and profile of the discrete problem Λ = $Λ $(nameof(typeof(lattice)))" for
        (Λ, lattice) in ((nothing, D2Q5()), (1 / 4, D2Q5()), (3 / 16, D3Q7()))

        N = 12
        for κ in (x -> 0.1 * exp(1.5x), x -> x < 0.5 ? 0.02 : 0.4, x -> 0.05 + 0.3 * mod(7.77 * (N * x + 0.5)^2, 1))
            field = conduction(κ, N; Λ, lattice, nsteps = 100 * N^2)
            κs = inner(diffusivity(field), N)
            J = 1 / sum(inv, κs)
            φ = [1 - J * (sum(inv, κs[1:i-1]; init = 0.0) + 1 / 2κs[i]) for i in 1:N]
            @test inner(scalar(field), N) ≈ φ rtol = 1e-9
            flux = inner(boundary_flux(field), N)
            @test flux[1] ≈ J rtol = 1e-9
            @test flux[N] ≈ -J rtol = 1e-9
        end
    end

    ## κ = κ₀ exp(a x): φ = (exp(-a x) - exp(-a)) / (1 - exp(-a)), J = κ₀ a / (1 - exp(-a)) / N. The solution of
    ## κ φ'' = 0 would be a straight line, 0.18 away from it at x = 1/2
    @testset "second-order convergence to the flux form Λ = $Λ" for Λ in (nothing, 1 / 4)
        a, κ₀ = 1.5, 0.1
        errors = map((8, 16, 32)) do N
            field = conduction(x -> κ₀ * exp(a * x), N; Λ)
            x = ((1:N) .- 0.5) ./ N
            φ = @. (exp(-a * x) - exp(-a)) / (1 - exp(-a))
            J = κ₀ * a / (1 - exp(-a)) / N
            maximum(abs, inner(scalar(field), N) - φ), abs(inner(boundary_flux(field), N)[1] / J - 1)
        end
        e, j = first.(errors), last.(errors)
        @test all(e[1:2] ./ e[2:3] .> 3.6)
        @test all(3.8 .< j[1:2] ./ j[2:3] .< 4.2)
        @test e[3] < 4e-4 && j[3] < 1e-4
    end

    ## Manufactured solution with a source, a uniform velocity and κ varying in both directions (periodic)
    @testset "second-order convergence in 2D with source and velocity Λ = $Λ" for Λ in (nothing, 1 / 4)
        k = 2π
        f(x, y) = sin(k * x) * cos(k * y)
        fx(x, y) = k * cos(k * x) * cos(k * y)
        fy(x, y) = -k * sin(k * x) * sin(k * y)
        κ(x, y) = 0.1 * (1 + 0.5 * sin(k * x + 1) * sin(k * y))
        κx(x, y) = 0.05k * cos(k * x + 1) * sin(k * y)
        κy(x, y) = 0.05k * sin(k * x + 1) * cos(k * y)
        errors = map((16, 32)) do N
            h, v = 1 / N, (0.8 / N, 0.4 / N)
            S(x, y) = h * (v[1] * fx(x, y) + v[2] * fy(x, y)) -
                      h^2 * (κx(x, y) * fx(x, y) + κy(x, y) * fy(x, y) - 2k^2 * κ(x, y) * f(x, y))
            at(g) = (i, j) -> g((i - 0.5) * h, (j - 0.5) * h)
            field = ScalarField(D2Q5(), (N, N); κ = at(κ), Λ, T = Float64, source = at(S), initial = at(f), velocity = v)
            step!(field, 6 * N^2)
            e = scalar(field) - [at(f)(i, j) for i in 1:N, j in 1:N]
            maximum(abs, e .- sum(e) / N^2)
        end
        @test errors[1] / errors[2] > 3.6
        @test errors[2] < 6e-3
    end

    @testset "the same κ on every node equals the uniform field $(nameof(typeof(lat))) $T Λ = $Λ" for
        (lat, T, Λ) in ((D2Q5(), Float32, nothing), (D3Q7(), Float64, 1 / 4), (D2Q9(), Float32, 1 / 4))

        D = spacedim(lat)
        dims = ntuple(d -> d == 1 ? 16 : 10, D)
        common = (; Λ, T, reference = 1, velocity = (I...) -> ntuple(d -> d == 1 ? 0.04 : 0.0, D),
                  solid = (I...) -> I[D] == 1 || I[D] == 10, initial = (I...) -> 1 + 0.3 * sin(2π * I[1] / 16))
        conditions = (; wall_value = (I...) -> I[D] == 1 ? 1.2 : nothing, wall_flux = (I...) -> I[D] == 10 ? 1e-3 : nothing,
                      inflow = (I...) -> I[1] == 1 ? 1.1 : nothing, outflow = (I...) -> I[1] == 16)
        for extra in ((;), (; conditions..., source = (I...) -> 1e-5 * I[1], advect_deviation = true))
            a = ScalarField(lat, dims; κ = 0.07, common..., extra...)
            b = ScalarField(lat, dims; κ = fill(0.07, dims), common..., extra...)
            @test scalar(a) ≈ scalar(b) rtol = 4eps(T)
            step!(a, 200)
            step!(b, 200)
            @test maximum(abs, scalar(a) - scalar(b)) < 100eps(T)
            @test maximum(abs, boundary_flux(a) - boundary_flux(b)) < 100eps(T)
        end
    end

    @testset "input, output and conservation" begin
        dims = (12, 8)
        solid(i, j) = j == 1
        κ(i, j) = j == 1 ? error("called on a solid node") : 0.02 * i
        field = ScalarField(D2Q5(), dims; κ, solid, T = Float64, initial = (i, j) -> i < 6 ? 1.0 : 0.0, Λ = 1 / 4)
        A = [0.02 * i for i in 1:12, j in 1:8]
        A[:, 1] .= NaN                                    # ignored on solid nodes
        other = ScalarField(D2Q5(), dims; κ = A, solid, T = Float64, initial = (i, j) -> i < 6 ? 1.0 : 0.0, Λ = 1 / 4)
        @test diffusivity(field) == diffusivity(other) == [j == 1 ? 0.0 : 0.02 * i for i in 1:12, j in 1:8]
        @test diffusivity(field) isa Matrix{Float64}
        total = sum(scalar(field)[:, 2:end])
        step!(field, 500)
        step!(other, 500)
        @test scalar(field) == scalar(other)
        @test sum(scalar(field)[:, 2:end]) ≈ total rtol = 1e-12
        @test occursin("κ per node, TRT", sprint(show, field))
        @test occursin("κ = ", sprint(show, ScalarField(D2Q5(), dims; κ = 0.1)))
    end

    @testset "argument checks" begin
        make(κ; kw...) = ScalarField(D2Q5(), (8, 8); κ, kw...)
        @test_throws r"must have the size \(8, 8\)" make(fill(0.1, 8, 7))
        @test_throws r"positive finite number on every non-solid node: got 0.0 at node \(3, 1\)" make((i, j) -> i == 3 ? 0.0 : 0.1)
        for bad in (-0.1, NaN, Inf, nothing, "a")
            @test_throws r"positive finite number on every non-solid node" make((i, j) -> i == 3 ? bad : 0.1)
        end
        ## 8e-9: representable as a uniform rate, but not in the rates the kernel computes per node in Float32
        @test make(8e-9) isa ScalarField
        for tiny in (1e-9, 8e-9)
            @test_throws r"cannot be represented in precision Float32" make(fill(tiny, 8, 8))
        end
        @test_throws r"magic parameter" make(fill(0.1, 8, 8); Λ = -1)
        for bad in (nothing, "a", (0.1, 0.2))
            @test_throws r"must be a positive finite number, an array or a function" make(bad)
        end
        ## the couplings that need a single number
        species(κ) = make(κ; T = Float64, solid = (i, j) -> j == 1, wall_flux = (i, j) -> nothing, initial = 1.0)
        poisson = PoissonSolver(species(0.1); wall_value = 0.0)
        @test_throws r"NernstPlanckPoisson needs a ScalarField with a uniform" NernstPlanckPoisson(
            (species(0.1) => 1, species(fill(0.1, 8, 8)) => -1), poisson)
        @test_throws r"ButlerVolmerElectrode needs a ScalarField with a uniform" ButlerVolmerElectrode(;
            oxidized = species(fill(0.1, 8, 8)), reduced = 1.0, nodes = (i, j) -> j == 1, exchange_current = 1e-3)
        sim = Simulation(D2Q9(), (8, 8); collision = TRT(ν = 0.1))
        @test_throws r"ThermalFlow needs a uniform molecular diffusivity" ThermalFlow(sim; κ = fill(0.1, 8, 8))
        @test_throws r"ThermalFlow needs a ScalarField with a uniform" ThermalFlow(sim, ScalarField(sim; κ = fill(0.1, 8, 8)))
    end
end
