# Fields for plotting without a plotting package (src/visualization.jl): vorticity and Q-criterion
# of a simulation, fields by name with the solid nodes masked, node coordinates.
using LatticeBoltzmann, Test
using LatticeBoltzmann: node_coordinates, default_field

@testset "fields for plotting" begin
    @testset "vorticity and Q of linear velocity fields, 2D" begin
        ## solid-body rotation u = Ω(-y, x): ω = 2Ω and Q = Ω² everywhere, also at the edges (the
        ## one-sided differences of a linear field are exact)
        Ω = 1e-3
        sim = Simulation(D2Q9(), (12, 10); collision = BGK(ν = 0.1), T = Float64,
                         velocity = (i, j) -> (-Ω * j, Ω * i))
        @test vorticity(sim) ≈ fill(2Ω, 12, 10)
        @test q_criterion(sim) ≈ fill(Ω^2, 12, 10)
        ## simple shear u = (γ y, 0): ω = -γ, Q = 0
        γ = 2e-3
        sim = Simulation(D2Q9(), (8, 9); collision = BGK(ν = 0.1), T = Float64,
                         velocity = (i, j) -> (γ * j, 0.0))
        @test vorticity(sim) ≈ fill(-γ, 8, 9)
        @test maximum(abs, q_criterion(sim)) < 1e-15
    end

    @testset "vorticity and Q of linear velocity fields, 3D" begin
        Ω = 1e-3
        sim = Simulation(D3Q19(), (6, 7, 5); collision = BGK(ν = 0.1), T = Float64,
                         velocity = (i, j, k) -> (-Ω * j, Ω * i, 0.0))
        ω = vorticity(sim)
        @test size(ω) == (6, 7, 5, 3)
        @test maximum(abs, ω[:, :, :, 1:2]) < 1e-15
        @test ω[:, :, :, 3] ≈ fill(2Ω, 6, 7, 5)
        @test q_criterion(sim) ≈ fill(Ω^2, 6, 7, 5)
        ## rotation about x: u = Ω(0, -z, y)
        sim = Simulation(D3Q19(), (5, 5, 5); collision = BGK(ν = 0.1), T = Float64,
                         velocity = (i, j, k) -> (0.0, -Ω * k, Ω * j))
        @test vorticity(sim)[:, :, :, 1] ≈ fill(2Ω, 5, 5, 5)
    end

    @testset "derivatives next to walls are one-sided" begin
        ## u_x = y (H - y) between walls at j = 1 and j = n: at the first fluid node the difference
        ## skips the solid node (whose velocity is the wall velocity, half a cell behind the wall)
        n = 10
        prof(j) = j in (1, n) ? 0.0 : 1e-4 * (j - 1.5) * (n - 1.5 - j)
        sim = Simulation(D2Q9(), (4, n); collision = BGK(ν = 0.1), T = Float64,
                         solid = (i, j) -> j == 1 || j == n, velocity = (i, j) -> (prof(j), 0.0))
        ω = vorticity(sim)
        @test ω[2, 2] ≈ -(prof(3) - prof(2))
        @test ω[2, 4] ≈ -(prof(5) - prof(3)) / 2
        @test ω[2, n-1] ≈ -(prof(n - 1) - prof(n - 2))
        @test all(iszero, ω[:, 1]) && all(iszero, ω[:, n])
    end

    @testset "field_values" begin
        sim = Simulation(D2Q9(), (8, 6); collision = BGK(ν = 0.1), T = Float64,
                         solid = (i, j) -> j == 1, density = (i, j) -> 1 + 0.01i,
                         velocity = (i, j) -> (0.01, 0.02))
        solid = issolid(sim)
        @test default_field(sim) === :speed
        s = field_values(sim)
        @test size(s) == (8, 6) && eltype(s) == Float64
        @test all(isnan, s[solid])
        @test s[.!solid] ≈ fill(sqrt(0.01^2 + 0.02^2), count(!, solid))
        @test field_values(sim, :ux)[.!solid] ≈ fill(0.01, count(!, solid))
        @test field_values(sim, :uy)[.!solid] ≈ fill(0.02, count(!, solid))
        @test field_values(sim, :density)[.!solid] ≈ density(sim)[.!solid]
        @test field_values(sim, :pressure)[.!solid] ≈ (density(sim)[.!solid] .- 1) ./ 3
        @test field_values(sim, :vorticity; solid = nothing) == vorticity(sim)
        @test field_values(sim, :q_criterion; solid = 0)[solid] == zeros(count(solid))
        @test_throws ArgumentError field_values(sim, :uz)
        @test_throws r"unknown field :foo.*:speed" field_values(sim, :foo)

        ## 3D: :uz, and the magnitude of the vorticity
        sim3 = Simulation(D3Q19(), (5, 5, 5); collision = BGK(ν = 0.1), T = Float64,
                          velocity = (i, j, k) -> (-1e-3 * j, 1e-3 * i, 0.0))
        @test maximum(abs, field_values(sim3, :uz)) < 1e-12
        @test field_values(sim3, :vorticity) ≈ fill(2e-3, 5, 5, 5)

        ## a scalar field and a phase field
        field = ScalarField(sim; κ = 0.1, initial = (i, j) -> i)
        @test default_field(field) === :scalar
        @test field_values(field)[.!solid] ≈ scalar(field)[.!solid]
        @test all(isnan, field_values(field)[solid])
        @test_throws ArgumentError field_values(field, :speed)
        phase = PhaseField(sim; mobility = 0.1, width = 4, initial = (i, j) -> i < 4 ? 1.0 : 0.0)
        @test default_field(phase) === :phase
        @test field_values(phase)[.!solid] ≈ scalar(phase)[.!solid]
    end

    @testset "node coordinates" begin
        x, y = node_coordinates(Grid((4, 3); origin = (1.0, -1.0), spacing = 0.5))
        @test x ≈ [1.25, 1.75, 2.25, 2.75] && y ≈ [-0.75, -0.25, 0.25]
        @test collect(node_coordinates(Grid((3,)))[1]) ≈ [0.5, 1.5, 2.5]
    end

    @testset "plotting functions without Makie" begin
        ## no methods until the Makie extension is loaded; the error says what to load
        if Base.get_extension(LatticeBoltzmann, :LatticeBoltzmannMakieExt) === nothing
            sim = Simulation(D2Q9(), (4, 4); collision = BGK(ν = 0.1))
            err = try
                fieldplot(sim)
            catch e
                e
            end
            @test err isa MethodError
            @test occursin("using CairoMakie", sprint(showerror, err))
        end
    end
end
