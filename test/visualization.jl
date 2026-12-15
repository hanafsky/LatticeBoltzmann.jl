# What the Makie extension needs beyond `field2d`, without a plotting package (src/visualization.jl):
# the Q-criterion, whole 3D fields for volumes and isosurfaces, and the hint when Makie is missing.
using LatticeBoltzmann, Test
using LatticeBoltzmann: _field3d

@testset "Q-criterion and 3D fields" begin
    @testset "Q of linear velocity fields" begin
        nx, ny = 12, 10
        inner(A) = A[2:end-1, 2:end-1, (ndims(A) == 3 ? (2:size(A, 3)-1,) : ())...]
        ## periodic edges: the differences wrap around, so only the interior sees the linear field.
        ## Solid-body rotation u = Ω(-y, x): Q = Ω²; simple shear u = (γ y, 0): Q = 0;
        ## pure strain u = γ(x, -y): Q = -γ²
        Ω, γ = 1e-3, 2e-3
        flow(u) = Simulation(D2Q9(), (nx, ny); collision = BGK(ν = 0.1), T = Float64, velocity = u)
        Q = q_criterion(flow((i, j) -> (-Ω * j, Ω * i)))
        @test Q isa Matrix{Float64} && size(Q) == (nx, ny)
        @test inner(Q) ≈ fill(Ω^2, nx - 2, ny - 2)
        @test maximum(abs, inner(q_criterion(flow((i, j) -> (γ * j, 0.0))))) < 1e-15
        @test inner(q_criterion(flow((i, j) -> (γ * i, -γ * j)))) ≈ fill(-γ^2, nx - 2, ny - 2)

        ## open boundaries on the end faces of the first axis cut its periodic connection: one-sided
        ## differences there, exact for a linear field. u = (γ x, 0): Q = -γ²/2 on every node
        sim = Simulation(D2Q9(), (nx, ny); collision = BGK(ν = 0.1), T = Float64,
                         velocity = (i, j) -> (γ * i, 0.0), density_bc = (i, j) -> i in (1, nx) ? 1.0 : nothing)
        @test q_criterion(sim) ≈ fill(-γ^2 / 2, nx, ny)

        ## 3D: rotation about x, u = Ω(0, -z, y): Q = Ω², |∇ × u| = 2Ω
        n = (6, 7, 8)
        sim3 = Simulation(D3Q19(), n; collision = BGK(ν = 0.1), T = Float64,
                          velocity = (i, j, k) -> (0.0, -Ω * k, Ω * j))
        @test inner(q_criterion(sim3)) ≈ fill(Ω^2, n .- 2)
        @test inner(_field3d(sim3, :vorticity)) ≈ fill(2Ω, n .- 2)
        @test _field3d(sim3, :q_criterion) == q_criterion(sim3)
        ## the vorticity of field2d on a slice is the component normal to it
        @test inner(field2d(sim3, :vorticity; slice = 1 => 3).values) ≈ fill(2Ω, n[2] - 2, n[3] - 2)
        sim3 = Simulation(D3Q19(), n; collision = BGK(ν = 0.1), T = Float64,
                          velocity = (i, j, k) -> (γ * i, 0.0, 0.0),
                          density_bc = (i, j, k) -> i in (1, n[1]) ? 1.0 : nothing)
        @test q_criterion(sim3) ≈ fill(-γ^2 / 2, n)
    end

    @testset "whole 3D fields" begin
        sph = Sphere((4.0, 4.0, 3.0), 1.5)
        sim = Simulation(D3Q19(), (8, 8, 6); collision = BGK(ν = 0.1), shape = sph, grid = Grid((8, 8, 6)),
                         force = (1e-5, 0, 0))
        step!(sim, 5)
        solid = issolid(sim)
        @test any(solid)
        for name in (:speed, :ux, :uy, :uz, :density, :pressure)
            V = _field3d(sim, name)
            @test V isa Array{Float64,3} && size(V) == (8, 8, 6)
            @test all(iszero, V[solid])
            ## the same values as the planes of field2d
            @test isequal(field2d(sim, name; slice = 3 => 3).values, ifelse.(solid[:, :, 3], NaN, V[:, :, 3]))
        end
        @test all(isnan, _field3d(sim, :speed; solid = NaN)[solid])
        @test_throws r"unknown field :foo" _field3d(sim, :foo)
        field = ScalarField(sim; κ = 0.1, initial = (i, j, k) -> i)
        @test _field3d(field, :scalar)[.!solid] ≈ scalar(field)[.!solid]
        @test_throws r"unknown field :q_criterion" _field3d(field, :q_criterion)
        sim2 = Simulation(D2Q9(), (6, 4); collision = BGK(ν = 0.1))
        @test_throws r"needs a 3D source" _field3d(sim2, :speed)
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
        ## the hint leaves other method errors alone, also those of callable objects that `==` cannot
        ## compare (`missing == f` is `missing`)
        io = IOBuffer()
        @test LatticeBoltzmann._makie_hint(io, MethodError(missing, (3,)), Any[Int], Any[]) === nothing
        @test LatticeBoltzmann._makie_hint(io, MethodError(sin, ("a",)), Any[String], Any[]) === nothing
        @test isempty(take!(io))
    end
end
