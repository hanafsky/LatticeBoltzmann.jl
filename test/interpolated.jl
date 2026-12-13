# Interpolated bounce-back (linear Bouzidi) and the force on a body (momentum exchange method).
using LatticeBoltzmann, Test
using LatticeBoltzmann: pull_interpolated, SVector

@testset "interpolated bounce-back and forces" begin
    ## Channel with walls at y = a and y = b. The walls are not halfway between lattice nodes
    function offset_channel(n; a, b, interpolated, ν = 0.1, umax = 0.02, kwargs...)
        H = b - a
        g = 8ν * umax / H^2
        shape = HalfSpace((0.0, a), (0.0, 1.0)) ∪ HalfSpace((0.0, b), (0.0, -1.0))
        sim = Simulation(D2Q9(), (4, n); collision = TRT(ν = ν), T = Float64, force = (g, 0.0),
                         shape, interpolated, kwargs...)
        step!(sim, round(Int, 6 * H^2 / ν))
        u = velocity(sim)
        fluid = .!issolid(sim)
        exact = [g / 2ν * (j - 0.5 - a) * (b - (j - 0.5)) for j in 1:n]
        return maximum(abs(u[2, j, 1] - exact[j]) for j in 1:n if fluid[2, j]) / umax
    end

    @testset "walls not aligned with the lattice" begin
        ## Double only the channel width, keeping the wall position relative to the nodes
        e_half = offset_channel(11; a = 1.3, b = 9.3, interpolated = false)
        e8 = offset_channel(11; a = 1.3, b = 9.3, interpolated = true)
        e16 = offset_channel(19; a = 1.3, b = 17.3, interpolated = true)
        ## halfway misplaces the wall by up to half a lattice spacing. Interpolation is much more accurate and
        ## converges at second order
        @test e_half > 2e-2
        @test e8 < e_half / 5
        @test 3 < e8 / e16 < 5.5
    end

    @testset "interpolation formula" begin
        ## Test the single-node function directly. Along x: solid(1) - fluid(2) - fluid(3) - solid(4)
        lat = D2Q9()
        c = velocities(lat)
        q = findfirst(==(SVector(1, 0)), c)      # Incoming direction (+x). Upstream is the solid on the left
        o = opposite(q)
        flags = zeros(UInt8, 4, 3)
        flags[1, :] .= 0x01
        flags[4, :] .= 0x01
        f = rand(4, 3, 9)
        qw = fill(0.5, 4, 3, 9)
        I = CartesianIndex(2, 2)
        at(d) = (qw[I, q] = d; pull_interpolated(f, flags, qw, lat, I)[q])
        @test at(0.5) ≈ f[2, 2, o]
        @test at(0.25) ≈ 0.5 * f[2, 2, o] + 0.5 * f[3, 2, o]
        @test at(0.75) ≈ (f[2, 2, o] + 0.5 * f[2, 2, q]) / 1.5
        @test at(1.0) ≈ (f[2, 2, o] + f[2, 2, q]) / 2
        ## If the neighbour on the far side is also solid, use halfway even for a near wall
        flags[3, :] .= 0x01
        @test at(0.25) ≈ f[2, 2, o]
        ## A direction whose upstream node is fluid is a plain pull
        flags[3, :] .= 0x00
        @test pull_interpolated(f, flags, qw, lat, CartesianIndex(3, 2))[q] == f[2, 2, q]
    end

    @testset "same as halfway when the wall is halfway between nodes" begin
        ## Align the box faces with the cell faces: the distance to the wall is 1/2 on every link
        shape = Box((3.0, 3.0), (6.0, 7.0))
        make(interpolated) = step!(Simulation(D2Q9(), (10, 10); collision = BGK(ν = 0.1), T = Float64,
                                              force = (1e-5, 0.0), shape, interpolated), 200)
        a, b = make(false), make(true)
        @test !isempty(b.qw) && isempty(a.qw)
        @test all(≈(0.5; atol = 1e-12), b.qw)
        @test velocity(b) ≈ velocity(a) rtol = 1e-9
        @test wall_force(b, issolid(b)) ≈ wall_force(a, issolid(a)) rtol = 1e-9
    end

    @testset "force balances the body force $(nameof(typeof(lat)))" for lat in (D2Q9(), D3Q19())
        ## Cylinder/sphere in a periodic domain. At steady state the force on the body equals the total body
        ## force on the fluid
        D = spacedim(lat)
        L, R, ν = D == 2 ? 24 : 12, D == 2 ? 3.4 : 2.6, 0.1
        g = 1e-6
        dims = ntuple(_ -> L, D)
        shape = Sphere(ntuple(d -> L / 2 + 0.1d, D), R)
        for interpolated in (false, true)
            sim = Simulation(lat, dims; collision = TRT(ν = ν), T = Float64,
                             force = ntuple(d -> d == 1 ? g : 0.0, D), shape, interpolated)
            step!(sim, round(Int, 3 * L^2 / ν))
            F = wall_force(sim, issolid(sim))
            total = g * count(!, issolid(sim))
            ## halfway conserves mass exactly, so the balance is exact. Interpolation is slightly off
            @test F[1] ≈ total rtol = interpolated ? 1e-3 : 1e-6
            @test all(abs(F[d]) < 1e-2 * total for d in 2:D)
            ## Same when the body is selected by a function
            @test wall_force(sim, (I...) -> true) ≈ F
            @test iszero(wall_force(sim, (I...) -> false))
            @test_throws ArgumentError wall_force(sim, trues(2, 2))
        end
    end

    @testset "force per body" begin
        ## Two cylinders of different size. Their forces sum to the total, and the larger one feels more force
        a, b = Sphere((8.2, 12.3), 3.0), Sphere((24.4, 20.1), 1.6)
        sim = Simulation(D2Q9(), (32, 32); collision = TRT(ν = 0.1), T = Float64,
                         force = (1e-6, 0.0), shape = a ∪ b)
        step!(sim, 20_000)
        g = Grid((32, 32))
        Fa, Fb = wall_force(sim, solid_mask(a, g)), wall_force(sim, solid_mask(b, g))
        @test Fa + Fb ≈ wall_force(sim, issolid(sim))
        @test Fa[1] > 1.5 * Fb[1] > 0
        @test (Fa + Fb)[1] ≈ 1e-6 * count(!, issolid(sim)) rtol = 1e-3
    end

    @testset "overlap of shape and solid" begin
        ## A sphere cutting into the wall. Links into the wall reflect halfway between nodes even if the sphere
        ## surface is farther away
        wall(i, j) = j == 1
        sim = Simulation(D2Q9(), (12, 12); collision = BGK(ν = 0.1), T = Float64, solid = wall,
                         shape = Sphere((6.0, 1.0), 2.0))
        s = issolid(sim)
        @test all(s[:, 1])
        @test all(d -> 0 < d <= 1, sim.qw)
        c = velocities(D2Q9())
        for I in CartesianIndices(s), q in 2:9
            J = CartesianIndex(mod1.(Tuple(I) .- Tuple(c[q]), 12))
            !s[I] && s[J] && J[2] == 1 && @test sim.qw[I, q] <= 0.5
        end
    end

    @testset "argument checks" begin
        shape = Sphere((4.0, 4.0), 2.0)
        kw = (collision = BGK(ν = 0.1), shape)
        @test_throws ArgumentError Simulation(D2Q9(), (8, 8); streaming = EsotericPull(), kw...)
        @test_throws ArgumentError Simulation(D2Q9(), (8, 8); grid = Grid((9, 8)), kw...)
        @test_throws ArgumentError Simulation(D2Q9(), (8, 8); collision = BGK(ν = 0.1),
                                              interpolated = true)
        @test_throws ArgumentError Simulation(D2Q9(), (8, 8); collision = BGK(ν = 0.1),
                                              grid = Grid((8, 8)))
        @test_throws ArgumentError Simulation(D2Q9(), (8, 8); kw...,
            wall_velocity = (i, j) -> (0.01, 0.0))
        ## Shape of the wrong dimension, solid of the wrong size, invalid grid spacing
        @test_throws ArgumentError Simulation(D3Q19(), (8, 8, 8); kw...)
        @test_throws ArgumentError Simulation(D2Q9(), (8, 8); collision = BGK(ν = 0.1),
                                              solid = falses(8, 9))
        @test_throws ArgumentError Grid((8, 8); spacing = 0.0)
        ## Without interpolation, a shape can be used with esoteric pull and moving walls
        sim = Simulation(D2Q9(), (8, 8); streaming = EsotericPull(), interpolated = false, kw...)
        @test count(issolid(sim)) == count(solid_mask(shape, Grid((8, 8))))
        @test_throws ArgumentError wall_force(sim, issolid(sim))
        ## Single precision
        s32 = step!(Simulation(D2Q9(), (8, 8); kw...), 3)
        @test eltype(s32.qw) == Float32
        @test wall_force(s32, issolid(s32)) isa AbstractVector{Float64}
    end
end
