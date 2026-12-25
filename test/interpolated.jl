# Interpolated bounce-back (linear Bouzidi) and the force on a body (momentum exchange method).
using LatticeBoltzmann, Test
using LatticeBoltzmann: pull_interpolated, SVector, CentralDistances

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

    @testset "central interpolation: formula" begin
        lat = D2Q9()
        c = velocities(lat)
        q = findfirst(==(SVector(1, 0)), c)
        o = opposite(q)
        flags = zeros(UInt8, 4, 3)
        flags[1, :] .= 0x01
        flags[4, :] .= 0x01
        f = rand(4, 3, 9)
        qw = fill(0.5, 4, 3, 9)
        I = CartesianIndex(2, 2)
        at(d) = (qw[I, q] = d; pull_interpolated(f, flags, CentralDistances(qw), lat, I)[q])
        @test at(0.5) ≈ f[2, 2, o]
        @test at(0.25) ≈ f[2, 2, o] + (f[3, 2, o] - f[2, 2, q]) / 3
        @test at(1.0) ≈ f[2, 2, o] - (f[3, 2, o] - f[2, 2, q]) / 3
        flags[3, :] .= 0x01
        @test at(0.25) ≈ f[2, 2, o]
        flags[3, :] .= 0x00
        @test pull_interpolated(f, flags, CentralDistances(qw), lat, CartesianIndex(3, 2))[q] == f[2, 2, q]
    end

    ## Slow flow through a square array of cylinders. Returns the permeability `ν U / g` and the simulation
    function cylinder_array(ν, wall_interpolation; L = 16, a = 4.3)
        g = 1e-5 * ν^2
        sim = Simulation(D2Q9(), (L, L); collision = TRT(ν = ν), T = Float64, force = (g, 0.0),
                         shape = Sphere((L / 2 + 0.3, L / 2 + 0.2), a), wall_interpolation)
        step!(sim, round(Int, 3L^2 / ν))
        return ν * sum(view(velocity(sim), :, :, 1)) / L^2 / g, sim, g
    end

    @testset "central interpolation: permeability independent of the viscosity" begin
        k = [cylinder_array(ν, CentralInterpolation())[1] for ν in (0.05, 1 / 6, 0.5)]
        @test maximum(k) / minimum(k) - 1 < 1e-5
        b = [cylinder_array(ν, BouzidiInterpolation())[1] for ν in (0.05, 0.5)]
        @test b[2] / b[1] - 1 > 0.02
        ## Both approach the same value (measured: within 0.2 and 0.9 % of the grid with L = 48)
        fine = cylinder_array(1 / 6, CentralInterpolation(); L = 48, a = 12.9)[1] / 9
        central, bouzidi = (cylinder_array(1 / 6, w; L = 32, a = 8.6)[1] / 4 for w in (CentralInterpolation(), BouzidiInterpolation()))
        @test abs(central / fine - 1) < 0.005
        @test 0.005 < bouzidi / fine - 1 < 0.02
    end

    @testset "central interpolation: force, turbulence model, two passes" begin
        _, sim, g = cylinder_array(1 / 6, CentralInterpolation())
        solid = issolid(sim)
        @test wall_force(sim, solid)[1] ≈ g * count(!, solid) rtol = 1e-6
        @test occursin("CentralInterpolation", sprint(show, sim))
        ## The two-pass step of the CPU gives the values of the general kernel bit for bit. (The grid is large
        ## enough for two passes.) `eddy_viscosity` and `wall_force` rebuild the incoming distributions on their own;
        ## the force must be the momentum lost over the next step
        make() = Simulation(D2Q9(), (96, 64); collision = Smagorinsky(TRT(ν = 0.01)), T = Float64,
                            shape = Sphere((30.3, 32.2), 7.4), wall_interpolation = CentralInterpolation(),
                            velocity = (i, j) -> (0.05, 0.01 * sinpi(j / 32)))
        A, B = make(), make()
        @test LatticeBoltzmann._use_two_passes(A)
        step!(A, 20)
        LatticeBoltzmann._step_one_pass!(B, Val(false), 20)
        @test A.f == B.f
        momentum(s) = (m = zero(SVector{2,Float64}); c = velocities(s.lattice); F = Array(s.f);
                       foreach(I -> s.flags[I] == 0x01 || (m += sum(F[I, q] * c[q] for q in 1:9)), CartesianIndices(s.flags)); m)
        before, force = momentum(A), wall_force(A, issolid(A))
        step!(A, 1)
        @test momentum(A) ≈ before - force atol = 1e-11
        ## In the kernel the eddy viscosity follows from the incoming distributions; compare the two on the state itself
        fl = pull_interpolated(B.f, B.flags, CentralDistances(B.qw), B.lattice, CartesianIndex(23, 32))
        ρu = LatticeBoltzmann.moments(fl, B.lattice, zero(SVector{2,Float64}))
        @test eddy_viscosity(B)[23, 32] ≈ LatticeBoltzmann.eddy_viscosity(B.collision, fl, ρu..., B.lattice, zero(SVector{2,Float64}))
    end

    @testset "central interpolation: argument checks" begin
        kw = (collision = TRT(ν = 0.1), wall_interpolation = CentralInterpolation())
        shape = Sphere((8.0, 8.0), 3.2)
        @test_throws ArgumentError Simulation(D2Q9(), (16, 16); kw...)
        @test_throws ArgumentError Simulation(D2Q9(), (16, 16); shape, interpolated = false, kw...)
        @test_throws ArgumentError Simulation(D2Q9(), (16, 16); shape, kw...,
                                              openings = (p -> p[1] < 8) => VelocityOpening((0.01, 0.0)))
        sim = Simulation(D2Q9(), (16, 16); shape, T = Float64, force = (1e-6, 0.0), kw...)
        @test_throws ArgumentError adjoint_gradient(sim, KineticEnergy(), 2)
        @test_throws ArgumentError wall_force_objective(sim, issolid(sim), 1)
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
