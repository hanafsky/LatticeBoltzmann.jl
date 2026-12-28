# Turbulent Prandtl number of ThermalFlow (Pr_t): the temperature diffuses with κ + ν_t / Pr_t (issue #191).
# The measurements are in scripts/78_node_diffusivity.jl.
using LatticeBoltzmann, Test

@testset "turbulent Prandtl number" begin
    ## A channel of width H heated from below, driven by the upper wall (U) or by a force
    function sheared(; H = 12, U = 0.0, force = (0, 0), C = 2.0, κ = 0.01, Pr_t = 0.85, streaming = TwoGrid(), Λ = 1 / 4,
                     Model = Smagorinsky, n = 30_000)
        N = H + 2
        sim = Simulation(D2Q9(), (4, N); T = Float64, collision = Model(TRT(ν = 0.02); C), force, streaming,
                         solid = (i, j) -> j == 1 || j == N,
                         wall_velocity = iszero(U) ? nothing : (i, j) -> j == N ? (U, 0) : (0, 0))
        tf = ThermalFlow(sim; κ, Pr_t, Λ, boundaries = (((i, j) -> j == 1) => WallTemperature(1.0),
                                                        ((i, j) -> j == N) => WallTemperature(0.0)))
        return step!(tf, n)
    end
    bottom(i, j) = j == 1

    @testset "Couette flow: uniform ν_t = C² U / H" begin
        H, U, C, κ, Pr_t = 12, 0.05, 2.0, 0.01, 0.85
        tf = sheared(; H, U, C, κ, Pr_t)
        κe = κ + C^2 * U / H / Pr_t                       # about 3 κ
        @test all(x -> isapprox(x, κe; rtol = 2e-3), diffusivity(tf.field)[:, 2:H+1])
        ## conduction with κe, measured in units of the molecular κ
        @test nusselt(tf, bottom; L = H, ΔT = 1) ≈ κe / κ rtol = 2e-3
        @test temperature(tf)[2, 2:H+1] ≈ [1 - (j - 0.5) / H for j in 1:H] rtol = 1e-3
        ## WALE has no eddy viscosity in a pure shear flow
        w = sheared(; H, U, κ, Pr_t, Model = WALE)
        @test nusselt(w, bottom; L = H, ΔT = 1) ≈ 1 rtol = 1e-6
    end

    @testset "channel flow: ν_t varies across the channel" begin
        H, κ, Pr_t = 12, 0.01, 0.85
        tf = sheared(; H, κ, Pr_t, force = (4e-5, 0))
        κe = diffusivity(tf.field)[2, 2:H+1]
        @test κe ≈ κ .+ eddy_viscosity(tf.flow)[2, 2:H+1] ./ Pr_t rtol = 1e-10     # steady: any time level
        @test maximum(κe) > 1.5 * minimum(κe)
        @test nusselt(tf, bottom; L = H, ΔT = 1) ≈ H / sum(inv, κe) / κ rtol = 1e-8
        e = sheared(; H, κ, Pr_t, force = (4e-5, 0), streaming = EsotericPull())
        @test temperature(e) ≈ temperature(tf) rtol = 1e-12
    end

    ## A decaying vortical flow through each treatment of the step (each case combines several options)
    k = 2π / 16
    vortices(i, j) = (0.03 + 0.03 * sin(k * i) * cos(k * j), -0.03 * cos(k * i) * sin(k * j))
    floor_wall(i, j) = j == 1
    open_ends = (; solid = (i, j) -> j == 1 || j == 16, velocity_bc = (i, j) -> i == 1 && 1 < j < 16 ? (0.03, 0.0) : nothing,
                 density_bc = (i, j) -> i == 16 && 1 < j < 16 ? 1.0 : nothing)
    shape = LatticeBoltzmann.Sphere((8.3, 8.6), 3.2)
    sponge(i, j) = i > 12 ? 3 : 1
    both, twogrid = (TwoGrid(), EsotericPull()), (TwoGrid(),)
    cases = (("walls at rest, force per node", Smagorinsky, both,
              (; solid = floor_wall, force = (i, j) -> (1e-5 * sin(k * j), 1e-5))),
             ("moving wall, 16-bit storage", Smagorinsky, both,
              (; solid = floor_wall, wall_velocity = (i, j) -> (0.02, 0.0), storage = FP16C, T = Float32)),
             ("open boundaries", Smagorinsky, both, open_ends),
             ("interpolated walls, extrapolated outflow", Smagorinsky, twogrid,
              (; open_ends..., shape, wall_interpolation = CentralInterpolation(), outflow = ExtrapolatedOutflow())),
             ("interpolated walls, sponge, porosity", Smagorinsky, twogrid,
              (; shape, sponge, brinkman = (i, j) -> i > 12 ? 0.2 : 0.0)),
             ("openings", Smagorinsky, twogrid,
              (; shape = HalfSpace((1.8, 0.0), (1.0, 0.0)), openings = (x -> x[1] < 8) => VelocityOpening((0.01, 0.0)))),
             ("open boundaries, sponge", WALE, both, (; open_ends..., sponge)))

    ## `eddy_viscosity(sim)`, computed on the host, is the ν_t of the next collision
    @testset "κ + ν_t / Pr_t of the collision of the same step: $name $Model $(nameof(typeof(streaming)))" for
        (name, Model, streamings, kw) in cases, streaming in streamings

        sim = Simulation(D2Q9(), (16, 16); T = Float64, collision = Model(TRT(ν = 0.01); C = 0.5), velocity = vortices,
                         streaming, kw...)
        T = eltype(sim)
        κ, Pr_t = T(0.02), T(0.7)
        tf = ThermalFlow(sim; κ, Pr_t, initial = (i, j) -> sin(k * i))
        fluid = .!issolid(sim)
        for n in (4, 1, 1)                                # both parities of the step
            step!(tf, n)
            νt = eddy_viscosity(sim)                      # before the step
            step!(tf)
            κe = diffusivity(tf.field)
            @test κe[fluid] ≈ (κ .+ νt ./ Pr_t)[fluid] rtol = 4eps(T)
            @test all(iszero, κe[.!fluid])
            @test maximum(νt) > 1e-4
        end
    end

    @testset "with buoyancy, in 3D, EsotericPull and TwoGrid agree" begin
        n = 10
        runs = map((TwoGrid(), EsotericPull())) do streaming
            sim = Simulation(D3Q19(), (n, n, n); T = Float64, collision = Smagorinsky(TRT(ν = 0.01); C = 0.5), streaming,
                             solid = (i, j, l) -> l == 1 || l == n, force = zeros(n, n, n, 3),
                             velocity = (i, j, l) -> (0.03 * sin(2π * j / n), 0.03 * sin(2π * i / n), 0.0))
            tf = ThermalFlow(sim; κ = 0.01, Pr_t = 0.85, gravity = (0, 0, -1e-3), T_ref = 0.5,
                             initial = (i, j, l) -> 0.5 + 0.3 * sin(2π * i / n),
                             boundaries = (((i, j, l) -> l == 1) => WallTemperature(1.0),
                                           ((i, j, l) -> l == n) => WallTemperature(0.0)))
            step!(tf, 101)                                # an odd number of steps
        end
        @test temperature(runs[1]) ≈ temperature(runs[2]) rtol = 1e-11
        @test diffusivity(runs[1].field) ≈ diffusivity(runs[2].field) rtol = 1e-9
        ## the force of the step is the buoyancy written just before
        tf = runs[1]
        LatticeBoltzmann._update_buoyancy!(tf)
        νt = eddy_viscosity(tf.flow)
        step!(tf)
        @test diffusivity(tf.field)[:, :, 2:n-1] ≈ (0.01 .+ νt ./ 0.85)[:, :, 2:n-1] rtol = 1e-14
        @test maximum(νt) > 1e-4
    end

    ## At the open nodes ν_t comes from the reconstruction with the buoyancy of the step (and, for some outflow treatments, the
    ## buoyancy of the last step)
    @testset "with buoyancy and open boundaries: $(nameof(typeof(outflow))) $(nameof(typeof(streaming)))" for
        (outflow, streaming) in ((RegularizedOutflow(), TwoGrid()), (RegularizedOutflow(), EsotericPull()),
                                 (AveragedOutflow(), TwoGrid()), (ExtrapolatedOutflow(), TwoGrid()),
                                 (AbsorbingOutflow(), TwoGrid()))

        nx, ny = 20, 12
        wall(i, j) = j == 1 || j == ny
        inlet(i, j) = i == 1 && !wall(i, j)
        outlet(i, j) = i == nx && !wall(i, j)
        sim = Simulation(D2Q9(), (nx, ny); T = Float64, collision = Smagorinsky(TRT(ν = 0.01); C = 0.5), streaming, outflow,
                         solid = wall, force = zeros(nx, ny, 2), velocity_bc = (i, j) -> inlet(i, j) ? (0.03, 0.0) : nothing,
                         density_bc = (i, j) -> outlet(i, j) ? 1.0 : nothing)
        tf = ThermalFlow(sim; κ = 0.01, Pr_t = 0.85, gravity = (-5e-4, -1e-3), T_ref = 0.0,
                         boundaries = (((i, j) -> j == 1) => WallTemperature(1.0), inlet => InletTemperature(0.0),
                                       outlet => OutletZeroGradient()))
        fluid = .!issolid(sim)
        for n in (40, 1, 1)                               # both parities of the step
            step!(tf, n)
            LatticeBoltzmann._update_buoyancy!(tf)        # the force of the next step, as `step!(tf)` writes it
            νt = eddy_viscosity(sim)
            step!(tf)
            @test diffusivity(tf.field)[fluid] ≈ (0.01 .+ νt ./ 0.85)[fluid] rtol = 1e-13
            @test maximum(νt[nx, 2:ny-1]) > 1e-4
        end
    end

    @testset "opt-in, display and argument checks" begin
        make(collision = Smagorinsky(TRT(ν = 0.02)); kw...) =
            ThermalFlow(Simulation(D2Q9(), (8, 8); T = Float64, collision, velocity = (i, j) -> (0.05 * sin(2π * j / 8), 0.0));
                        κ = 0.05, initial = (i, j) -> sin(2π * j / 8), kw...)
        ## without Pr_t a turbulence model leaves κ alone; a huge Pr_t gives the same temperature
        plain, huge = step!(make(), 50), step!(make(; Pr_t = 1e15), 50)
        @test diffusivity(plain.field) ≈ 0.05
        @test temperature(plain) ≈ temperature(huge) rtol = 1e-12
        @test !occursin("Pr_t", sprint(show, plain))
        @test occursin("κ = 0.05, Pr_t = 0.9", sprint(show, make(; Pr_t = 0.9)))
        @test_throws r"Pr_t needs a turbulence model" make(TRT(ν = 0.02); Pr_t = 0.85)
        for bad in (0, -1, NaN, Inf)
            @test_throws r"Pr_t must be positive and finite" make(; Pr_t = bad)
        end
        @test_throws r"κ must be a positive finite" make(; Pr_t = 0.85, κ = -1)
        ## the molecular κ alone must be representable, also where ν_t makes up for it at the start
        sim32 = Simulation(D2Q9(), (8, 8); collision = Smagorinsky(TRT(ν = 0.02)), velocity = (i, j) -> (0.05 * sin(2π * j / 8), 0.0))
        for tiny in (1e-50, 1e-9)
            @test_throws r"cannot be represented in precision Float32" ThermalFlow(sim32; κ = tiny, Pr_t = 0.85)
        end
        ## Pr_t also goes through the constructor in physical units
        uc = UnitConverter(D2Q9(); L = 0.01, U = 0.005, ν = 1.5e-5, ρ = 1.2, N = 8, τ = 1.0)
        si = ThermalFlow(make().flow, uc; κ = 2.1e-5, initial = 20.0, Pr_t = 0.85)
        @test si.eddy.κ ≈ scalar_parameters(uc, 2.1e-5; lattice = D2Q5()).κ
        @test si.eddy.Pr_t == 0.85
        sim = make().flow
        @test_throws r"Pr_t can only be given when ThermalFlow builds the field" ThermalFlow(sim, ScalarField(sim; κ = 0.1); Pr_t = 1)
    end
end
