# Sponge layer (per-node viscosity), and an open-boundary channel with relaxation time close to 1/2.
using LatticeBoltzmann, Test
using LatticeBoltzmann: scale_viscosity, local_collision, with_precision, LocalViscosity,
                        open_boundary_limits, AbstractCollision

const Warn = Base.CoreLogging.Warn

# A collision operator that defines neither limits nor `viscosity`
struct NoViscosityCollision <: AbstractCollision end

# A collision operator without `scale_viscosity`
struct NoSpongeCollision <: AbstractCollision end
LatticeBoltzmann.with_precision(::Type, op::NoSpongeCollision) = op
LatticeBoltzmann.viscosity(::NoSpongeCollision) = 0.1

@testset "sponge layer" begin
    operators(ν) = (BGK(; ν), TRT(; ν), TRT(; ν, Λ = 1 / 12), Regularized(; ν), RecursiveRegularized(; ν))

    @testset "scale_viscosity $(nameof(typeof(op))) $T" for op in operators(0.02), T in (Float32, Float64)
        opT = with_precision(T, op)
        ## A factor of 1 returns the original operator itself
        @test scale_viscosity(opT, one(T)) === opT
        for s in (T(0.5), T(3), T(40))
            scaled = scale_viscosity(opT, s)
            @test typeof(scaled) === typeof(opT)
            @test isbits(scaled)
            @test viscosity(scaled) ≈ s * viscosity(opT) rtol = (T == Float32 ? 2f-5 : 1e-12)
        end
    end

    @testset "TRT keeps the magic parameter" begin
        Λ(op) = (1 / op.ωp - 1 / 2) * (1 / op.ωm - 1 / 2)
        for Λ0 in (3 / 16, 1 / 12), s in (0.5, 4.0, 30.0)
            op = TRT(ν = 0.01, Λ = Λ0)
            @test Λ(scale_viscosity(op, s)) ≈ Λ0 rtol = 1e-12
        end
    end

    @testset "sponge_layer" begin
        sp = sponge_layer(100, 20, 5)
        @test sp(1, 7) == 1
        @test sp(80, 7) == 1
        @test sp(100, 7) == 5
        @test sp(90, 7) ≈ 1 + 4 * 0.25
        @test issorted([sp(i, 1) for i in 1:100])
        ## Axis and order of the profile
        @test sponge_layer(50, 10, 3; axis = 2, power = 1)(4, 45) ≈ 2
        @test_throws ArgumentError sponge_layer(50, 0, 3)
        @test_throws ArgumentError sponge_layer(50, 10, 0)
        @test_throws ArgumentError sponge_layer(50, 10, 3; power = 0)
    end

    @testset "argument checks" begin
        make(; kwargs...) = Simulation(D2Q9(), (8, 6); collision = BGK(ν = 0.1), kwargs...)
        ## If every factor is 1, the type is the same as a plain simulation
        @test make().collision isa BGK{Float32}
        @test make(sponge = (i, j) -> 1).collision isa BGK{Float32}
        @test make(sponge = (i, j) -> nothing).collision isa BGK{Float32}
        @test make(sponge = ones(8, 6)).collision isa BGK{Float32}
        sim = make(sponge = (i, j) -> i > 6 ? 2 : nothing)
        @test sim.collision isa LocalViscosity{BGK{Float32},Matrix{Float32}}
        @test viscosity(sim.collision) ≈ 0.1f0
        @test local_collision(sim.collision, CartesianIndex(1, 1)) === BGK{Float32}(sim.collision.op.ω)
        @test viscosity(local_collision(sim.collision, CartesianIndex(7, 1))) ≈ 0.2f0
        @test occursin("BGK + sponge", sprint(show, sim))
        @test_throws ArgumentError make(sponge = ones(8, 5))
        @test_throws ArgumentError make(sponge = (i, j) -> i == 3 ? 0 : 1)
        @test_throws ArgumentError make(sponge = (i, j) -> i == 3 ? -2 : 1)
        @test_throws ArgumentError make(sponge = (i, j) -> i == 3 ? Inf : 1)
        ## Not available for an operator without `scale_viscosity`
        @test_throws ArgumentError Simulation(D2Q9(), (8, 6); collision = NoSpongeCollision(), sponge = 2)
    end

    @testset "uniform factor equals a changed viscosity $(nameof(typeof(lat))) $(nameof(typeof(op))) $(nameof(typeof(streaming)))" for
        lat in (D2Q9(), D3Q19()), op in operators(0.03), streaming in (TwoGrid(), EsotericPull())

        D = spacedim(lat)
        dims = (ntuple(_ -> 4, D - 1)..., 12)
        common = (; T = Float64, streaming, solid = (I...) -> I[end] == 1 || I[end] == 12,
                  force = ntuple(d -> d == 1 ? 1e-5 : 0, D),
                  velocity = (I...) -> ntuple(d -> d == 1 ? 1e-3 * I[end] : 0.0, D))
        scaled(ν) = op isa TRT ? TRT(; ν, Λ = (1 / op.ωp - 0.5) * (1 / op.ωm - 0.5)) : typeof(op).name.wrapper(; ν)
        a = Simulation(lat, dims; collision = op, sponge = 2.5, common...)
        b = Simulation(lat, dims; collision = scaled(2.5 * 0.03), common...)
        @test a.collision isa LocalViscosity
        ## The initial distributions (non-equilibrium part) are also the same
        @test Array(a.f) ≈ Array(b.f) rtol = 1e-12
        for n in (40, 41)
            step!(a, n)
            step!(b, n)
            @test velocity(a) ≈ velocity(b) rtol = 1e-10
            @test density(a) ≈ density(b) rtol = 1e-12
        end
    end

    ## CentralMoment and Cumulant (only available on D2Q9 and D3Q27). Only the shear relaxation rate changes
    @testset "CentralMoment / Cumulant $(Op) $T" for Op in (CentralMoment, Cumulant), T in (Float32, Float64)
        opT = with_precision(T, Op(ν = 0.02, ωb = 0.9, ωh = 1.2))
        @test scale_viscosity(opT, one(T)) === opT
        for s in (T(0.5), T(3), T(40))
            scaled = scale_viscosity(opT, s)
            @test typeof(scaled) === typeof(opT)
            @test isbits(scaled)
            @test viscosity(scaled) ≈ s * viscosity(opT) rtol = (T == Float32 ? 2f-5 : 1e-12)
            @test scaled.ωb === opT.ωb
            @test scaled.ωh === opT.ωh
        end
        ## The stability limit has not been measured, so no warning is given
        @test open_boundary_limits(opT) == (inflow = Inf, outflow = Inf)
    end

    @testset "CentralMoment / Cumulant: uniform factor $(nameof(typeof(lat))) $(Op) $(nameof(typeof(streaming)))" for
        lat in (D2Q9(), D3Q27()), Op in (CentralMoment, Cumulant), streaming in (TwoGrid(), EsotericPull())

        D = spacedim(lat)
        dims = (ntuple(_ -> 4, D - 1)..., 12)
        common = (; T = Float64, streaming, solid = (I...) -> I[end] == 1 || I[end] == 12,
                  force = ntuple(d -> d == 1 ? 1e-5 : 0, D),
                  velocity = (I...) -> ntuple(d -> d == 1 ? 1e-3 * I[end] : 0.0, D))
        make(ν; kwargs...) = Simulation(lat, dims; collision = Op(; ν, ωb = 0.9, ωh = 1.2), common..., kwargs...)
        a, b = make(0.03; sponge = 2.5), make(2.5 * 0.03)
        @test a.collision isa LocalViscosity
        @test Array(a.f) ≈ Array(b.f) rtol = 1e-12
        ## With factor 1 the operator is the same as without a sponge, and the result matches bit for bit
        c, d = make(0.03; sponge = (I...) -> 1), make(0.03)
        @test c.collision === d.collision
        for n in (40, 41)
            foreach(sim -> step!(sim, n), (a, b, c, d))
            @test velocity(a) ≈ velocity(b) rtol = 1e-10
            @test density(a) ≈ density(b) rtol = 1e-12
            @test velocity(c) == velocity(d)
            @test density(c) == density(d)
        end
    end

    ## Each wall treatment has its own kernel, so also run the moving-wall and interpolated bounce-back paths
    @testset "uniform factor: moving wall $(nameof(typeof(streaming)))" for streaming in (TwoGrid(), EsotericPull())
        common = (; T = Float64, streaming, solid = (i, j) -> j == 1 || j == 12,
                  wall_velocity = (i, j) -> j == 12 ? (0.03, 0.0) : (0.0, 0.0))
        a = step!(Simulation(D2Q9(), (4, 12); collision = TRT(ν = 0.02), sponge = 3, common...), 201)
        b = step!(Simulation(D2Q9(), (4, 12); collision = TRT(ν = 0.06), common...), 201)
        @test a.moving_walls
        @test velocity(a) ≈ velocity(b) rtol = 1e-10
    end

    @testset "uniform factor: interpolated bounce-back" begin
        common = (; T = Float64, shape = LatticeBoltzmann.Sphere((8.3, 8.6), 3.2), force = (1e-5, 0.0))
        a = step!(Simulation(D2Q9(), (16, 16); collision = BGK(ν = 0.02), sponge = 3, common...), 201)
        b = step!(Simulation(D2Q9(), (16, 16); collision = BGK(ν = 0.06), common...), 201)
        @test !isempty(a.qw)
        @test velocity(a) ≈ velocity(b) rtol = 1e-10
        @test collect(wall_force(a, issolid(a))) ≈ collect(wall_force(b, issolid(b))) rtol = 1e-10
    end

    ## Poiseuille flow whose viscosity changes at half the channel. Compare with the analytic solution with
    ## continuous stress and velocity at the interface
    @testset "two-layer Poiseuille flow with different viscosities $(nameof(typeof(op))) $(nameof(typeof(streaming)))" for
        op in (BGK(ν = 0.05), TRT(ν = 0.05), Regularized(ν = 0.05)), streaming in (TwoGrid(), EsotericPull())

        ny, g, ν1, ratio = 34, 1e-6, 0.05, 3
        H, h, ν2 = ny - 2, (ny - 2) / 2, ratio * ν1
        sim = Simulation(D2Q9(), (4, ny); collision = op, T = Float64, streaming, force = (g, 0),
                         solid = (i, j) -> j == 1 || j == ny, sponge = (i, j) -> j > ny ÷ 2 ? ratio : 1)
        step!(sim, 40_000)
        a = h * (1 / ν1 + 3 / ν2) / (1 / ν1 + 1 / ν2)
        exact(y) = y < h ? g / 2ν1 * (-y^2 + a * y) : g / 2ν2 * (-(y^2 - H^2) + a * (y - H))
        u = velocity(sim)[2, 2:ny-1, 1]
        ref = exact.((2:ny-1) .- 1.5)
        @test maximum(abs, u .- ref) / maximum(ref) < 1e-2
        ## Clearly different from the uniform-viscosity parabola (the viscosity difference matters)
        @test maximum(abs, u .- g / 2ν1 .* ((2:ny-1) .- 1.5) .* (H .- ((2:ny-1) .- 1.5))) / maximum(ref) > 0.3
    end

    ## Open-boundary channel with relaxation time close to 1/2 (issue #63). Velocity inlet and density outlet,
    ## τ ≈ 0.512, |u|/ν = 15. Without a sponge layer, a mode grows and diverges: at the outlet for BGK and the
    ## Regularized family, at the inlet for TRT (Λ = 3/16).
    function channel(; collision, sponge = nothing, nx = 81, H = 41, umax = 0.06, kwargs...)
        ny = H + 2
        ν = viscosity(collision)
        wall(i, j) = j == 1 || j == ny
        profile(i, j) = (4umax * (j - 1.5) * (H - (j - 1.5)) / H^2, 0.0)
        density(i, j) = 1 + 3 * 8ν * umax / H^2 * (nx - i)
        sim = Simulation(D2Q9(), (nx, ny); collision, T = Float64, solid = wall, sponge,
                         velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? profile(i, j) : nothing,
                         density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing,
                         velocity = profile, density, kwargs...)
        exact = [wall(i, j) ? 0.0 : profile(i, j)[1] for i in 1:nx, j in 1:ny]
        return sim, exact
    end
    ν = 0.004
    outlet = sponge_layer(81, 16, 5)
    ## Also put a short layer at the inlet (for TRT with Λ = 3/16)
    both_ends(i, j) = max(outlet(i, j), 1 + 2 * clamp((9 - i) / 8, 0, 1)^2)

    @testset "low-τ open-boundary channel $name $(nameof(typeof(streaming)))" for
        (name, collision, sponge) in (("BGK", BGK(; ν), outlet), ("Regularized", Regularized(; ν), outlet),
                                      ("RecursiveRegularized", RecursiveRegularized(; ν), outlet),
                                      ("TRT Λ = 1/100", TRT(; ν, Λ = 1 / 100), outlet),
                                      ("CentralMoment", CentralMoment(; ν), outlet),
                                      ("Cumulant", Cumulant(; ν), outlet),
                                      ("TRT Λ = 3/16", TRT(; ν), both_ends)),
        streaming in (TwoGrid(), EsotericPull())

        ## No warning
        sim, exact = @test_logs min_level = Warn channel(; collision, sponge, streaming)
        step!(sim, 12_000)
        u = velocity(sim)
        @test all(isfinite, u)
        ## Outside the layers the profile stays parabolic
        @test maximum(abs, u[10:60, :, 1] .- exact[10:60, :]) / 0.06 < 2e-2
        @test maximum(abs, u[10:60, :, 2]) / 0.06 < 2e-2
    end

    @testset "without a layer the boundary mode grows (with a warning)" begin
        ## The time of divergence depends on rounding error, so only check that the deviation from the parabola
        ## is much larger than with a layer (below 2%), or non-finite
        grown(sim, exact) = !(maximum(abs, velocity(sim)[:, :, 1] .- exact) / 0.06 < 0.2)
        sim, exact = @test_logs (:warn, r"density_bc") channel(; collision = Regularized(; ν))
        @test grown(step!(sim, 3000), exact)
        sim, exact = @test_logs (:warn, r"velocity_bc") channel(; collision = TRT(; ν), sponge = outlet)
        @test grown(step!(sim, 6000), exact)
        ## No warning at a small lattice Reynolds number
        @test_logs min_level = Warn channel(; collision = BGK(ν = 0.02))
        @test_logs min_level = Warn channel(; collision = TRT(ν = 0.008))
    end

    @testset "stability limit estimates" begin
        @test open_boundary_limits(BGK(ν = 0.01)) == (inflow = Inf, outflow = 7.0)
        @test open_boundary_limits(Regularized(ν = 0.01)).outflow == 5.0
        @test open_boundary_limits(RecursiveRegularized(ν = 0.01)).outflow == 6.0
        ## TRT: above the U/ν measured not to grow, below the U/ν where growth started (scripts/14)
        trt = open_boundary_limits(TRT(ν = 0.01))
        @test 8 < trt.inflow < 10
        @test trt.outflow == 18.0
        @test 10 < open_boundary_limits(TRT(ν = 0.01, Λ = 1 / 12)).inflow < 14
        @test 10 < open_boundary_limits(TRT(ν = 0.01, Λ = 1 / 24)).inflow <= 14
        @test open_boundary_limits(TRT(ν = 0.01, Λ = 1 / 12)).outflow == 7.0
        ## Operators without limits are not checked (they can be built without `viscosity`)
        @test open_boundary_limits(NoViscosityCollision()) == (inflow = Inf, outflow = Inf)
    end

    @testset "when the warning is given" begin
        strip(; kwargs...) = Simulation(D2Q9(), (16, 4); T = Float64, velocity = (i, j) -> (0.06, 0.0),
                                        velocity_bc = (i, j) -> i == 1 || i == 16 ? (0.06, 0.0) : nothing,
                                        kwargs...)
        ## Sides where the flow leaves through a velocity boundary do not count: raising the viscosity only at
        ## the inlet gives no warning
        @test_logs min_level = Warn strip(collision = TRT(ν = 0.004), sponge = (i, j) -> i == 1 ? 3 : 1)
        @test_logs (:warn, r"velocity_bc") strip(collision = TRT(ν = 0.004), sponge = (i, j) -> i == 16 ? 3 : 1)
        @test_logs (:warn, r"velocity_bc") strip(collision = TRT(ν = 0.004))
        @test_logs min_level = Warn strip(collision = BGK(ν = 0.004))
    end

    ## A right-going plane pressure pulse (half width 3 nodes) in a uniform flow, reflected by the density
    ## outlet (scripts/59_sponge_reflection.jl). The layer only damps the pulse viscously: a Gaussian pulse
    ## damped as exp(-ν k² t) keeps its shape with variance σ² + 2Θ, Θ = ∫ν dt along its path.
    @testset "reflection of a pressure pulse" begin
        cs, u0, νp, b, L = 1 / sqrt(3), 0.04, 0.008, 3, 120
        x0 = L ÷ 2
        function reflected(width, factor)
            nx = L + width
            g(i) = 1e-3 * exp(-log(2) * (i - x0)^2 / b^2)
            sim = Simulation(D2Q9(), (nx, 1); collision = TRT(ν = νp), T = Float64,
                             velocity_bc = (i, j) -> i == 1 ? (u0, 0.0) : nothing,
                             density_bc = (i, j) -> i == nx ? 1.0 : nothing,
                             density = (i, j) -> 1 + g(i), velocity = (i, j) -> (u0 + cs * g(i), 0.0),
                             sponge = width == 0 ? nothing : sponge_layer(nx, width, factor))
            ## The reflected pulse is centred near x0 / 2; the incident one has left i ≤ x0
            n = round(Int, (nx - x0) / (cs + u0) + (nx - x0 ÷ 2) / (cs - u0))
            step!(sim, n)
            a = density(sim)[1:x0, 1]
            step!(sim)
            a = (a .+ density(sim)[1:x0, 1]) ./ 2     # average out the period-2 mode of the outlet
            Θ = νp * n + νp * (factor - 1) * width / 3 * (1 / (cs + u0) + 1 / (cs - u0))
            σ² = b^2 / (2log(2))
            return maximum(x -> abs(x - 1), a) / 1e-3, sqrt(σ² / (σ² + 2Θ))
        end
        R0, E0 = reflected(0, 1)
        R1, E1 = reflected(40, 50)
        @test 0.6 < R0 < 0.8          # the density outlet reflects almost fully; the rest is viscous decay
        @test R1 < 0.6R0
        @test R1 / R0 ≈ E1 / E0 rtol = 0.1
    end
end
