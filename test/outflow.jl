# Treatment of the density boundary nodes (`outflow` of `Simulation`, issue #63).
# scripts/60_outflow_stabilization.jl has the measurements behind these checks.
using LatticeBoltzmann, Test
using LatticeBoltzmann: open_boundary_limits

@testset "outflow treatment" begin
    quietly(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())

    ## Steady Poiseuille flow in a short channel, from the inflow profile
    function poiseuille(outflow; nx = 21, H = 9, umax = 0.05, ν = 0.1)
        ny = H + 2
        wall(i, j) = j == 1 || j == ny
        profile(j) = 4umax * (j - 1.5) * (H - (j - 1.5)) / H^2
        sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = ν), T = Float64, solid = wall, outflow,
                         velocity_bc = (i, j) -> !wall(i, j) && i == 1 ? (profile(j), 0.0) : nothing,
                         density_bc = (i, j) -> !wall(i, j) && i == nx ? 1.0 : nothing,
                         velocity = (i, j) -> wall(i, j) ? (0.0, 0.0) : (profile(j), 0.0))
        r = steady_state!(sim; tol = 1e-12, maxsteps = 50_000)
        exact = [wall(i, j) ? 0.0 : profile(j) for i in 1:nx, j in 1:ny]
        return (; r, u = velocity(sim), ρ = density(sim), exact, umax)
    end

    @testset "steady Poiseuille flow" begin
        base = poiseuille(RegularizedOutflow())
        avg = poiseuille(AveragedOutflow())
        ext = poiseuille(ExtrapolatedOutflow())
        @test base.r.converged && avg.r.converged && ext.r.converged
        ## The average keeps the steady solution of the default
        @test maximum(abs, avg.u .- base.u) / avg.umax < 1e-9
        @test maximum(abs, avg.ρ .- base.ρ) < 1e-10
        ## The extrapolation changes it next to the outflow only, and stays as close to the parabola (the
        ## difference from the parabola, 3e-2 here, is the compressibility error of this short channel)
        @test maximum(abs, ext.u .- base.u) / ext.umax < 3e-3
        @test maximum(abs, ext.u[1:end-5, :, :] .- base.u[1:end-5, :, :]) / ext.umax < 5e-4
        err(p) = maximum(abs, p.u[:, :, 1] .- p.exact) / p.umax
        @test err(ext) < 1.2 * err(base) && err(base) < 0.05
    end

    ## A uniform flow through a strip, periodic across, at U/ν = 15 and τ = 0.512 (above the limit of the
    ## default outflow for BGK and Regularized). A small perturbation grows with the default outflow.
    function strip(collision, outflow; U = 0.06, nx = 48, ny = 8, nsteps = 1500)
        sim = quietly() do
            Simulation(D2Q9(), (nx, ny); collision, T = Float64, outflow,
                       velocity_bc = (i, j) -> i == 1 ? (U, 0.0) : nothing,
                       density_bc = (i, j) -> i == nx ? 1.0 : nothing, velocity = (i, j) -> (U, 0.0))
        end
        f = Array(sim.f)
        f .+= 1e-9 .* reshape(sin.(1:length(f)), size(f))
        copyto!(sim.f, f)
        step!(sim, nsteps)
        u = velocity(sim)
        return maximum(abs, u[:, :, 1] .- U) + maximum(abs, u[:, :, 2])
    end

    @testset "stability at U/ν = 15 with $(nameof(typeof(op)))" for op in (BGK(ν = 0.004), Regularized(ν = 0.004))
        grown = strip(op, RegularizedOutflow())
        @test !(grown < 1e-3)                                   # grows (or diverges) with the default
        @test strip(op, ExtrapolatedOutflow()) < 1e-8
        op isa BGK && @test strip(op, AveragedOutflow()) < 1e-8
    end

    @testset "interpolated walls take the same outflow treatment" begin
        nx, ny = 24, 10
        wall(i, j) = j == 1 || j == ny
        kw = (; collision = BGK(ν = 0.004), T = Float64, solid = wall, outflow = ExtrapolatedOutflow(),
              velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (0.05, 0.0) : nothing,
              density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing,
              velocity = (i, j) -> wall(i, j) ? (0.0, 0.0) : (0.05, 0.0))
        a = quietly(() -> Simulation(D2Q9(), (nx, ny); kw...))
        ## A shape that cuts no link: all walls are halfway walls, as in `a`
        b = quietly(() -> Simulation(D2Q9(), (nx, ny); kw..., shape = Sphere((-50.0, -50.0), 1.0)))
        step!(a, 50)
        step!(b, 50)
        @test Array(a.f)[1:nx, 1:ny, :] == Array(b.f)[1:nx, 1:ny, :]
        ## The Smagorinsky eddy viscosity (on the host) goes through the same node state
        s = quietly(() -> Simulation(D2Q9(), (nx, ny); kw..., collision = Smagorinsky(BGK(ν = 0.004))))
        step!(s, 10)
        @test all(isfinite, eddy_viscosity(s))
    end

    @testset "stability limits and the construction warning" begin
        @test open_boundary_limits(BGK(ν = 0.01), RegularizedOutflow()) == open_boundary_limits(BGK(ν = 0.01))
        @test open_boundary_limits(BGK(ν = 0.01), AveragedOutflow()).outflow == 15
        @test open_boundary_limits(Regularized(ν = 0.01), AveragedOutflow()).outflow == 10
        @test open_boundary_limits(BGK(ν = 0.01), ExtrapolatedOutflow()).outflow == 45
        @test open_boundary_limits(TRT(ν = 0.01), ExtrapolatedOutflow()).inflow == open_boundary_limits(TRT(ν = 0.01)).inflow
        @test open_boundary_limits(Smagorinsky(BGK(ν = 0.01)), ExtrapolatedOutflow()).outflow == 45
        @test open_boundary_limits(Cumulant(ν = 0.01), ExtrapolatedOutflow()).outflow == Inf
        nx, ny = 16, 6
        wall(i, j) = j == 1 || j == ny
        build(op, outflow) = Simulation(D2Q9(), (nx, ny); collision = op, solid = wall, outflow,
                                        velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (0.06, 0.0) : nothing,
                                        density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing)
        ## U/ν = 15 at the outflow
        @test_logs (:warn, r"density boundary") build(BGK(ν = 0.004), RegularizedOutflow())
        @test_logs build(BGK(ν = 0.004), ExtrapolatedOutflow())
        @test_logs build(BGK(ν = 0.004), AveragedOutflow())
        @test_logs (:warn, r"density boundary") build(Regularized(ν = 0.004), AveragedOutflow())
    end

    @testset "unsupported combinations" begin
        nx, ny = 12, 6
        wall(i, j) = j == 1 || j == ny
        kw = (; collision = TRT(ν = 0.1), T = Float64, solid = wall,
              velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (0.01, 0.0) : nothing,
              density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing)
        for outflow in (AveragedOutflow(), ExtrapolatedOutflow())
            @test_throws ArgumentError Simulation(D2Q9(), (nx, ny); kw..., outflow, streaming = EsotericPull())
            sim = Simulation(D2Q9(), (nx, ny); kw..., outflow)
            @test_throws ArgumentError adjoint_gradient(sim, KineticEnergy(), 2)
            @test_throws ArgumentError steady_adjoint(sim, FlowRate(1))
            @test_throws ArgumentError DistributedSimulation(D2Q9(), (nx, ny); comm = LocalExchange(), kw..., outflow)
        end
        ## The default works with EsotericPull, as before
        @test Simulation(D2Q9(), (nx, ny); kw..., outflow = RegularizedOutflow(), streaming = EsotericPull()) isa Simulation
    end
end
