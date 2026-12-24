# Treatment of the density boundary nodes (`outflow` of `Simulation`, issue #63).
# scripts/60_outflow_stabilization.jl has the measurements behind these checks.
using LatticeBoltzmann, Test
# Internal functions are qualified (`LB.pull`) rather than imported, so that they cannot clash with names
# defined by other test files in the same module
using LatticeBoltzmann: open_boundary_limits, moments, equilibrium, collide, SVector

@testset "outflow treatment" begin
    LB = LatticeBoltzmann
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
        abso = poiseuille(AbsorbingOutflow(time = 100))
        @test base.r.converged && avg.r.converged && ext.r.converged && abso.r.converged
        ## The average keeps the steady solution of the default
        @test maximum(abs, avg.u .- base.u) / avg.umax < 1e-9
        @test maximum(abs, avg.ρ .- base.ρ) < 1e-10
        ## So does the absorbing outflow, once its average has settled
        @test maximum(abs, abso.u .- base.u) / abso.umax < 1e-7
        @test maximum(abs, abso.ρ .- base.ρ) < 1e-8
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
        op isa BGK && @test strip(op, AbsorbingOutflow()) < 1e-8
    end

    ## The update of the density boundary nodes, recomputed by hand from the distributions before the step.
    ## A cylinder close to the outflow gives the inner neighbours links with interpolated wall distances.
    @testset "node update at the outflow ($(nameof(typeof(outflow))))" for outflow in (AveragedOutflow(), ExtrapolatedOutflow(), AbsorbingOutflow(time = 50))
        nx, ny = 24, 12
        lat = D2Q9()
        wall(i, j) = j == 1 || j == ny
        sim = quietly() do
            Simulation(lat, (nx, ny); collision = BGK(ν = 0.01), T = Float64, solid = wall, outflow,
                       grid = Grid((nx, ny); origin = (-0.5, -1.0)), shape = Sphere((nx - 3.4, 5.3), 1.3),
                       velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (0.04, 0.01) : nothing,
                       density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.002 : nothing,
                       velocity = (i, j) -> wall(i, j) ? (0.0, 0.0) : (0.04, 0.0))
        end
        step!(sim, 30)
        flags, qw, ρ, u = Array(sim.flags), Array(sim.qw), Array(sim.ρ), Array(sim.u)
        @test any(J -> any(q -> 0 < qw[nx-1, J, q] != 0.5, 1:9), 2:ny-1)   # the neighbours see the cylinder
        f0 = Array(sim.f)
        step!(sim)
        f1 = Array(sim.f)
        F0 = zero(SVector{2,Float64})
        n = SVector(-1.0, 0.0)
        for j in 2:ny-1
            I = CartesianIndex(nx, j)
            out = ntuple(q -> f1[I, q], 9)
            if outflow isa ExtrapolatedOutflow
                gJ = LB.pull_interpolated(f0, flags, qw, lat, CartesianIndex(nx - 1, j))
                δρJ, uJ = moments(gJ, lat, F0)
                g = equilibrium(0.002, uJ, lat) .+ gJ .- equilibrium(δρJ, uJ, lat)
                @test collect(out) ≈ collect(collide(sim.collision, g, 0.002, uJ, lat, F0)) atol = 1e-15
            elseif outflow isa AbsorbingOutflow
                ## Density and momentum after the step satisfy the mass relation (`S = δρ - m` is that of the given
                ## density) and the wave relation with the average carried over from the step before
                _, _, um = LB.open_boundary(LB.pull_interpolated(f0, flags, qw, lat, I), flags[I], F0, 0.002, lat)
                S = 0.002 - 1.002 * LB.sdot(um, n)
                δold, uold = moments(ntuple(q -> f0[I, q], 9), lat, F0)
                δ, u1 = moments(out, lat, F0)
                m, mold = (1 + δ) * LB.sdot(u1, n), (1 + δold) * LB.sdot(uold, n)
                mbar = (mold + (δold - 0.002) / √3) * 1.002 / (1 + δold)
                mbar += (mold - mbar) / 50
                @test δ - m ≈ S atol = 1e-15
                @test δ - 0.002 ≈ -(m - mbar) / (1 / √3 - mbar / 1.002) atol = 1e-15
                @test abs(u1[2]) < 1e-15
            else
                ## The velocity after the step (collision keeps it) is the average of the velocity from the mass
                ## relation and the normal velocity of the node one step before
                _, _, um = LB.open_boundary(LB.pull_interpolated(f0, flags, qw, lat, I), flags[I], F0, 0.002, lat)
                _, uold = moments(ntuple(q -> f0[I, q], 9), lat, F0)
                @test moments(out, lat, F0)[2] ≈ (um + LB.sdot(uold, n) * n) / 2 atol = 1e-15
            end
        end
    end

    ## A plane pressure pulse running at the outflow on top of a uniform flow: the largest density deviation that
    ## comes back, relative to the pulse (scripts/71_nonreflecting_outflow.jl)
    function reflection(lat, outflow; T = Float64, nx = 161, x0 = 80, U = 0.05, A = 1e-3, ρb = 1.0)
        dims = lat isa D2Q9 ? (nx, 4) : (nx, 4, 4)
        pulse(i) = A * exp(-((i - x0) / 8)^2)
        along(x) = ntuple(d -> d == 1 ? x : 0.0, length(dims))
        sim = Simulation(lat, dims; collision = TRT(ν = 0.02), T, outflow, density = (I...) -> ρb + pulse(I[1]),
                         velocity = (I...) -> along(U + pulse(I[1]) / √3 / ρb), velocity_bc = (I...) -> I[1] == 1 ? along(U) : nothing,
                         density_bc = (I...) -> I[1] == nx ? ρb : nothing)
        step!(sim, round(Int, (nx - x0 + 45) * √3))
        return maximum(abs, density(sim) .- ρb) / A
    end

    @testset "reflection of a pressure pulse" begin
        @test reflection(D2Q9(), RegularizedOutflow()) > 0.8
        @test reflection(D2Q9(), AbsorbingOutflow()) < 0.03
        @test reflection(D2Q9(), AbsorbingOutflow(); ρb = 1.3) < 0.03
        @test reflection(D3Q19(), AbsorbingOutflow(); T = Float32) < 0.03
    end

    @testset "AbsorbingOutflow: averaging time and combinations" begin
        kw = (; collision = BGK(ν = 0.1), density_bc = (i, j) -> i == 20 ? 1.0 : nothing,
              velocity_bc = (i, j) -> i == 1 ? (0.01, 0.0) : nothing)
        ## The default is 3 L / c_s, in the precision of the simulation
        @test Simulation(D2Q9(), (20, 6); kw..., outflow = AbsorbingOutflow()).outflow.time === Float32(3 * √3 * 20)
        @test Simulation(D2Q9(), (20, 6); kw..., outflow = AbsorbingOutflow(time = 7)).outflow.time === 7.0f0
        @test_throws ArgumentError AbsorbingOutflow(time = 0.5)
        @test_throws ArgumentError AbsorbingOutflow(time = NaN)
        @test_throws ArgumentError Simulation(D2Q9(), (20, 6); kw..., outflow = AbsorbingOutflow(), streaming = EsotericPull())
        @test open_boundary_limits(BGK(ν = 0.1), AbsorbingOutflow()).outflow == 15
        ## A new density is approached over the averaging time, from any density
        sim = Simulation(D2Q9(), (20, 6); kw..., T = Float64, outflow = AbsorbingOutflow(time = 100))
        set_density_bc!(sim, (i, j) -> i == 20 ? 2.0 : nothing)
        step!(sim)
        @test density(sim)[19, 3] < 1.1
        step!(sim, 5000)
        @test density(sim)[19, 3] ≈ 2 atol = 1e-3
    end

    @testset "porous neighbour of the outflow" begin
        ## The extrapolated velocity is that of the neighbour in its collision, including the Brinkman drag
        ## (`1/(1 + α/2)` times the moment), and the non-equilibrium part carries no momentum
        nx, ny = 12, 6
        lat = D2Q9()
        sim = Simulation(lat, (nx, ny); collision = BGK(ν = 0.05), T = Float64, brinkman = 0,
                         outflow = ExtrapolatedOutflow(), velocity = (i, j) -> (0.03, 0.0),
                         velocity_bc = (i, j) -> i == 1 ? (0.03, 0.0) : nothing,
                         density_bc = (i, j) -> i == nx ? 1.0 : nothing)
        α = 1.0
        set_inverse_permeability!(sim, (i, j) -> i == nx - 1 ? α : 0.0)
        step!(sim, 200)
        f0, flags, u = Array(sim.f), Array(sim.flags), Array(sim.u)
        step!(sim)
        f1 = Array(sim.f)
        F0 = zero(SVector{2,Float64})
        for j in 1:ny
            gJ = LB.pull(f0, flags, u, lat, CartesianIndex(nx - 1, j))
            δρJ, mJ = moments(gJ, lat, F0)
            vJ = mJ / (1 + α / 2)
            g = equilibrium(0.0, vJ, lat) .+ gJ .- equilibrium(δρJ, mJ, lat)
            @test [f1[nx, j, q] for q in 1:9] ≈ collect(collide(BGK(ν = 0.05), g, 0.0, vJ, lat, F0)) atol = 1e-15
        end
        ## In the steady state the outflow node has the velocity of the porous column (0.0314 here). With the
        ## bare moment it would be 0.047, and with the drag left in the non-equilibrium part 0.022. (Its mass
        ## flux is smaller by ρ_b/ρ_J, since the density drops from the column to the boundary.)
        step!(sim, 2000)
        v = velocity(sim)
        @test v[nx, :, 1] ≈ v[nx-1, :, 1] rtol = 1e-6
    end

    @testset "outflow across the periodic edge" begin
        ## The outflow layer at i = 1 has its fluid neighbour across the periodic edge (i = nx); the same
        ## channel without the wrap is the shifted one
        nx, ny = 14, 8
        wall(j) = j == 1 || j == ny
        function run(shift)
            col(i) = mod1(i + shift, nx)       # column of the unshifted layout
            vbc(i, j) = col(i) == 3 && !wall(j) ? (0.03, 0.0) : nothing
            ρbc(i, j) = col(i) == 1 && !wall(j) ? 1.0 : nothing
            solid(i, j) = wall(j) || col(i) == 2
            sim = Simulation(D2Q9(), (nx, ny); collision = BGK(ν = 0.02), T = Float64, solid, outflow = ExtrapolatedOutflow(),
                             velocity_bc = vbc, density_bc = ρbc, velocity = (i, j) -> solid(i, j) ? (0.0, 0.0) : (0.03, 0.0))
            step!(sim, 40)
            return velocity(sim)
        end
        a, b = run(0), run(2)   # in `b`, the layer is at the last column and needs no wrap
        @test circshift(a, (-2, 0, 0)) ≈ b atol = 1e-14
    end

    @testset "Smagorinsky and an explicit default" begin
        nx, ny = 24, 10
        lat = D2Q9()
        wall(i, j) = j == 1 || j == ny
        kw = (; T = Float64, solid = wall,
              velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (0.05, 0.0) : nothing,
              density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing,
              velocity = (i, j) -> wall(i, j) ? (0.0, 0.0) : (0.05, 0.0))
        ## The eddy viscosity (computed on the host) at the outflow nodes uses the extrapolated state
        op = Smagorinsky(BGK(ν = 0.004))
        s = quietly(() -> Simulation(lat, (nx, ny); kw..., collision = op, outflow = ExtrapolatedOutflow()))
        step!(s, 10)
        νt = eddy_viscosity(s)
        f, flags, u = Array(s.f), Array(s.flags), Array(s.u)
        F0 = zero(SVector{2,Float64})
        for j in 2:ny-1
            gJ = LB.pull(f, flags, u, lat, CartesianIndex(nx - 1, j))
            δρJ, uJ = moments(gJ, lat, F0)
            g = equilibrium(0.0, uJ, lat) .+ gJ .- equilibrium(δρJ, uJ, lat)
            @test νt[nx, j] ≈ LatticeBoltzmann.eddy_viscosity(s.collision, g, 0.0, uJ, lat, F0) rtol = 1e-12
        end
        ## Giving the default explicitly is the same as not giving it
        a = quietly(() -> Simulation(lat, (nx, ny); kw..., collision = BGK(ν = 0.004)))
        b = quietly(() -> Simulation(lat, (nx, ny); kw..., collision = BGK(ν = 0.004), outflow = RegularizedOutflow()))
        step!(a, 20)
        step!(b, 20)
        @test Array(a.f) == Array(b.f)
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
                                        velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (0.048, 0.0) : nothing,
                                        density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing)
        ## U/ν = 12 at the outflow, away from the limits (15 for BGK, 10 for Regularized with the average)
        @test_logs (:warn, r"density boundary.*ExtrapolatedOutflow") build(BGK(ν = 0.004), RegularizedOutflow())
        @test_logs build(BGK(ν = 0.004), ExtrapolatedOutflow())
        @test_logs build(BGK(ν = 0.004), AveragedOutflow())
        @test_logs (:warn, r"density boundary") build(Regularized(ν = 0.004), AveragedOutflow())
        ## With EsotericPull the warning does not suggest an option it cannot use
        @test_logs (:warn, r"sponge_layer\(\.\.\.\)\)\.$") Simulation(D2Q9(), (nx, ny); collision = BGK(ν = 0.004),
                                                               solid = wall, streaming = EsotericPull(),
                                                               velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (0.048, 0.0) : nothing,
                                                               density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing)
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
