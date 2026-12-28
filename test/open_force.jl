# Per-node force (`NodeForce`) together with the open boundaries (`velocity_bc`, `density_bc`), and the buoyancy
# of `ThermalFlow` with an inlet and an outlet (issue #191).
using LatticeBoltzmann, Test
using LatticeBoltzmann: NodeForce, SVector, open_boundary, open_flag, equilibrium, guo_source, sdot, collide,
                        moments, opposite, with_precision

const OPEN_FORCE_OUTFLOWS = (RegularizedOutflow(), AveragedOutflow(), ExtrapolatedOutflow(), AbsorbingOutflow())

# Channel along x: a parabolic inlet at i = 1, a density outlet at i = nx, walls at j = 1 and ny
function forced_channel(dims, force; U = 0.03, T = Float64, collision = TRT(ν = 0.05), kw...)
    nx, ny = dims
    H = ny - 2
    wall(i, j) = j == 1 || j == ny
    v(j) = 4U * (j - 1.5) * (ny - 0.5 - j) / H^2
    return Simulation(D2Q9(), dims; T, collision, force, solid = wall, velocity = (i, j) -> (v(j), 0.0),
                      velocity_bc = (i, j) -> i == 1 ? (v(j), 0.0) : nothing,
                      density_bc = (i, j) -> i == nx ? 1.0 : nothing, kw...)
end

# A force that varies in space
open_force(i, j) = (2e-5 * sin(0.7i + j), 3e-5 * cos(0.4i - 0.9j))

@testset "per-node force with open boundaries" begin
    @testset "reconstruction $(nameof(typeof(lat))) $T" for lat in (D2Q9(), D3Q19(), D3Q27()), T in (Float32, Float64)
        D, Q = spacedim(lat), nq(lat)
        c = velocities(lat)
        tol = 20eps(T)
        ub, F = SVector{D,T}(ntuple(d -> 0.03 / d, D)), SVector{D,T}(ntuple(d -> 0.01 * (-1)^d / d, D))
        fl = ntuple(q -> T(0.01 * sin(3q)), Q)
        for k in (q for q in 2:Q if sum(abs, c[q]) == 1), kind in (0x02, 0x03)
            t = open_flag(kind, k)
            h, δρ, v = open_boundary(fl, t, ub, T(0.01), lat, F)
            ## density and momentum ρu - F/2
            δρ2, v2 = moments(h, lat, F)
            @test δρ2 ≈ δρ atol = tol
            @test v2 ≈ v atol = tol
            kind == 0x02 ? (@test v == ub) : (@test δρ == T(0.01))
            ## the mass relation ρ(1 - u·n) = S₀ + 2S₋ - F·n/2 of the known distributions
            S = sum(q -> sdot(c[q], c[k]) == 0 ? fl[q] : sdot(c[q], c[k]) < 0 ? 2fl[q] : zero(T), 1:Q)
            @test δρ - (1 + δρ) * sdot(v, c[k]) ≈ S - sdot(F, c[k]) / 2 atol = tol
            ## the unknown distributions are not used
            @test open_boundary(ntuple(q -> sdot(c[q], c[k]) > 0 ? T(7) : fl[q], Q), t, ub, T(0.01), lat, F)[1] == h
            ## the equilibrium under a force, f^eq - G/2, is a fixed point (normal velocity only for a density boundary)
            w = kind == 0x02 ? ub : T(0.02) * SVector{D,T}(c[k])
            heq = ntuple(q -> equilibrium(T(0.01), w, lat, q) - sum(guo_source(w, F, lat, q)) / 2, Q)
            @test collect(open_boundary(heq, t, w, T(0.01), lat, F)[1]) ≈ collect(heq) atol = tol
            ## without a force it is the reconstruction without a force
            @test collect(open_boundary(fl, t, ub, T(0.01), lat, zero(F))[1]) ≈
                  collect(open_boundary(fl, t, ub, T(0.01), lat)[1]) atol = tol
        end
    end

    ## A column at rest under F = (0, -g): u = 0 and ρ(y) = 1 + 3g (y_top - y) solve the lattice equations
    ## exactly (f = w (ρ - 3 c·F/2) entering a node), so only rounding errors may remain.
    @testset "hydrostatic column $(nameof(typeof(o))) $(nameof(typeof(streaming)))" for (o, streaming) in
        ((map(o -> (o, TwoGrid()), OPEN_FORCE_OUTFLOWS))..., (RegularizedOutflow(), EsotericPull()))

        for (lat, flip) in ((D2Q9(), false), (D2Q9(), true), (D3Q19(), false))
            lat isa D3Q19 && !(o isa Union{RegularizedOutflow,ExtrapolatedOutflow}) && continue
            D, N, g = spacedim(lat), 12, 1e-4
            bottom, top = flip ? (N, 1) : (1, N)            # the fluid column points up or down
            s = flip ? 1 : -1                                # direction of the force along the last axis
            ρ0(I...) = 1 + 3g * abs(top - I[end])
            dims = (ntuple(_ -> 4, D - 1)..., N)
            sim = Simulation(lat, dims; T = Float64, collision = TRT(ν = 0.1), streaming, outflow = o, density = ρ0,
                             force = (I...) -> ntuple(d -> d == D ? s * g : 0.0, D),
                             velocity_bc = (I...) -> I[end] == bottom ? ntuple(_ -> 0.0, D) : nothing,
                             density_bc = (I...) -> I[end] == top ? 1.0 : nothing)
            @test maximum(abs, velocity(sim)) < 1e-15        # the open nodes too start with the half force
            step!(sim, 300)
            @test maximum(abs, velocity(sim)) < 1e-12
            @test density(sim) ≈ [ρ0(Tuple(I)...) for I in CartesianIndices(dims)] atol = 1e-11
        end
    end

    ## The force 8νU/H² that drives the parabola u = 4U y(H-y)/H²: no pressure gradient is left, so ρ = 1. The
    ## reconstruction drops the part of f that comes from u'', which leaves a small error next to the open ends (largest at
    ## the outlet beside the walls); it decays inwards, and mid-channel the error converges at second order.
    @testset "force-driven Poiseuille flow $(nameof(typeof(o)))" for o in OPEN_FORCE_OUTFLOWS
        ν = 0.05
        errs = map((8, 16)) do H
            U = 0.24 / H
            g = 8ν * U / H^2
            dims = (2H, H + 2)
            sim = forced_channel(dims, (i, j) -> (g, 0.0); U, collision = TRT(ν = ν), outflow = o)
            step!(sim, round(Int, 3 * H^2 / ν))
            y = (2:H+1) .- 1.5
            u, ρ = velocity(sim), density(sim)
            ## momentum balance: the force on the fluid nodes between the open ends goes into the walls
            ## and the difference of ρ/3 + ρu² between the ends (small here)
            Fw = wall_force(sim, issolid(sim))[1]
            flux(i) = sum(ρ[i, j] * (1 / 3 + u[i, j, 1]^2) for j in 2:H+1)
            @test Fw ≈ g * H * (2H - 2) + flux(1) - flux(2H) rtol = 0.02
            e = abs.(u[:, 2:H+1, 1] .- (@. 4U * y * (H - y) / H^2)') ./ U
            return (; all = maximum(e), mid = maximum(e[H, :]), ρ = maximum(abs, ρ .- 1) / U^2)
        end
        @test errs[2].all < 1e-3 && errs[2].all < errs[1].all / 2
        @test errs[2].mid < 1e-5
        @test log2(errs[1].mid / errs[2].mid) > 1.8
        @test errs[2].ρ < 0.15
    end

    @testset "time-dependent force: the outflow reads the force of the last step ($(nameof(typeof(o))))" for o in
        (AveragedOutflow(), AbsorbingOutflow(time = 20.0))

        LB = LatticeBoltzmann
        dims = (14, 10)
        amp(n) = 1 + sin(1.3n)
        field(n) = [200 * amp(n) * open_force(i, j)[d] for i in 1:dims[1], j in 1:dims[2], d in 1:2]
        smag = Smagorinsky(TRT(ν = 0.01))
        sim = forced_channel(dims, field(0); outflow = o, collision = smag)
        lat, cs = sim.lattice, 1 / sqrt(3)
        n = SVector(-1.0, 0.0)
        for step in 1:6
            uold, f = velocity(sim), sim.f[1:dims[1], 1:dims[2], :]
            Fnew = field(step)
            ## `set_force!` twice, or not at all (the force of the last step is then the current one)
            step == 3 || set_force!(sim, 2 .* Fnew)
            step == 3 || set_force!(sim, Fnew)
            step == 3 && (Fnew = field(2))
            νt = eddy_viscosity(sim)                    # of the next step, with the old and the new force
            step!(sim)
            u = velocity(sim)
            for j in 2:dims[2]-1
                I = CartesianIndex(dims[1], j)
                FI = SVector(Fnew[I, 1], Fnew[I, 2])
                fl = LB.pull(f, sim.flags, sim.u, lat, I)
                v = open_boundary(fl, sim.flags[I], zero(FI), 0.0, lat, FI)[3]
                δρ1, u1 = sum(sim.f[I, :]), SVector(u[I, 1], u[I, 2])
                @test νt[I] ≈ LB.eddy_viscosity(smag, LB.regularized_rebuild(fl, sim.flags[I], δρ1, u1, lat, FI), δρ1,
                                                u1, lat, FI) rtol = 1e-9
                if o isa AveragedOutflow
                    @test u[I, 1] ≈ (v[1] + uold[I, 1]) / 2 atol = 1e-15
                else
                    ## the characteristic relation with the running average `m̄` of the momentum (outflow.jl)
                    ρold = 1 + sum(f[I, :])
                    mold = ρold * uold[I, 1] * n[1]
                    m̄ = (mold + cs * (ρold - 1)) / ρold
                    m̄ += (mold - m̄) / o.time
                    ρnew = 1 + sum(sim.f[I, :])
                    @test ρnew - 1 ≈ -(ρnew * u[I, 1] * n[1] - m̄) / (cs - m̄) atol = 1e-14
                end
                @test abs(u[I, 2]) < 1e-15
            end
        end
    end

    ## `ExtrapolatedOutflow` with different forces at the boundary node and its neighbour, and with a drag at the
    ## neighbour: the boundary node gets the velocity and the non-equilibrium stress of the neighbour
    @testset "ExtrapolatedOutflow: force of the node and of its neighbour, α = $α" for α in (0.0, 0.2)
        LB = LatticeBoltzmann
        dims = (14, 10)
        F(i, j) = i == 14 ? (0.01, -0.004) : i == 13 ? (-0.006, 0.008) : 100 .* open_force(i, j)
        sim = forced_channel(dims, F; outflow = ExtrapolatedOutflow(), brinkman = (i, j) -> i == 14 ? 0.0 : i == 1 ? 0.0 : α)
        step!(sim, 7)
        lat, f = sim.lattice, copy(sim.f)
        incoming(J) = LB.pull(f, sim.flags, sim.u, lat, J)
        for j in 2:9
            I, J = CartesianIndex(14, j), CartesianIndex(13, j)
            FI, FJ = SVector(F(14, j)), SVector(F(13, j))
            fI, δρ, v = LB.node_state(sim.outflow, incoming(I), sim.flags[I], sim.ρ, sim.u, lat, sim.force, I, f,
                                      incoming, sim.collision)
            δρJ, uJ = moments(incoming(J), lat, FJ)
            vJ = uJ / (1 + α / 2)
            @test v ≈ vJ atol = 1e-15
            @test δρ == 0 && all(isapprox.(moments(fI, lat, FI), (δρ, v); atol = 1e-15))
            ΠI = LB.nonequilibrium_stress(fI, δρ, v, lat, FI)
            ΠJ = LB.nonequilibrium_stress(incoming(J), δρJ, vJ, lat, FJ - α * (1 + δρJ) * vJ)
            @test all(isapprox.(ΠI, ΠJ; atol = 1e-15))
        end
        step!(sim)
        @test velocity(sim)[14, 5, 1] ≈ LB.node_state(sim.outflow, incoming(CartesianIndex(14, 5)), sim.flags[14, 5],
            sim.ρ, sim.u, lat, sim.force, CartesianIndex(14, 5), f, incoming, sim.collision)[3][1] atol = 1e-15
    end

    @testset "the kernels agree: $(nameof(typeof(o))), $name" for o in OPEN_FORCE_OUTFLOWS,
        (name, kw) in (("walls", (;)), ("shape", (; shape = Sphere((30.0, 32.0), 6.3))))

        LB = LatticeBoltzmann
        for T in (name == "walls" ? Float32 : Float64,)
            dims = (80, 66)
            two, one, single = (forced_channel(dims, open_force; T, outflow = o, kw...) for _ in 1:3)
            @test LB._use_two_passes(two)
            for F in (nothing, (i, j) -> 3 .* open_force(j, i))
                F === nothing || foreach(s -> set_force!(s, F), (two, one, single))
                step!(two, 12)
                LB._step_one_pass!(one, Val(false), 12)
                foreach(_ -> step!(single), 1:12)
                @test two.f == one.f == single.f
                @test velocity(two) == velocity(one) == velocity(single)
            end
        end
    end

    @testset "EsotericPull, 16-bit storage, turbulence model, MPI decomposition" begin
        dims = (20, 14)
        F2(i, j) = 3 .* open_force(j, i)
        function run(; kw...)
            sim = forced_channel(dims, open_force; kw...)
            step!(sim, 101)
            u1 = velocity(sim)
            set_force!(sim, F2)
            velocity(sim) == u1 || error("set_force! changed the current velocity")
            return velocity(step!(sim, 100)), density(sim)
        end
        ref, ρref = run()
        eso, ρeso = run(; streaming = EsotericPull())
        @test eso ≈ ref atol = 1e-14
        @test ρeso ≈ ρref atol = 1e-13
        r32 = run(; T = Float32)[1]
        @test r32 ≈ ref atol = 2e-6
        for streaming in (TwoGrid(), EsotericPull())
            @test maximum(abs, run(; T = Float32, storage = FP16C, streaming)[1] .- r32) < 1e-3
        end
        smag = Smagorinsky(TRT(ν = 0.01))
        @test run(; collision = smag, streaming = EsotericPull())[1] ≈ run(; collision = smag)[1] atol = 1e-13
        for o in (RegularizedOutflow(), AveragedOutflow())
            sim = step!(forced_channel(dims, open_force; collision = smag, outflow = o), 20)
            @test all(isfinite, eddy_viscosity(set_force!(sim, F2)))
        end
        for streaming in (TwoGrid(), EsotericPull())
            wall(i, j) = j == 1 || j == dims[2]
            kw = (; T = Float64, collision = TRT(ν = 0.05), streaming, solid = wall, force = open_force,
                  velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (0.03, 0.0) : nothing,
                  density_bc = (i, j) -> i == dims[1] && !wall(i, j) ? 1.0 : nothing)
            sim = Simulation(D2Q9(), dims; kw...)
            dsim = DistributedSimulation(D2Q9(), dims; comm = LocalExchange(), halo = :all, kw...)
            step!(sim, 20); step!(dsim, 20)
            set_force!(sim, F2); set_force!(dsim, F2)
            step!(sim, 21); step!(dsim, 21)
            @test gather(velocity, dsim) == velocity(sim)
        end
    end

    ## Vertical channel of width H between a hot wall (T = 1, ξ = x/H = 0) and a cold one (T = 0, ξ = 1), gravity
    ## (0, -g), T_ref = 1/2. Fully developed: v = v(x), T = 1 - ξ (conduction only), and p depends on y alone, so
    ## that a constant outlet density is consistent. With G = dp/dy and the buoyancy gβ (T - T_ref) = gβ (1/2 - ξ):
    ##
    ##     ν v''(ξ)/H² = G - gβ (1/2 - ξ),   v(0) = v(1) = 0.
    ##
    ## The part of G is the parabola 6U ξ(1 - ξ) with the mean velocity U (G = -12νU/H²). For the buoyancy try
    ## w = B ξ(1 - ξ)(1 - 2ξ) = B (ξ - 3ξ² + 2ξ³): w'' = B (12ξ - 6) = -12B (1/2 - ξ), so B = gβH²/(12ν); its mean is
    ## zero. So v/U = 6ξ(1 - ξ) + R ξ(1 - ξ)(1 - 2ξ)/12 with R = gβH²/(νU) = Gr/Re. At R = 100 the flow at the cold wall
    ## is reversed (v'(1) ∝ -6 + R/12 > 0). U ∝ 1/H at fixed ν (diffusive scaling).
    function mixed_convection(H; R = 100.0, ν = 0.1, κ = 0.1, U = 0.32 / H, kw...)
        N, L = H + 2, 2H
        ξ(i) = (i - 1.5) / H
        gβ = R * ν * U / H^2
        v(i) = U * ξ(i) * (1 - ξ(i)) * (6 + R * (1 - 2ξ(i)) / 12)
        wall(i, j) = i == 1 || i == N
        sim = Simulation(D2Q9(), (N, L); T = Float64, collision = TRT(ν = ν), solid = wall, force = zeros(N, L, 2),
                         velocity = (i, j) -> (0.0, v(i)), velocity_bc = (i, j) -> j == 1 ? (0.0, v(i)) : nothing,
                         density_bc = (i, j) -> j == L ? 1.0 : nothing, kw...)
        tf = ThermalFlow(sim; κ, Λ = 3 / 16, gravity = (0, -gβ), T_ref = 0.5, initial = (i, j) -> 1 - ξ(i),
                         wall_value = (i, j) -> i == 1 ? 1.0 : i == N ? 0.0 : nothing,
                         inflow = (i, j) -> j == 1 && !wall(i, j) ? 1 - ξ(i) : nothing,
                         outflow = (i, j) -> j == L && !wall(i, j) ? true : nothing)
        step!(tf, round(Int, 2 * H^2 / ν))
        u, θ = velocity(sim), temperature(tf)
        return (; u = maximum(abs(u[i, H, 2] - v(i)) for i in 2:N-1) / U, backflow = minimum(v, 2:N-1) < 0,
                θ = maximum(abs(θ[i, H] - 1 + ξ(i)) for i in 2:N-1), velocity = u)
    end

    @testset "mixed convection in a vertical channel: exact profile and order" begin
        r8, r16 = mixed_convection(8), mixed_convection(16)
        @test r16.backflow
        @test r16.u < 0.015
        @test r16.θ < 1e-3
        @test log2(r8.u / r16.u) > 1.7
        for kw in ((; outflow = AbsorbingOutflow()), (; outflow = ExtrapolatedOutflow()), (; outflow = AveragedOutflow()))
            @test mixed_convection(16; kw...).u < 0.015
        end
        @test mixed_convection(16; streaming = EsotericPull()).velocity ≈ r16.velocity atol = 1e-12
    end

    @testset "errors" begin
        dims = (12, 8)
        sim = forced_channel(dims, zeros(dims..., 2))
        ## a uniform force is refused at construction and in `set_force!`, with the way out
        @test_throws r"cannot be combined with a body force.*give it per node" forced_channel(dims, (1e-5, 0.0))
        @test_throws r"cannot be combined with a body force" set_force!(forced_channel(dims, (0, 0)), (1e-5, 0.0))
        ## a tuple given to a simulation with a per-node force is that force on every node
        @test all(==(1e-5), set_force!(sim, (1e-5, 1e-5)).force.F)
        step!(sim)
        for f in (() -> adjoint_gradient(sim, KineticEnergy(), 2), () -> forward_objective(sim, KineticEnergy(), 2),
                  () -> AdjointWorkspace(sim), () -> steady_adjoint(sim, KineticEnergy()))
            @test_throws r"open boundaries .* together with a per-node force" f()
        end
        poisson = PoissonSolver(sim; wall_value = (i, j) -> 0.0)
        ion = ScalarField(sim; κ = 0.05, initial = 1.0)
        @test_throws r"NernstPlanckPoisson does not support a Simulation with open boundaries" NernstPlanckPoisson(
            sim, (ion => 1,), poisson)
    end
end
