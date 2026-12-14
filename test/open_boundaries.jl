# Open boundaries (velocity inlet, density outlet). Compared with the analytic Poiseuille flow in a channel.
using LatticeBoltzmann, Test
using LatticeBoltzmann: open_boundary, open_flag, equilibrium, sdot, SVector

@testset "open boundaries" begin
    profile(y, H, umax) = 4umax * y * (H - y) / H^2

    ## Walls at both ends of the last axis, flow along the first axis. Returns the velocity and density
    ## errors (divided by umax and Δρ)
    function channel(lattice, nx, n; ν = 0.1, umax = 0.02, inlet = :velocity, nsteps, kwargs...)
        D = spacedim(lattice)
        H, L = n - 2, nx - 1
        dims = ntuple(d -> d == 1 ? nx : d == D ? n : 3, D)
        Δρ = 3 * 8ν * umax / H^2 * L
        wall(I...) = I[D] == 1 || I[D] == n
        vbc(I...) = inlet == :velocity && I[1] == 1 && !wall(I...) ?
                    ntuple(d -> d == 1 ? profile(I[D] - 1.5, H, umax) : 0.0, D) : nothing
        ρbc(I...) = wall(I...) ? nothing :
                    I[1] == nx ? 1.0 : (inlet == :density && I[1] == 1) ? 1 + Δρ : nothing
        sim = Simulation(lattice, dims; collision = BGK(ν = ν), T = Float64, solid = wall,
                         velocity_bc = vbc, density_bc = ρbc, kwargs...)  # kwargs take precedence
        step!(sim, nsteps)
        u, ρ = velocity(sim), density(sim)
        ux = u[ntuple(d -> d == 1 ? nx ÷ 2 : d == D ? (2:n-1) : 2, D)..., 1]
        err = maximum(abs, ux .- [profile(j - 1.5, H, umax) for j in 2:n-1]) / umax
        ρline = ρ[ntuple(d -> d == 1 ? (1:nx) : d == D ? n ÷ 2 : 2, D)...]
        perr = maximum(abs, ρline .- [1 + Δρ * (nx - i) / L for i in 1:nx]) / Δρ
        return (; err, perr, sim, u, ρ)
    end

    @testset "channel $(nameof(typeof(lat))) $inlet" for lat in (D2Q9(), D3Q19(), D3Q27()),
        inlet in (:velocity, :density)

        r = channel(lat, 17, 10; inlet, nsteps = 4000)
        @test r.sim.open_boundaries
        @test r.err < 2e-2
        @test r.perr < 4e-2
        @test all(isfinite, r.u)
        ## The prescribed values are not overwritten
        D = spacedim(lat)
        out = ntuple(d -> d == 1 ? 17 : d == D ? (2:9) : 2, D)
        @test all(==(1.0), r.ρ[out...])
        ## Two-grid and esoteric pull give the same result (after an even and an odd number of steps)
        for nsteps in (40, 41)
            a = channel(lat, 17, 10; inlet, nsteps)
            b = channel(lat, 17, 10; inlet, nsteps, streaming = EsotericPull())
            @test b.u ≈ a.u rtol = 1e-10
            @test b.ρ ≈ a.ρ rtol = 1e-12
        end
    end

    ## The boundary reconstruction itself. Tests the single-node function directly
    @testset "open_boundary $(nameof(typeof(lat))) $T" for lat in (D2Q9(), D3Q19(), D3Q27()),
        T in (Float32, Float64)

        D, Q = spacedim(lat), nq(lat)
        c = velocities(lat)
        tol = T == Float32 ? 2f-5 : 1e-12
        ## Use every axis direction (positive and negative) as the normal
        for qn in 2:Q
            sum(abs, c[qn]) == 1 || continue
            n = c[qn]
            fl = ntuple(q -> T(0.01) * T(sin(3q + qn)), Q)
            ub = SVector{D,T}(ntuple(d -> T(0.02) * cos(d + qn), D))
            δρb = T(0.003)
            for (kind, name) in ((0x02, :velocity), (0x03, :density))
                t = open_flag(kind, qn)
                freg, δρ, v = open_boundary(fl, t, ub, δρb, lat)
                @test freg isa NTuple{Q,T}
                ## The moments of the reconstructed distributions match the returned density and velocity
                @test sum(freg) ≈ δρ atol = tol
                j = sum(freg[q] * c[q] for q in 1:Q)
                @test j ≈ (1 + δρ) * v atol = tol
                if name == :velocity
                    @test v == ub
                else
                    @test δρ == δρb
                    ## The tangential velocity is zero
                    @test v ≈ sdot(v, n) * n atol = tol
                end
                ## Mass relation: the outgoing flux is determined by the known distributions
                S = sum(q -> sdot(c[q], n) == 0 ? fl[q] : sdot(c[q], n) < 0 ? 2fl[q] : zero(T), 1:Q)
                @test (1 + δρ) * (1 - sdot(v, n)) ≈ 1 + S atol = tol
                ## Independent of the values for directions coming from outside the domain
                fl2 = ntuple(q -> sdot(c[q], n) > 0 ? fl[q] + T(0.5) : fl[q], Q)
                @test all(open_boundary(fl2, t, ub, δρb, lat)[1] .== freg)
                ## An equilibrium distribution in gives the equilibrium distribution back (no non-equilibrium
                ## part is created)
                feq = equilibrium(δρ, v, lat)
                @test collect(open_boundary(feq, t, v, δρ, lat)[1]) ≈ collect(feq) atol = tol
            end
        end
        ## Even in single precision the normal velocity is recovered from a small density difference (no
        ## cancellation)
        fl0 = ntuple(_ -> zero(T), Q)
        _, _, v = open_boundary(fl0, open_flag(0x03, 2), zero(SVector{D,T}), T(1e-7), lat)
        @test sdot(v, c[2]) ≈ T(1e-7) rtol = 1e-4
    end

    @testset "second-order convergence" begin
        ## Lower the flow speed in proportion to the grid spacing so that the compressibility error shrinks
        ## too
        e = map((8, 16)) do H
            channel(D2Q9(), 2H + 1, H + 2; umax = 0.02 * 8 / H, nsteps = 300 * H^2)
        end
        @test 3.4 < e[1].err / e[2].err < 4.4
        @test 3.4 < e[1].perr / e[2].perr < 4.6
    end

    @testset "TRT" begin
        r = channel(D2Q9(), 17, 10; nsteps = 4000, collision = TRT(ν = 0.1))
        @test r.err < 2e-2
        @test r.perr < 4e-2
    end

    @testset "Float32" begin
        r = channel(D2Q9(), 17, 10; nsteps = 4000, T = Float32)
        @test eltype(r.u) == Float32
        @test r.err < 2e-2
    end

    ## Issue #79: a density outlet leaves a period-2 mode (eigenvalue about -1 + 1e-8) bound to the outlet.
    ## Started from rest its amplitude stays at 30% of max|f|, so the one-step change never drops below tol
    ## in plain time stepping. steady_state! averages two consecutive steps to remove it.
    @testset "steady_state! with a density outlet $(nameof(typeof(op))) $T" for
            op in (TRT(ν = 0.03), BGK(ν = 0.03), Regularized(ν = 0.03)), T in (Float64, Float32)

        nx, n, umax = 21, 10, 0.075
        H = n - 2
        wall(i, j) = j == 1 || j == n
        inflow(j) = 4umax * (j - 1.5) * (H - (j - 1.5)) / H^2
        make() = Simulation(D2Q9(), (nx, n); collision = op, T, solid = wall,
                            velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (inflow(j), 0.0) : nothing,
                            density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing)
        tol = T == Float64 ? 1e-10 : 1e-5
        sim = make()
        s = steady_state!(sim; tol, maxsteps = 20_000)
        @test s.converged && s.residual <= tol && s.steps < 10_000
        ## The returned state is a fixed point of one step (no period-2 component left)
        f = copy(sim.f)
        step!(sim)
        @test maximum(abs, sim.f .- f) <= 2tol * maximum(abs, f)
        ## Precondition of this test: plain time stepping over the same number of steps still oscillates.
        ## (If the outlet condition itself is changed to damp the mode, drop this check.)
        plain = make()
        step!(plain, s.steps)
        @test maximum(abs, plain.f .- plain.ftmp) > 0.1 * maximum(abs, plain.f)
        if op isa TRT
            u = velocity(sim)
            @test maximum(abs, u[nx ÷ 2, 2:n-1, 1] .- inflow.(2:n-1)) < 2e-2 * umax
            ## At the outlet column the oscillation from the start shifts the time-averaged flow: the
            ## steady state has 1.73e-2 here, the average of two steps of plain stepping 1.81e-2 (measured)
            @test maximum(abs, u[nx, 2:n-1, 1] .- inflow.(2:n-1)) < 1.77e-2 * umax
        end
    end

    @testset "argument checks" begin
        wall(i, j) = j == 1 || j == 6
        ## No normal can be determined: an isolated open-boundary node inside the fluid
        @test_throws ArgumentError Simulation(D2Q9(), (8, 6); collision = BGK(ν = 0.1), solid = wall,
            density_bc = (i, j) -> (i, j) == (4, 3) ? 1.0 : nothing)
        ## Both on the same node
        @test_throws ArgumentError Simulation(D2Q9(), (8, 6); collision = BGK(ν = 0.1), solid = wall,
            velocity_bc = (i, j) -> i == 1 ? (0.01, 0.0) : nothing,
            density_bc = (i, j) -> i == 1 || i == 8 ? 1.0 : nothing)
        ## Conditions given on solid nodes are ignored
        sim = Simulation(D2Q9(), (8, 6); collision = BGK(ν = 0.1), solid = wall,
            velocity_bc = (i, j) -> i == 1 ? (0.01, 0.0) : nothing,
            density_bc = (i, j) -> i == 8 ? 1.0 : nothing)
        @test issolid(sim) == [wall(i, j) for i in 1:8, j in 1:6]
        ## A body force together with open boundaries, and a moving wall touching an open boundary, are
        ## rejected
        ok = (velocity_bc = (i, j) -> i == 1 ? (0.01, 0.0) : nothing,
              density_bc = (i, j) -> i == 8 ? 1.0 : nothing)
        @test_throws ArgumentError Simulation(D2Q9(), (8, 6); collision = BGK(ν = 0.1), solid = wall,
            force = (1e-6, 0), ok...)
        @test_throws ArgumentError Simulation(D2Q9(), (8, 6); collision = BGK(ν = 0.1), solid = wall,
            wall_velocity = (i, j) -> j == 6 ? (0.01, 0.0) : (0.0, 0.0), ok...)
        ## Fluid diagonally behind the opening: rejected by the outside check
        @test_throws ArgumentError Simulation(D2Q9(), (8, 7); collision = BGK(ν = 0.1),
            solid = (i, j) -> j == 1 || j == 7 || (i == 1 && j == 5) || (i == 8 && j in 2:4),
            density_bc = (i, j) -> i == 1 && j in 2:4 ? 1.0 : nothing)
        ## Without open boundaries the usual code path is taken
        @test !Simulation(D2Q9(), (8, 6); collision = BGK(ν = 0.1), solid = wall).open_boundaries
    end
end
