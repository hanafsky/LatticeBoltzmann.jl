# Collisions in moment space (regularized, recursive regularized).
# Included at the end of test/runtests.jl (uses `channel`, `profile`, `taylor_green_error`, `abc_error`).

using LatticeBoltzmann, Test
using LatticeBoltzmann: equilibrium, moments, collide, with_precision, guo_source, SVector
using LatticeBoltzmann: AbstractMomentCollision, to_moments, relax, from_moments
using LatticeBoltzmann: nonequilibrium_stress, stress_projection, hermite, hermite_coefficient
using LatticeBoltzmann: higher_basis, higher_coefficients, higher_part

const REGULARIZED = (Regularized, RecursiveRegularized)

@testset "collisions in moment space" begin
    ## Weighted inner product ⟨a, b⟩ = Σ_q w_q a_q b_q
    inner(lat, a, b) = sum(weights(lat, Float64) .* a .* b)
    ## A distribution moved away from equilibrium, with its density deviation and velocity
    function sample(lat, T; F = zero(SVector{spacedim(lat),T}))
        D, Q = spacedim(lat), nq(lat)
        feq = equilibrium(T(0.1), SVector{D,T}(ntuple(d -> T(0.02) * d, D)), lat)
        fl = ntuple(q -> feq[q] * (1 + T(0.01) * T(sin(q))), Q)
        return fl, moments(fl, lat, F)...
    end
    ## Stress Σ c c g (as a tuple of rows)
    stress(lat, g) = ntuple(a -> sum(g[q] * velocities(lat)[q][a] * velocities(lat)[q] for q in 1:nq(lat)),
                            spacedim(lat))

    @testset "constructor arguments" begin
        for Op in REGULARIZED
            @test Op <: AbstractMomentCollision
            @test viscosity(Op(ν = 0.1)) ≈ 0.1
            @test viscosity(Op(τ = 0.8)) ≈ 0.1
            @test_throws ArgumentError Op()
            @test_throws ArgumentError Op(ν = 0.1, τ = 0.8)
            @test with_precision(Float32, Op(ν = 1 // 10)) isa Op{Float32}
            sim = Simulation(D2Q9(), (8, 8); collision = Op(ν = 0.1), force = (1e-5, 0))
            @test sim.collision isa Op{Float32}
            @test isconcretetype(typeof(sim))
            @test sum(density(step!(sim, 3))) ≈ 64
        end
    end

    @testset "higher-order Hermite basis $(nameof(typeof(lat)))" for lat in LATTICES
        D, Q = spacedim(lat), nq(lat)
        c = velocities(lat)
        basis = [collect(higher_basis(lat, c[q], Float64)) for q in 1:Q]
        K = length(basis[1])
        φ = [[basis[q][k] for q in 1:Q] for k in 1:K]
        @test K == (lat isa D2Q9 ? 3 : lat isa D3Q19 ? 6 : 13)
        ## Orthogonal to polynomials of order 2 or lower (leaves mass, momentum and stress unchanged)
        low = [ones(Q), [[c[q][a] for q in 1:Q] for a in 1:D]...,
               [[c[q][a] * c[q][b] for q in 1:Q] for a in 1:D for b in a:D]...]
        @test all(abs(inner(lat, p, φ[k])) < 1e-15 for p in low, k in 1:K)
        ## Mutually orthogonal
        @test all(abs(inner(lat, φ[k], φ[l])) < 1e-15 for k in 1:K, l in 1:K if k != l)

        ## A distribution built from coefficients gives those coefficients back as its inner products with
        ## the basis functions
        ρ, u = 1.1, SVector{D,Float64}(ntuple(d -> 0.03 * d - 0.01, D))
        Π = stress(lat, [0.001 * sin(3q) for q in 1:Q])
        x = higher_coefficients(lat, ρ, Π, u)
        g = [weights(lat, Float64)[q] * sum(basis[q] .* x) for q in 1:Q]
        a(n) = hermite_coefficient(ρ, Π, u, n)
        target = if lat isa D3Q19
            pairs = LatticeBoltzmann.higher_pairs(lat)
            [[a(p[1]) + a(p[2]) for p in pairs]; [a(p[1]) - a(p[2]) for p in pairs]]
        else
            [a(n) for n in LatticeBoltzmann.higher_orders(lat)]
        end
        @test [sum(g .* φ[k]) for k in 1:K] ≈ target rtol = 1e-12
        if !(lat isa D3Q19)
            ## On orthogonal lattices the basis is the Hermite polynomials themselves
            orders = LatticeBoltzmann.higher_orders(lat)
            @test all(φ[k] == [hermite(c[q], orders[k], Float64) for q in 1:Q] for k in 1:K)
            index(::Val{n}) where {n} = n
            @test all(3 <= sum(index(n)) <= 4 && maximum(index(n)) <= 2 for n in orders) && allunique(orders)
        end
    end

    @testset "recursive formula for the Hermite coefficients" begin
        ## The D2Q9 formulas of Malaspinas (2015)
        ρ, u = 1.2, SVector(0.03, -0.05)
        Π = (SVector(0.004, -0.002), SVector(-0.002, 0.007))
        ux, uy = u
        Πxx, Πxy, Πyy = Π[1][1], Π[1][2], Π[2][2]
        @test hermite_coefficient(ρ, Π, u, Val((2, 1))) ≈ ρ * ux^2 * uy + 2ux * Πxy + uy * Πxx
        @test hermite_coefficient(ρ, Π, u, Val((1, 2))) ≈ ρ * ux * uy^2 + 2uy * Πxy + ux * Πyy
        axxy, axyy = 2ux * Πxy + uy * Πxx, 2uy * Πxy + ux * Πyy
        ## Fourth order by recursion from third order: a_xxyy = u_y a_xxy + u_x² Π_yy + 2 u_x u_y Π_xy
        @test hermite_coefficient(ρ, Π, u, Val((2, 2))) ≈
              ρ * ux^2 * uy^2 + uy * axxy + ux^2 * Πyy + 2ux * uy * Πxy
        @test hermite_coefficient(ρ, Π, u, Val((2, 2))) ≈
              ρ * ux^2 * uy^2 + ux * axyy + uy^2 * Πxx + 2ux * uy * Πxy
        ## 3D: a_xyz = u_x Π_yz + u_y Π_xz + u_z Π_xy,
        ## a_xxyz = u_z a_xxy + u_x² Π_yz + 2 u_x u_y Π_xz (a_xxy = 2 u_x Π_xy + u_y Π_xx)
        u3 = SVector(0.03, -0.05, 0.02)
        Π3 = (SVector(0.004, -0.002, 0.001), SVector(-0.002, 0.007, 0.003), SVector(0.001, 0.003, -0.005))
        @test hermite_coefficient(0.0, Π3, u3, Val((1, 1, 1))) ≈
              u3[1] * Π3[2][3] + u3[2] * Π3[1][3] + u3[3] * Π3[1][2]
        @test hermite_coefficient(0.0, Π3, u3, Val((2, 1, 1))) ≈
              u3[3] * (2u3[1] * Π3[1][2] + u3[2] * Π3[1][1]) + u3[1]^2 * Π3[2][3] +
              2u3[1] * u3[2] * Π3[1][3]
        @test hermite_coefficient(1.3, Π3, u3, Val((2, 0, 2))) ≈
              1.3 * u3[1]^2 * u3[3]^2 + u3[3]^2 * Π3[1][1] + u3[1]^2 * Π3[3][3] +
              4u3[1] * u3[3] * Π3[1][3]
    end

    @testset "conservation and stress relaxation $(nameof(typeof(lat))) $T $Op" for lat in LATTICES,
        T in (Float32, Float64), Op in REGULARIZED

        D, Q = spacedim(lat), nq(lat)
        c = velocities(lat)
        op = with_precision(T, Op(τ = 0.8))
        ## Tolerance tight enough that a missing body-force correction to the stress (about 1e-5) is
        ## caught even in single precision
        tol = T == Float32 ? 5.0f-7 : 1e-12
        for F in (zero(SVector{D,T}), SVector{D,T}(ntuple(d -> T(1e-3) / d, D)))
            fl, δρ, u = sample(lat, T; F)
            fo = collide(op, fl, δρ, u, lat, F)
            @test fo isa NTuple{Q,T}
            ## Mass is conserved; momentum grows by the body force
            @test sum(fo) ≈ sum(fl) rtol = 100eps(T)
            @test sum(fo[q] * c[q] for q in 1:Q) ≈ sum(fl[q] * c[q] for q in 1:Q) + F rtol = 100eps(T)
            ## The collision is the composition of its three stages
            Π = to_moments(op, fl, δρ, u, lat, F)
            Πo = relax(op, Π, δρ, u, lat, F)
            @test fo == from_moments(op, Πo, δρ, u, lat, F)
            ## Definition of the non-equilibrium stress: the second moment of g = f - f^eq + S/2
            feq = equilibrium(δρ, u, lat)
            S = ntuple(q -> sum(guo_source(u, F, lat, q)), Q)
            g = ntuple(q -> fl[q] - feq[q] + S[q] / 2, Q)
            @test all(isapprox.(Π, stress(lat, g); atol = tol))
            ## After collision g* = f* - f^eq - S/2, and the stress has relaxed by a factor (1 - ω)
            go = ntuple(q -> fo[q] - feq[q] - S[q] / 2, Q)
            @test all(isapprox.(stress(lat, go), map(r -> (1 - op.ω) * r, Π); atol = tol))
            if Op === Regularized
                ## After collision the non-equilibrium part is set by the stress alone (no higher-order part
                ## left)
                @test all(isapprox.(go, ntuple(q -> stress_projection(Πo, lat, q), Q); atol = tol))
            end
        end
    end

    @testset "BGK vs regularized vs recursive regularized $(nameof(typeof(lat)))" for lat in LATTICES
        D, Q = spacedim(lat), nq(lat)
        T = Float64
        F = SVector{D,T}(ntuple(d -> 1e-3 / d, D))
        bgk, reg, rr = (with_precision(T, Op(τ = 0.7)) for Op in (BGK, Regularized, RecursiveRegularized))
        ## For a distribution whose non-equilibrium part is stress only (the first-order Chapman-Enskog
        ## form), regularized matches BGK
        δρ, u = 0.05, SVector{D,T}(ntuple(d -> 0.03 * d - 0.02, D))
        Π = stress(lat, [0.001 * sin(3q) for q in 1:Q])
        fl = ntuple(q -> equilibrium(δρ, u, lat, q) + stress_projection(Π, lat, q) -
                         sum(guo_source(u, F, lat, q)) / 2, Q)
        δρl, ul = moments(fl, lat, F)
        @test δρl ≈ δρ && ul ≈ u
        @test collect(collide(reg, fl, δρl, ul, lat, F)) ≈ collect(collide(bgk, fl, δρl, ul, lat, F)) rtol = 1e-12
        ## For a general distribution they differ
        fl2, δρ2, u2 = sample(lat, T; F)
        @test !isapprox(collect(collide(reg, fl2, δρ2, u2, lat, F)), collect(collide(bgk, fl2, δρ2, u2, lat, F));
                        rtol = 1e-6)
        ## At zero velocity the higher-order coefficients vanish and recursive regularized matches regularized
        fl0 = ntuple(q -> 0.01 * (sin(q) + sin(LatticeBoltzmann.opposite(q))), Q)
        δρ0, u0 = moments(fl0, lat, zero(F))
        @test all(abs.(u0) .< 1e-16)
        @test collect(collide(rr, fl0, δρ0, u0, lat, zero(F))) ≈
              collect(collide(reg, fl0, δρ0, u0, lat, zero(F))) rtol = 1e-13
        ## With a velocity they differ, and the difference has no moments of order 2 or lower
        d = collect(collide(rr, fl2, δρ2, u2, lat, F)) .- collect(collide(reg, fl2, δρ2, u2, lat, F))
        @test maximum(abs, d) > 1e-8
        @test abs(sum(d)) < 1e-16
        @test all(abs.(sum(d[q] * velocities(lat)[q] for q in 1:Q)) .< 1e-16)
        @test all(maximum(abs, r) < 1e-16 for r in stress(lat, d))
        ## The higher-order moments of the difference equal the post-collision coefficients ρ u^n + (the
        ## non-equilibrium coefficients built from the relaxed stress) (checks that the density deviation,
        ## body force and relaxation rate enter correctly)
        Πo = relax(rr, to_moments(rr, fl2, δρ2, u2, lat, F), δρ2, u2, lat, F)
        a(n) = hermite_coefficient(1 + δρ2, Πo, u2, n)
        pairs = lat isa D3Q19 ? LatticeBoltzmann.higher_pairs(lat) : ()
        target = lat isa D3Q19 ? [[a(p[1]) + a(p[2]) for p in pairs]; [a(p[1]) - a(p[2]) for p in pairs]] :
                 [a(n) for n in LatticeBoltzmann.higher_orders(lat)]
        basis = [collect(higher_basis(lat, velocities(lat)[q], T)) for q in 1:Q]
        @test [sum(d[q] * basis[q][k] for q in 1:Q) for k in eachindex(target)] ≈ target rtol = 1e-10
        @test all(abs(t) > 1e-9 for t in target)
    end

    @testset "RecursiveRegularized initial distributions $(nameof(typeof(lat)))" for lat in LATTICES
        D, Q = spacedim(lat), nq(lat)
        dims = ntuple(_ -> 6, D)
        ## A uniform oblique flow (no body force) is a fixed point of the collision: stepping leaves the
        ## distributions unchanged
        U = ntuple(d -> 0.03 * d, D)
        sim = Simulation(lat, dims; collision = RecursiveRegularized(τ = 0.8), T = Float64,
                         density = 1.05, velocity = (I...) -> U)
        f0 = copy(sim.f)
        fl = ntuple(q -> f0[ntuple(_ -> 2, D)..., q], Q)
        @test collect(collide(sim.collision, fl, moments(fl, lat, sim.force)..., lat, sim.force)) ≈
              collect(fl) atol = 1e-15
        @test Array(step!(sim, 3).f) ≈ f0 atol = 1e-15
        ## The second-order equilibrium distribution alone is not a fixed point (higher-order terms are
        ## needed)
        feq = equilibrium(0.05, SVector{D,Float64}(U), lat)
        @test maximum(abs, collect(fl) .- collect(feq)) > 1e-6

        ## Non-uniform flow: the difference from the Regularized initial distributions is the higher-order
        ## term built from their stress and velocity
        ρ0 = (I...) -> 1 + 0.01 * cos(2π * I[1] / 6)
        u0 = (I...) -> ntuple(d -> 0.02 * sin(2π * (I[1] + d * I[end]) / 6), D)
        make(Op) = Simulation(lat, dims; collision = Op(τ = 0.8), T = Float64, density = ρ0, velocity = u0)
        fr, frr = make(Regularized).f, make(RecursiveRegularized).f
        zeroF = zero(SVector{D,Float64})
        for I in (CartesianIndex(ntuple(_ -> 2, D)), CartesianIndex(ntuple(d -> d + 1, D)))
            flr = ntuple(q -> fr[I, q], Q)
            δρ, u = moments(flr, lat, zeroF)
            x = higher_coefficients(lat, 1 + δρ, nonequilibrium_stress(flr, δρ, u, lat, zeroF), u)
            @test [frr[I, q] - fr[I, q] for q in 1:Q] ≈ [higher_part(lat, x, q) for q in 1:Q] atol = 1e-14
            @test maximum(abs, x) > 1e-6
        end
    end

    @testset "Poiseuille τ = 7/8 $(nameof(typeof(lat))) $Op" for lat in LATTICES, Op in REGULARIZED
        ## Non-equilibrium components not projected onto the stress are discarded with relaxation rate 1.
        ## This corresponds to TRT with an antisymmetric relaxation time of 1, so at τ = 7/8, where
        ## (τ - 1/2)(1 - 1/2) = 3/16, the parabolic profile is reproduced to rounding error.
        ## RecursiveRegularized rebuilds the higher-order non-equilibrium components from the stress
        ## (a_xxy = 2 u_x Π_xy is not zero), but gives the same result for this flow
        n, umax, op = 18, 0.05, Op(τ = 7 / 8)
        H, ν = n - 2, viscosity(op)
        g = 8ν * umax / H^2
        sim = channel(lat, n; collision = op, force = (g, ntuple(_ -> 0, spacedim(lat) - 1)...), T = Float64)
        step!(sim, 12_000)
        y = (2:n-1) .- 1.5
        @test maximum(abs, profile(sim) .- @. g / (2ν) * y * (H - y)) / umax < 1e-10
        @test sum(density(sim)[.!issolid(sim)]) ≈ count(!, issolid(sim))
    end

    @testset "Poiseuille, second-order convergence $Op" for Op in REGULARIZED
        ## For τ ≠ 7/8 the wall location shifts, and the error falls with the square of the grid spacing
        errs = map((10, 18, 34)) do n
            H, umax, op = n - 2, 0.05, Op(τ = 0.8)
            ν = viscosity(op)
            g = 8ν * umax / H^2
            sim = channel(D2Q9(), n; collision = op, force = (g, 0), T = Float64)
            step!(sim, 60 * H^2)
            y = (2:n-1) .- 1.5
            maximum(abs, profile(sim) .- @. g / (2ν) * y * (H - y)) / umax
        end
        @test 1e-4 < errs[3] < errs[1] < 1e-2
        @test 3.9 < errs[1] / errs[2] < 4.1
        @test 3.9 < errs[2] / errs[3] < 4.1
    end

    @testset "decaying Taylor-Green vortex $Op" for Op in REGULARIZED
        ## Same diffusive scaling as test/validation.jl (ν fixed, u0 ∝ 1/N, number of steps ∝ N²)
        op = Op(ν = 0.05)
        ν = viscosity(op)
        tg(N; kwargs...) = taylor_green_error(N; ν, u0 = 0.16 / N, nsteps = N^2 ÷ 4, collision = op, kwargs...)
        plain = map(N -> tg(N; nonequilibrium = false), (16, 32, 64))
        @test plain[1] < 5e-2
        @test 3.9 < plain[1] / plain[2] < 4.1
        @test 3.9 < plain[2] / plain[3] < 4.1
        errs = map(tg, (32, 64, 128))
        @test errs[1] < plain[2] / 2
        @test errs[2] < plain[3] / 2
        @test 3.4 < errs[1] / errs[2] < 4.6
        @test 3.8 < errs[2] / errs[3] < 4.3

        ## The viscosity is as given: the kinetic energy decays as exp(-4νk²t)
        N, u0 = 64, 0.16 / 64
        k = 2π / N
        sim = Simulation(D2Q9(), (N, N); collision = op, T = Float64,
                         density = (i, j) -> taylor_green(N, u0, ν, i, j, 0).ρ,
                         velocity = (i, j) -> (taylor_green(N, u0, ν, i, j, 0).u, taylor_green(N, u0, ν, i, j, 0).v))
        e0 = sum(abs2, velocity(sim))
        nsteps = N^2 ÷ 4
        νeff = -log(sum(abs2, velocity(step!(sim, nsteps))) / e0) / (4 * k^2 * nsteps)
        @test νeff ≈ ν rtol = 5e-4
    end

    @testset "ABC flow, second-order convergence $(nameof(typeof(lat))) $Op" for lat in (D3Q19(), D3Q27()),
        Op in REGULARIZED
        op = Op(ν = 0.05)
        err(N; kwargs...) = abc_error(lat, N; ν = viscosity(op), u0 = 0.08 / N, nsteps = N^2 ÷ 4,
                                      collision = op, kwargs...)
        e16, e32 = err(16), err(32)
        @test e32 < 2e-3
        @test 3.4 < e16 / e32 < 4.4
        @test err(16; streaming = EsotericPull()) ≈ e16 rtol = 1e-8
    end

    @testset "EsotericPull matches TwoGrid $(nameof(typeof(lat))) $Op U = $U" for lat in LATTICES,
        Op in REGULARIZED, U in (0.0, 0.05)

        ## Same setup as for BGK and TRT in test/runtests.jl: a channel with an obstacle, a body force, a
        ## moving wall, non-uniform initial fields
        D, n = spacedim(lat), 12
        dims = (ntuple(d -> 6 + d, D - 1)..., n)
        solid = (I...) -> I[end] == 1 || I[end] == n || sum(abs2, I .- 5) < 5
        make(streaming) = Simulation(lat, dims; collision = Op(τ = 0.8), T = Float64, streaming, solid,
            force = ntuple(d -> d == 1 ? 1e-4 : -2e-5, D),
            wall_velocity = (I...) -> ntuple(d -> d == 1 && I[end] == n ? U : 0.0, D),
            density = (I...) -> 1 + 0.01 * sin(I[1]),
            velocity = (I...) -> ntuple(d -> 0.01 * cos(I[1] + d), D))
        a, b = make(TwoGrid()), make(EsotericPull())
        for nsteps in (0, 1, 2, 7, 40)
            step!(a, nsteps - a.nsteps)
            step!(b, nsteps - b.nsteps)
            @test velocity(b) ≈ velocity(a) rtol = 1e-12
            @test density(b) ≈ density(a) rtol = 1e-13
        end
    end

    @testset "fields right after construction are the given initial fields $Op" for Op in REGULARIZED
        N, k = 16, 2π / 16
        ρ0 = (i, j) -> 1 + 0.01 * cos(k * (i - 1))
        u0 = (i, j) -> (0.02 * sin(k * (j - 1)), 0.01 * cos(k * (i - 1)))
        for nonequilibrium in (true, false)
            sim = Simulation(D2Q9(), (N, N); collision = Op(ν = 0.1), T = Float64, force = (1e-3, -2e-3),
                             density = ρ0, velocity = u0, nonequilibrium)
            @test density(sim) ≈ [ρ0(i, j) for i in 1:N, j in 1:N] rtol = 1e-13
            u = velocity(sim)
            @test u[:, :, 1] ≈ [u0(i, j)[1] for i in 1:N, j in 1:N] rtol = 1e-12
            @test u[:, :, 2] ≈ [u0(i, j)[2] for i in 1:N, j in 1:N] rtol = 1e-12
        end
    end

    @testset "open boundaries and interpolated bounce-back $Op" for Op in REGULARIZED
        ## A cylinder in a channel with a velocity inlet and a density outlet. Checks that the operator can be
        ## called from the open-boundary and interpolated bounce-back kernels. The steady drag agrees with TRT
        ## within a few % (not exactly, since the wall location is treated differently)
        nx, ny, umax = 48, 22, 0.03
        H = ny - 2
        wall(i, j) = j == 1 || j == ny
        inflow(i, j) = i == 1 && !wall(i, j) ? (4umax * (j - 1.5) * (H - (j - 1.5)) / H^2, 0.0) : nothing
        outflow(i, j) = i == nx && !wall(i, j) ? 1.0 : nothing
        function drag(collision)
            sim = Simulation(D2Q9(), (nx, ny); collision, T = Float64, solid = wall,
                             shape = Sphere((16.3, 11.2), 3.4), velocity_bc = inflow, density_bc = outflow)
            @test sim.open_boundaries && !isempty(sim.qw)
            step!(sim, 6000)
            @test all(isfinite, velocity(sim))
            body = [8 < i < 26 && 3 < j < 20 for i in 1:nx, j in 1:ny] .& issolid(sim)
            return wall_force(sim, body)[1]
        end
        Fx, Fref = drag(Op(ν = 0.05)), drag(TRT(ν = 0.05))
        @test Fx > 0
        @test Fx ≈ Fref rtol = 5e-2
    end

    @testset "Float32 $Op" for Op in REGULARIZED
        n, umax, op = 18, 0.05, Op(τ = 7 / 8)
        H, ν = n - 2, viscosity(op)
        g = 8ν * umax / H^2
        sim = channel(D2Q9(), n; collision = op, force = (g, 0))
        step!(sim, 12_000)
        @test eltype(velocity(sim)) == Float32
        y = (2:n-1) .- 1.5
        @test maximum(abs, profile(sim) .- @. g / (2ν) * y * (H - y)) / umax < 1e-4

        ## Rounding error does not grow at low flow speed: measured as the difference from the same run in
        ## double precision
        N, k = 32, 2π / 32
        tg(T, u0) = Float64.(velocity(step!(Simulation(D2Q9(), (N, N); collision = Op(ν = 0.05), T,
            velocity = (i, j) -> (-u0 * cos(k * (i - 1)) * sin(k * (j - 1)),
                                  u0 * sin(k * (i - 1)) * cos(k * (j - 1)))), N^2 ÷ 4)))
        for u0 in (1e-2, 1e-4)
            u32, u64 = tg(Float32, u0), tg(Float64, u0)
            @test sqrt(sum(abs2, u32 .- u64) / sum(abs2, u64)) < 1e-4
        end
    end
end
