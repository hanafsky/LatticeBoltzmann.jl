# Central-moment and cumulant collisions.
# Included at the end of test/runtests.jl (uses `channel`, `profile`, `taylor_green`, `taylor_green_error`,
# `abc_error`).

using LatticeBoltzmann, Test
using LatticeBoltzmann: equilibrium, moments, collide, with_precision, SVector
using LatticeBoltzmann: AbstractMomentCollision, to_moments, relax, from_moments
using LatticeBoltzmann: tensor_order, lattice_order, tensor_digits, to_cumulants, from_cumulants
using LatticeBoltzmann: sweeps, to_raw, from_raw, nonequilibrium_stress

const CENTRAL = (CentralMoment, Cumulant)
const TENSOR_LATTICES = (D2Q9(), D3Q27())

# Reference values computed independently of the implementation -----------------------------------

# Multi-index of position p (in tensor-product order)
multi_indices(D) = [tensor_digits(p, Val(D)) for p in 1:3^D]

# Central moment `Σ f Π (c - u)^n` of the distribution `f` (weights not subtracted) about the point `u`
central_moment(f, lat, u, n) =
    sum(f[q] * prod((velocities(lat)[q] .- u) .^ n) for q in 1:nq(lat))

# Likewise, the central Hermite moment (the 1D polynomials are 1, ξ, ξ² - 1/3)
function central_hermite(f, lat, u, n)
    H(ξ, m) = m == 0 ? one(ξ) : m == 1 ? ξ : ξ^2 - 1 // 3
    return sum(f[q] * prod(H.(velocities(lat)[q] .- u, n)) for q in 1:nq(lat))
end

# From the definition of the cumulants (expansion coefficients of the log of the moment generating
# function), computed with the recurrence
#   μ_n = Σ_{j ≤ n - e} binom(n - e, j) κ_{j + e} μ_{n - e - j}
# (`e` is the unit vector along a direction in which `n` has a positive component; these are the
# coefficients of ∂M = ∂K M, the derivative of M = exp(K)).
# Returns a dictionary of the density-normalized cumulants `κ_n`. The `C_n` of Geier et al. (2015) is `ρ κ_n`.
function reference_cumulants(f, lat, u)
    D = spacedim(lat)
    ρ = sum(f)
    index = multi_indices(D)
    μ = Dict(n => central_moment(f, lat, u, n) / ρ for n in index)
    κ = Dict{NTuple{D,Int},typeof(ρ)}()
    for n in sort(index; by = sum)
        sum(n) == 0 && continue
        e = findfirst(>(0), n)
        m = ntuple(d -> n[d] - (d == e), D)
        s = zero(ρ)
        for j in index
            (all(j .<= m) && j != m) || continue
            s += prod(binomial.(m, j)) * κ[ntuple(d -> j[d] + (d == e), D)] * μ[m.-j]
        end
        κ[n] = μ[n] - s
    end
    return κ
end

@testset "central moment and cumulant" begin
    ## A distribution moved away from equilibrium (weights subtracted), with its density deviation and
    ## velocity
    function sample(lat, T; F = zero(SVector{spacedim(lat),T}), amplitude = T(0.01))
        D, Q = spacedim(lat), nq(lat)
        feq = equilibrium(T(0.1), SVector{D,T}(ntuple(d -> T(0.02) * d, D)), lat)
        fl = ntuple(q -> feq[q] + amplitude * weights(lat, T)[q] * T(sin(3q)), Q)
        return fl, moments(fl, lat, F)...
    end
    full(lat, fl) = collect(fl) .+ collect(weights(lat, eltype(fl)))

    @testset "constructor arguments" begin
        for Op in CENTRAL
            @test Op <: AbstractMomentCollision
            @test viscosity(Op(ν = 0.1)) ≈ 0.1
            @test viscosity(Op(τ = 0.8)) ≈ 0.1
            @test_throws ArgumentError Op()
            @test_throws ArgumentError Op(ν = 0.1, τ = 0.8)
            @test_throws ArgumentError Op(ν = 0.1, ωb = 2)
            @test_throws ArgumentError Op(ν = 0.1, ωh = 0)
            op = Op(ν = 0.1)
            @test op.ωb == op.ωh == 1
            @test Op(ν = 1 // 10, ωb = 1.5, ωh = 0.5) isa Op{Float64}
            @test Op(τ = 0.8f0) isa Op{Float32}
            @test with_precision(Float32, Op(ν = 1 // 10, ωb = 1.5)) === Op{Float32}(1 / 0.8f0, 1.5f0, 1.0f0)
            for lat in TENSOR_LATTICES
                D = spacedim(lat)
                sim = Simulation(lat, ntuple(_ -> 6, D); collision = Op(ν = 0.1),
                                 force = ntuple(d -> d == 1 ? 1e-5 : 0, D))
                @test sim.collision isa Op{Float32}
                @test isconcretetype(typeof(sim))
                @test sum(density(step!(sim, 3))) ≈ 6^D
            end
            ## Lattices whose velocity set is not a tensor product are rejected at construction
            @test_throws ArgumentError Simulation(D3Q19(), (6, 6, 6); collision = Op(ν = 0.1))
            @test_throws ArgumentError Simulation(D3Q19(), (6, 6, 6); collision = Op(ν = 0.1),
                                                  streaming = EsotericPull())
        end
    end

    @testset "tensor-product order $(nameof(typeof(lat)))" for lat in TENSOR_LATTICES
        D, Q = spacedim(lat), nq(lat)
        t, l = tensor_order(lat), lattice_order(lat)
        @test sort(collect(t)) == 1:Q
        @test all(l[t[p]] == p for p in 1:Q)
        @test all(Tuple(velocities(lat)[t[p]]) == tensor_digits(p, Val(D)) .- 1 for p in 1:Q)
    end

    @testset "transform to moments $(nameof(typeof(lat)))" for lat in TENSOR_LATTICES
        D, Q = spacedim(lat), nq(lat)
        T = Float64
        op = with_precision(T, CentralMoment(τ = 0.8))
        index = multi_indices(D)
        for F in (zero(SVector{D,T}), SVector{D,T}(ntuple(d -> 1e-3 / d, D)))
            fl, δρ, u = sample(lat, T; F)
            m = to_moments(op, fl, δρ, u, lat, F)
            @test m isa NTuple{Q,T}
            ## Central Hermite moments as defined (from the distribution with the weights added). Orders 0
            ## and 1 are set to zero
            f = full(lat, fl)
            for p in 1:Q
                ref = sum(index[p]) < 2 ? 0.0 : central_hermite(f, lat, u, index[p])
                @test m[p] ≈ ref atol = 1e-15
            end
            ## The first-order central moment is -F/2 (the velocity includes half the body force)
            @test [central_moment(f, lat, u, ntuple(d -> Int(d == a), D)) for a in 1:D] ≈ -F / 2 atol = 1e-15
            ## Inverse transform. Order 0 becomes δρ and order 1 +F/2, so the momentum grows by F
            h = from_moments(op, m, δρ, u, lat, F)
            c = velocities(lat)
            @test sum(h) ≈ sum(fl) rtol = 1e-13
            @test sum(h[q] * c[q] for q in 1:Q) ≈ sum(fl[q] * c[q] for q in 1:Q) + F rtol = 1e-12
            if iszero(F)
                @test collect(h) ≈ collect(fl) atol = 1e-16
            end
            ## Round trip through the plain central moments. The deviation from equilibrium is
            ## κ_n - ρ Π (1, 0, 1/3)[n_d]
            raw = sweeps(to_raw, m, u)
            @test collect(sweeps(from_raw, raw, u)) ≈ collect(m) atol = 1e-17
            if iszero(F)
                for p in 1:Q
                    sum(index[p]) < 2 && continue
                    eq = (1 + δρ) * prod(n -> (1, 0, 1 // 3)[n+1], index[p])
                    @test raw[p] ≈ central_moment(f, lat, u, index[p]) - eq atol = 1e-15
                end
            end
        end
        ## The state at rest gives exactly zero
        zero_h = ntuple(_ -> 0.0, Q)
        @test all(iszero, to_moments(op, zero_h, 0.0, zero(SVector{D,T}), lat, zero(SVector{D,T})))
    end

    @testset "no cancellation in single precision $(nameof(typeof(lat)))" for lat in TENSOR_LATTICES
        ## Even for a small deviation from equilibrium, the error in the moments shrinks in proportion to
        ## the deviation (subtracting quantities of order `1/9` would make the error level off near 1e-8)
        D, Q = spacedim(lat), nq(lat)
        for (amplitude, U) in ((1e-2, 0.05), (1e-5, 1e-3))
            u64 = SVector{D,Float64}(ntuple(d -> U * d / D, D))
            feq = equilibrium(amplitude, u64, lat)
            fl64 = ntuple(q -> feq[q] + amplitude * weights(lat, Float64)[q] * sin(3q), Q)
            fl32 = Float32.(fl64)
            zeroF = zero(SVector{D,Float32})
            δρ32, u32 = moments(fl32, lat, zeroF)
            ref = Float64.(fl32)
            δρ64, uref = moments(ref, lat, zero(SVector{D,Float64}))
            scale = maximum(abs, fl64)
            for Op in CENTRAL
                op32, op64 = with_precision(Float32, Op(τ = 0.6, ωh = 0.5)), with_precision(Float64, Op(τ = 0.6, ωh = 0.5))
                m32 = to_moments(op32, fl32, δρ32, u32, lat, zeroF)
                m64 = to_moments(op64, ref, δρ64, uref, lat, zero(SVector{D,Float64}))
                @test maximum(abs, m32 .- m64) < 20 * eps(Float32) * scale
                h32 = collide(op32, fl32, δρ32, u32, lat, zeroF)
                h64 = collide(op64, ref, δρ64, uref, lat, zero(SVector{D,Float64}))
                @test maximum(abs, h32 .- h64) < 50 * eps(Float32) * scale
            end
        end
    end

    @testset "cumulant formulas $(nameof(typeof(lat)))" for lat in TENSOR_LATTICES
        D, Q = spacedim(lat), nq(lat)
        index = multi_indices(D)
        op = with_precision(Float64, Cumulant(τ = 0.8))
        zeroF = zero(SVector{D,Float64})
        ## Distributions far from equilibrium (so that the product terms matter)
        for amplitude in (0.05, 0.5)
            fl, δρ, u = sample(lat, Float64; amplitude)
            ρ = 1 + δρ
            m = to_moments(op, fl, δρ, u, lat, zeroF)
            c = to_cumulants(m, 1 / ρ)
            κ = reference_cumulants(full(lat, fl), lat, u)
            for p in 1:Q
                n = index[p]
                sum(n) < 2 && continue
                ## Only the second-order diagonal components have the equilibrium value ρ/3 subtracted
                ref = ρ * κ[n] - (sum(n) == 2 && maximum(n) == 2 ? ρ / 3 : 0)
                @test c[p] ≈ ref atol = 1e-14
                ## Up to third order they equal the central Hermite moments
                sum(n) <= 3 && @test c[p] == m[p]
            end
            ## From fourth order on they differ (there are product terms)
            @test all(abs(c[p] - m[p]) > 1e-9 for p in 1:Q if sum(index[p]) >= 4)
            @test collect(from_cumulants(c, 1 / ρ)) ≈ collect(m) atol = 1e-16
        end
    end

    @testset "conservation and relaxation $(nameof(typeof(lat))) $T $Op" for lat in TENSOR_LATTICES,
        T in (Float32, Float64), Op in CENTRAL

        D, Q = spacedim(lat), nq(lat)
        c = velocities(lat)
        index = multi_indices(D)
        tol = T == Float32 ? 5.0f-7 : 1e-13
        for F in (zero(SVector{D,T}), SVector{D,T}(ntuple(d -> T(1e-3) / d, D))),
            op in (with_precision(T, Op(τ = 0.8)), with_precision(T, Op(τ = 0.6, ωb = 1.3, ωh = 0.7)))

            fl, δρ, u = sample(lat, T; F)
            fo = collide(op, fl, δρ, u, lat, F)
            @test fo isa NTuple{Q,T}
            ## Mass is conserved; momentum grows by the body force
            @test sum(fo) ≈ sum(fl) rtol = 100eps(T)
            @test sum(fo[q] * c[q] for q in 1:Q) ≈ sum(fl[q] * c[q] for q in 1:Q) + F rtol = 100eps(T)
            ## The collision is the composition of its three stages
            m = to_moments(op, fl, δρ, u, lat, F)
            mo = relax(op, m, δρ, u, lat, F)
            @test fo == from_moments(op, mo, δρ, u, lat, F)
            @test mo isa NTuple{Q,T}
            ## The second-order moments are the same non-equilibrium stress as in the regularized operators
            Π = nonequilibrium_stress(fl, δρ, u, lat, F)
            for p in 1:Q
                n = index[p]
                sum(n) == 2 || continue
                a, b = findfirst(>(0), n), findlast(>(0), n)
                @test m[p] ≈ Π[a][b] atol = tol
                ## Off-diagonal components are multiplied by (1 - ω)
                a != b && @test mo[p] ≈ (1 - op.ω) * m[p] atol = tol
            end
            ## The sum of the diagonal components is multiplied by (1 - ωb) (for the cumulant operator, off
            ## by the Galilean invariance correction)
            diag = [p for p in 1:Q if sum(index[p]) == 2 && maximum(index[p]) == 2]
            tr, tro = sum(m[p] for p in diag), sum(mo[p] for p in diag)
            if Op === CentralMoment
                @test tro ≈ (1 - op.ωb) * tr atol = tol
                @test mo[diag[1]] - mo[diag[2]] ≈ (1 - op.ω) * (m[diag[1]] - m[diag[2]]) atol = tol
            else
                ## The correction is proportional to u_a²: (3/2)(u_a²)(ω × deviation + ωb × mean) times
                ## factors such as 3(1 - ω/2)
                x = [m[p] for p in diag]
                g = [-3 / 2 * u[a]^2 * (op.ω * (x[a] - tr / D) + op.ωb * tr / D) for a in 1:D]
                @test tro ≈ (1 - op.ωb) * tr - 3 * (1 - op.ωb / 2) * sum(g) atol = tol
                @test mo[diag[1]] - mo[diag[2]] ≈
                      (1 - op.ω) * (x[1] - x[2]) - 3 * (1 - op.ω / 2) * (g[1] - g[2]) atol = tol
            end
        end
    end

    @testset "higher-order moments after collision $(nameof(typeof(lat)))" for lat in TENSOR_LATTICES
        D, Q = spacedim(lat), nq(lat)
        index = multi_indices(D)
        T = Float64
        zeroF = zero(SVector{D,T})
        fl, δρ, u = sample(lat, T; amplitude = 0.2)
        ρ = 1 + δρ
        ## CentralMoment(ωh = 1): central moments of order 3 and above take the continuous Maxwellian values
        fo = full(lat, collide(with_precision(T, CentralMoment(τ = 0.7)), fl, δρ, u, lat, zeroF))
        for n in index
            sum(n) >= 3 || continue
            @test central_moment(fo, lat, u, n) ≈ ρ * prod(m -> (1, 0, 1 // 3)[m+1], n) atol = 1e-14
        end
        ## Cumulant(ωh = 1): cumulants of order 3 and above vanish. Central moments of order 4 and above do
        ## not take their equilibrium values
        fo = full(lat, collide(with_precision(T, Cumulant(τ = 0.7)), fl, δρ, u, lat, zeroF))
        κ = reference_cumulants(fo, lat, u)
        @test all(abs(κ[n]) < 1e-14 for n in index if sum(n) >= 3)
        ## (on D2Q9 with ωb = 1, the deviation of κ_22 from ρ/9 comes only from products of second-order
        ## moments and the Galilean invariance correction, so it is small)
        n4 = ntuple(d -> d <= 2 ? 2 : 0, D)
        @test abs(central_moment(fo, lat, u, n4) - ρ / 9) > (D == 2 ? 5e-9 : 1e-5)
        fb = full(lat, collide(with_precision(T, Cumulant(τ = 0.7, ωb = 1.5)), fl, δρ, u, lat, zeroF))
        @test abs(central_moment(fb, lat, u, n4) - ρ / 9) > 1e-5
        ## ωh ≠ 1: the relaxed quantities are multiplied by (1 - ωh)
        for (Op, quantity) in ((CentralMoment, (f, n) -> central_moment(f, lat, u, n) -
                                                         ρ * prod(m -> (1, 0, 1 // 3)[m+1], n)),
                               (Cumulant, (f, n) -> ρ * reference_cumulants(f, lat, u)[n]))
            op = with_precision(T, Op(τ = 0.7, ωh = 0.6))
            fo = full(lat, collide(op, fl, δρ, u, lat, zeroF))
            for n in index
                sum(n) >= 3 || continue
                @test quantity(fo, n) ≈ 0.4 * quantity(full(lat, fl), n) atol = 1e-14
                @test abs(quantity(full(lat, fl), n)) > 1e-7
            end
        end
        ## With all relaxation rates zero the collision does nothing (the transform and its inverse agree)
        for Op in CENTRAL
            @test collect(collide(Op{T}(0, 0, 0), fl, δρ, u, lat, zeroF)) ≈ collect(fl) atol = 1e-16
        end
        ## The two operators give different results
        d = collect(collide(with_precision(T, Cumulant(τ = 0.7)), fl, δρ, u, lat, zeroF)) .-
            collect(collide(with_precision(T, CentralMoment(τ = 0.7)), fl, δρ, u, lat, zeroF))
        @test maximum(abs, d) > (D == 2 ? 1e-6 : 1e-5)
    end

    @testset "fixed points $(nameof(typeof(lat))) $Op" for lat in TENSOR_LATTICES, Op in CENTRAL
        D, Q = spacedim(lat), nq(lat)
        dims = ntuple(_ -> 6, D)
        ## State at rest
        rest = Simulation(lat, dims; collision = Op(τ = 0.8), T = Float64)
        @test all(iszero, Array(step!(rest, 3).f))
        ## A uniform oblique flow (no body force) is a fixed point of the collision: stepping leaves the
        ## distributions unchanged
        U = ntuple(d -> 0.03 * d, D)
        for op in (Op(τ = 0.8), Op(τ = 0.6, ωb = 1.4, ωh = 0.7))
            sim = Simulation(lat, dims; collision = op, T = Float64, density = 1.05, velocity = (I...) -> U)
            f0 = copy(sim.f)
            fl = ntuple(q -> f0[ntuple(_ -> 2, D)..., q], Q)
            @test collect(collide(sim.collision, fl, moments(fl, lat, sim.force)..., lat, sim.force)) ≈
                  collect(fl) atol = 1e-15
            @test Array(step!(sim, 3).f) ≈ f0 atol = 1e-15
            ## The fixed point is the product of per-direction equilibria, not the second-order equilibrium
            w1(c, u) = c == 0 ? 2 / 3 - u^2 : (1 / 3 + u^2 + c * u) / 2
            product = [1.05 * prod(w1.(velocities(lat)[q], U)) - weights(lat, Float64)[q] for q in 1:Q]
            @test collect(fl) ≈ product atol = 1e-15
            @test maximum(abs, collect(fl) .- collect(equilibrium(0.05, SVector{D,Float64}(U), lat))) > 1e-6
        end
    end

    @testset "Poiseuille, second-order convergence $Op" for Op in CENTRAL
        ## The wall location shifts with τ, and the error falls with the square of the grid spacing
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

    @testset "Poiseuille D3Q27 $Op" for Op in CENTRAL
        n, umax, op = 18, 0.05, Op(τ = 7 / 8)
        H, ν = n - 2, viscosity(op)
        g = 8ν * umax / H^2
        sim = channel(D3Q27(), n; collision = op, force = (g, 0, 0), T = Float64)
        step!(sim, 12_000)
        y = (2:n-1) .- 1.5
        ## The regularized operators reproduce the parabola to rounding error at τ = 7/8
        ## (test/regularized.jl). Here the error gets small, but not down to rounding error
        @test 1e-7 < maximum(abs, profile(sim) .- @. g / (2ν) * y * (H - y)) / umax < 1e-5
        @test sum(density(sim)[.!issolid(sim)]) ≈ count(!, issolid(sim))
    end

    @testset "decaying Taylor-Green vortex $Op" for Op in CENTRAL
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

    @testset "Galilean invariance $(nameof(typeof(lat)))" for lat in TENSOR_LATTICES
        ## A decaying Taylor-Green vortex on top of a uniform flow U. In the Navier-Stokes equations the
        ## decay rate does not depend on U. The ratio of the effective to the given viscosity is found from
        ## the decay of the energy of the fluctuation (velocity minus its mean)
        D = spacedim(lat)
        N, ν, u0 = 32, 0.01, 1e-3
        k = 2π / N
        nsteps = round(Int, 0.5 / (ν * k^2))
        fluctuation(a) = sum(abs2, a .- sum(a) / length(a))
        energy(u) = fluctuation(selectdim(u, D + 1, 1)) + fluctuation(selectdim(u, D + 1, 2))
        function ratio(collision, U)
            vel(I...) = ntuple(d -> d == 1 ? U[1] - u0 * cos(k * (I[1] - 1)) * sin(k * (I[2] - 1)) :
                                    d == 2 ? U[2] + u0 * sin(k * (I[1] - 1)) * cos(k * (I[2] - 1)) : 0.0, D)
            sim = Simulation(lat, (N, N, ntuple(_ -> 4, D - 2)...); collision, T = Float64, velocity = vel)
            e0 = energy(velocity(sim))
            return -log(energy(velocity(step!(sim, nsteps))) / e0) / (4 * k^2 * nsteps) / ν
        end
        @test ratio(Cumulant(; ν), (0.0, 0.0)) ≈ 1 atol = 3e-4
        @test ratio(CentralMoment(; ν), (0.0, 0.0)) ≈ 1 atol = 3e-4
        for U in ((0.1, 0.0), (0.1, 0.1))
            bgk, cm, cum = (ratio(Op(; ν), U) for Op in (BGK, CentralMoment, Cumulant))
            ## With BGK the viscosity drops by 1% or more. With Cumulant (which has the Galilean invariance
            ## correction) it stays within 0.2%
            @test 0.01 < 1 - bgk < 0.04
            @test abs(cum - 1) < 2e-3
            @test abs(cum - 1) < abs(bgk - 1) / 8
            ## CentralMoment has no correction and does no better than BGK in this check
            @test 0.01 < 1 - cm < 0.05
            @test abs(cm - 1) > abs(bgk - 1)
        end
    end

    @testset "ABC flow, second-order convergence $Op" for Op in CENTRAL
        lat = D3Q27()
        op = Op(ν = 0.05)
        err(N; kwargs...) = abc_error(lat, N; ν = viscosity(op), u0 = 0.08 / N, nsteps = N^2 ÷ 4,
                                      collision = op, kwargs...)
        e16, e32 = err(16), err(32)
        @test e32 < 2e-3
        @test 3.4 < e16 / e32 < 4.4
        @test err(16; streaming = EsotericPull()) ≈ e16 rtol = 1e-8
    end

    @testset "EsotericPull matches TwoGrid $(nameof(typeof(lat))) $Op U = $U" for lat in TENSOR_LATTICES,
        Op in CENTRAL, U in (0.0, 0.05)

        ## Same setup as for BGK and TRT in test/runtests.jl: a channel with an obstacle, a body force, a
        ## moving wall, non-uniform initial fields
        D, n = spacedim(lat), 12
        dims = (ntuple(d -> 6 + d, D - 1)..., n)
        solid = (I...) -> I[end] == 1 || I[end] == n || sum(abs2, I .- 5) < 5
        make(streaming) = Simulation(lat, dims; collision = Op(τ = 0.8, ωb = 1.2, ωh = 0.9), T = Float64,
            streaming, solid, force = ntuple(d -> d == 1 ? 1e-4 : -2e-5, D),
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

    @testset "fields right after construction are the given initial fields $Op" for Op in CENTRAL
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
        ## The stress of the initial distributions is the post-collision stress set by the given velocity
        ## gradient. With a divergent velocity field, the difference of the diagonal components is set by
        ## the shear relaxation rate and their sum by ωb (zero for the default ωb = 1)
        v0 = (i, j) -> (0.02 * sin(k * (j - 1)) + 0.01 * sin(k * (i - 1)), 0.01 * cos(k * (i - 1)))
        zeroF = zero(SVector{2,Float64})
        for ωb in (1, 1.3)
            sim = Simulation(D2Q9(), (N, N); collision = Op(ν = 0.1; ωb), T = Float64, density = ρ0, velocity = v0)
            f = Array(sim.f)
            for I in (CartesianIndex(3, 4), CartesianIndex(9, 14))
                fl = ntuple(q -> f[I, q], 9)
                Π = nonequilibrium_stress(fl, moments(fl, D2Q9(), zeroF)..., D2Q9(), zeroF)
                i, j = Tuple(I)
                ## Central differences. ∂u_y/∂y is zero
                shear = (v0(i, j + 1)[1] - v0(i, j - 1)[1]) / 2 + (v0(i + 1, j)[2] - v0(i - 1, j)[2]) / 2
                dudx = (v0(i + 1, j)[1] - v0(i - 1, j)[1]) / 2
                ω = sim.collision.ω
                @test Π[1][2] ≈ -(1 - ω) / ω * ρ0(i, j) / 3 * shear rtol = 1e-10
                @test Π[1][1] - Π[2][2] ≈ -(1 - ω) / ω * ρ0(i, j) / 3 * 2dudx rtol = 1e-10
                @test Π[1][1] + Π[2][2] ≈ -(1 - ωb) / ωb * ρ0(i, j) / 3 * 2dudx atol = 1e-15
                @test abs(dudx) > 1e-4
            end
        end
    end

    @testset "open boundaries and interpolated bounce-back $Op" for Op in CENTRAL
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

    @testset "runs to the end at low viscosity where BGK diverges: double shear layer" begin
        ## Setup from scripts/15_cumulant_collision.jl (Re = U N / ν = 30000, N = 64, τ ≈ 0.5003)
        N, U, κ, δ = 64, 0.04, 80, 0.05
        ν = U * N / 30_000
        function u0(i, j)
            x, y = (i - 0.5) / N, (j - 0.5) / N
            return (y <= 0.5 ? U * tanh(κ * (y - 0.25)) : U * tanh(κ * (0.75 - y)), δ * U * sin(2π * (x + 0.25)))
        end
        start(collision) = Simulation(D2Q9(), (N, N); collision, T = Float64, velocity = u0)
        final(collision) = velocity(step!(start(collision), round(Int, 2N / U)))
        e0 = sum(abs2, velocity(start(BGK(; ν))))
        @test !all(isfinite, final(BGK(; ν)))
        for Op in CENTRAL
            u = final(Op(; ν))
            @test all(isfinite, u)
            @test 0.95 < sum(abs2, u) / e0 < 0.99
            @test sqrt(maximum(sum(abs2, u; dims = 3))) < 2U
        end
    end

    @testset "runs to the end at low viscosity where BGK diverges: 3D Taylor-Green vortex" begin
        ## Re = U L / ν = 1600 (L = N / 2π) on a coarse N = 32 lattice, up to t = 15 L/U (τ ≈ 0.5005)
        N, U = 32, 0.05
        L = N / 2π
        ν = U * L / 1600
        x(i) = (i - 0.5) / L
        u0(i, j, k) = (U * sin(x(i)) * cos(x(j)) * cos(x(k)), -U * cos(x(i)) * sin(x(j)) * cos(x(k)), 0.0)
        final(collision) = velocity(step!(Simulation(D3Q27(), (N, N, N); collision, T = Float64, velocity = u0),
                                          round(Int, 15L / U)))
        e0 = U^2 / 4 * N^3
        @test !all(isfinite, final(BGK(; ν)))
        for (Op, range) in ((CentralMoment, (0.12, 0.25)), (Cumulant, (0.18, 0.32)))
            u = final(Op(; ν))
            @test all(isfinite, u)
            ## Most of the kinetic energy is gone (including numerical dissipation on the coarse lattice. The
            ## range is a rough guide against regressions, not derived)
            @test range[1] < sum(abs2, u) / e0 < range[2]
        end
    end

    @testset "Float32 $(nameof(typeof(lat))) $Op" for lat in TENSOR_LATTICES, Op in CENTRAL
        D = spacedim(lat)
        n, umax, op = 18, 0.05, Op(τ = 7 / 8)
        H, ν = n - 2, viscosity(op)
        g = 8ν * umax / H^2
        sim = channel(lat, n; collision = op, force = (g, ntuple(_ -> 0, D - 1)...))
        step!(sim, 12_000)
        @test eltype(velocity(sim)) == Float32
        y = (2:n-1) .- 1.5
        @test maximum(abs, profile(sim) .- @. g / (2ν) * y * (H - y)) / umax < 1e-4

        ## Rounding error does not grow at low flow speed: measured as the difference from the same run in
        ## double precision
        N, k = 32, 2π / 32
        dims = (N, N, ntuple(_ -> 4, D - 2)...)
        vel(u0) = (I...) -> ntuple(d -> d == 1 ? -u0 * cos(k * (I[1] - 1)) * sin(k * (I[2] - 1)) :
                                        d == 2 ? u0 * sin(k * (I[1] - 1)) * cos(k * (I[2] - 1)) : 0.0, D)
        tg(T, u0) = Float64.(velocity(step!(Simulation(lat, dims; collision = Op(ν = 0.05), T, velocity = vel(u0)),
                                            N^2 ÷ 4)))
        for u0 in (1e-2, 1e-4)
            u32, u64 = tg(Float32, u0), tg(Float64, u0)
            @test sqrt(sum(abs2, u32 .- u64) / sum(abs2, u64)) < 1e-4
        end
    end
end
