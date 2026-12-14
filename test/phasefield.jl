# Conservative Allen-Cahn phase field (PhaseField). Exploration and tables are in scripts/16_phase_field.jl.

using LatticeBoltzmann
using LatticeBoltzmann: phase_equilibrium, phase_collide, phase_gradient, phase_sharpening_flux,
                        inv_cs2, SVector
using Test

pf_l2(φ, φ0) = sqrt(sum(abs2, φ .- φ0) / sum(abs2, φ0))
pf_l1(φ, φ0) = sum(abs, φ .- φ0) / sum(φ0)

# Initial value for a circle (sphere).
pf_ball(x0, R, W) = (I...) -> interface_profile(R - sqrt(sum(abs2, I .- x0)), W)

# Interface width along a line across the interface. For the tanh profile, ∫ 4 φ(1 - φ) dn = W.
pf_width(line) = 4 * sum(x -> x * (1 - x), line)

# Centroid on a periodic domain (phase of the first Fourier mode).
pf_centroid(φ, d) = (N = size(φ, d); angle(sum(φ[I] * cis(2π * I[d] / N) for I in CartesianIndices(φ))) * N / 2π)

# Advance with the velocity field `U cos(πt/T) u0`, which reverses direction over time.
function pf_reversing_flow!(field, u0, U, nsteps)
    u = similar(u0)
    for n in 1:nsteps
        u .= (U * cospi((n - 0.5) / nsteps)) .* u0
        step!(field, u)
    end
    return field
end

# Signed distance to Zalesak's disk (positive inside).
function pf_zalesak_distance(x, y, N)
    cx, cy, R = 0.5N + 0.5, 0.75N + 0.5, 0.15N
    disk = R - hypot(x - cx, y - cy)
    dx, dy = abs(x - cx) - 0.025N, max(y - (cy + 0.1N), (cy - R - 0.05N) - y)
    slot = dx > 0 || dy > 0 ? hypot(max(dx, 0), max(dy, 0)) : max(dx, dy)
    return min(disk, slot)
end

@testset "phase field" begin
    @testset "interface profile" begin
        @test interface_profile(0, 4) == 0.5
        @test interface_profile(100, 4) ≈ 1
        @test interface_profile(-100, 4) ≈ 0 atol = 1e-12
        ## The width W is the distance over which φ goes from 0.12 to 0.88
        @test interface_profile(2, 4) ≈ 0.8808 atol = 1e-4
        @test interface_profile(-2, 4) ≈ 1 - interface_profile(2, 4)
        ## Satisfies the equilibrium equation dφ/dx = 4 φ(1 - φ) / W
        h = 1e-5
        φ = interface_profile(0.7, 3)
        @test (interface_profile(0.7 + h, 3) - interface_profile(0.7 - h, 3)) / 2h ≈ 4 * φ * (1 - φ) / 3 rtol = 1e-8
    end

    @testset "equilibrium and collision $(nameof(typeof(lat))) $T" for
        lat in (D2Q5(), D2Q9(), D3Q7(), D3Q19(), D3Q27()), T in (Float32, Float64)

        D, Q = spacedim(lat), nq(lat)
        c = velocities(lat)
        cs2 = 1 / inv_cs2(lat, T)
        φ = T(0.3)
        u = SVector{D,T}(ntuple(d -> T(0.03) * d, D))
        s = SVector{D,T}(ntuple(d -> T(0.004) * (2 - d), D))
        geq = phase_equilibrium(φ, u, s, lat)
        @test geq isa NTuple{Q,T}
        ## The zeroth moment is φ; the first is the sum of the advective flux and the sharpening flux
        @test sum(geq) ≈ φ
        @test sum(geq[q] * c[q] for q in 1:Q) ≈ φ * u + s
        ## The second moment is φ (c_s² δ + u u). Lattices with axis directions only: diagonal entries only
        for a in 1:D, b in 1:D
            (lat isa Union{D2Q5,D3Q7} && a != b) && continue
            @test sum(geq[q] * c[q][a] * c[q][b] for q in 1:Q) ≈ φ * ((a == b) * cs2 + u[a] * u[b])
        end
        ## The equilibrium distribution is a fixed point of the collision
        for (ωs, ωa) in ((T(1.3), T(1.3)), (T(0.7), T(1.6)))
            out = phase_collide(geq, φ, u, s, lat, ωs, ωa)
            @test out isa NTuple{Q,T}
            @test all(isapprox.(out, geq; atol = 10 * eps(T)))
        end
        ## Collision does not change φ. ωs == ωa matches BGK
        gl = ntuple(q -> geq[q] + T(0.01) * sin(T(q)), Val(Q))
        φl = sum(gl)
        ω = T(1.4)
        out = phase_collide(gl, φl, u, s, lat, ω, ω)
        @test all(isapprox.(out, gl .- ω .* (gl .- phase_equilibrium(φl, u, s, lat)); atol = 10 * eps(T)))
        @test sum(phase_collide(gl, φl, u, s, lat, T(0.7), T(1.6))) ≈ φl
        ## With neither velocity nor sharpening flux, it equals the ScalarField equilibrium distribution
        z = zero(SVector{D,T})
        @test all(phase_equilibrium(φ, z, z, lat) .≈ LatticeBoltzmann.scalar_equilibrium(φ, φ, z, lat))
    end

    @testset "gradient and sharpening flux $(nameof(typeof(st))) $T" for st in (D2Q5(), D2Q9(), D3Q7(), D3Q19(), D3Q27()),
        T in (Float32, Float64)

        D = spacedim(st)
        dims = ntuple(_ -> 6, D)
        flags = zeros(UInt8, dims)
        a = ntuple(d -> T(0.1) * d, D)
        linear = T[sum(a .* Tuple(I)) for I in CartesianIndices(dims)]
        I = CartesianIndex(ntuple(_ -> 3, D))
        ## The gradient of a linear function is exact; on a uniform field it is exactly zero
        ∇φ = phase_gradient(linear, flags, st, I)
        @test ∇φ isa SVector{D,T}
        @test all(isapprox.(∇φ, a; rtol = 20 * eps(T)))
        @test all(iszero, phase_gradient(fill(T(0.7), dims), flags, st, I))
        ## The form for domains without solid nodes (which does not check for solids) returns the same value
        @test all(isapprox.(phase_gradient(linear, flags, st, I, Val(false)), ∇φ; rtol = 20 * eps(T)))
        ## The domain edges are periodic
        periodic = T[sinpi(T(2) * I[1] / 6) for I in CartesianIndices(dims)]
        I1 = CartesianIndex(ntuple(d -> d == 1 ? 6 : 3, D))
        @test phase_gradient(periodic, flags, st, I1)[1] ≈ (periodic[1] - periodic[5]) / 2 rtol = 1e-5
        ## Directions whose neighbour is solid are mirrored at the wall face: if +x is a wall, the x gradient
        ## is half the one-sided difference, and the value in the solid node does not affect the result
        flags[4, ntuple(_ -> :, D - 1)...] .= 0x01
        g1 = phase_gradient(linear, flags, st, I)
        @test g1[1] ≈ a[1] / 2
        @test all(isapprox.(g1[2:end], a[2:end]; rtol = 20 * eps(T)))
        garbage = copy(linear)
        garbage[4, ntuple(_ -> :, D - 1)...] .= T(1e6)
        @test phase_gradient(garbage, flags, st, I) == g1

        ## Sharpening flux: magnitude a φ(1 - φ), along the gradient. Finite and zero for a zero gradient
        g = SVector{D,T}(ntuple(d -> T(0.3) * d, D))
        s = phase_sharpening_flux(T(0.3), g, T(0.05))
        @test s isa SVector{D,T}
        @test sqrt(sum(abs2, s)) ≈ T(0.05) * T(0.3) * T(0.7)
        @test all(isapprox.(s ./ sqrt(sum(abs2, s)), g ./ sqrt(sum(abs2, g)); rtol = 10 * eps(T)))
        @test all(iszero, phase_sharpening_flux(T(0.3), zero(g), T(0.05)))
        @test all(isfinite, phase_sharpening_flux(T(0.5), g .* floatmin(T), T(0.05)))
    end

    @testset "gradient at wall corners" begin
        ## D2Q9 differences on the linear field a·x. Solids are placed around node (3, 3)
        a = (0.1, 0.25)
        φ = [a[1] * i + a[2] * j for i in 1:6, j in 1:6]
        I = CartesianIndex(3, 3)
        ## Concave corner (both +x and +y are walls): half the one-sided difference in both directions
        flags = zeros(UInt8, 6, 6)
        flags[4, :] .= 0x01
        flags[:, 4] .= 0x01
        @test phase_gradient(φ, flags, D2Q9(), I) ≈ SVector(a[1] / 2, a[2] / 2)
        ## Convex corner (only the diagonal neighbour is solid): there is nothing to mirror to, so the
        ## contribution of that direction is dropped
        flags = zeros(UInt8, 6, 6)
        flags[4, 4] = 0x01
        @test phase_gradient(φ, flags, D2Q9(), I) ≈ SVector(a[1], a[2]) .- (a[1] + a[2]) / 12
        ## Values in solid nodes are never read
        garbage = copy(φ)
        garbage[4, 4] = 1e6
        @test phase_gradient(garbage, flags, D2Q9(), I) == phase_gradient(φ, flags, D2Q9(), I)
        ## The periodic wrap-around lands on a wall: the +x neighbour (1, 3) of the edge node (6, 3) is solid
        flags = zeros(UInt8, 6, 6)
        flags[1, :] .= 0x01
        ramp = [a[2] * j + 0.0 * i for i in 1:6, j in 1:6]
        @test phase_gradient(ramp, flags, D2Q9(), CartesianIndex(6, 3)) ≈ SVector(0.0, a[2]) atol = 1e-15
    end

    @testset "node update for domains without solids matches the general form $(nameof(typeof(lat)))" for
        lat in (D2Q9(), D2Q5(), D3Q19(), D3Q7(), D3Q27())

        D, Q = spacedim(lat), nq(lat)
        st = D == 2 ? D2Q9() : D3Q19()
        dims = ntuple(_ -> 5, D)
        g = [0.1 + 0.01 * sin(sum(Tuple(I)) + 0.7 * I[1]) for I in CartesianIndices((dims..., Q))]
        φ = [0.5 + 0.3 * sin(0.9 * sum(Tuple(I)) + I[1]) for I in CartesianIndices(dims)]
        u = [0.02 * cos(sum(Tuple(I))) for I in CartesianIndices((dims..., D))]
        flags = zeros(UInt8, dims)
        out = map((Val(false), Val(true))) do walls
            gnew = zero(g)
            for I in CartesianIndices(dims)
                LatticeBoltzmann.phase_stream_collide!(gnew, g, φ, flags, u, lat, st, walls, 1.3, 1.3, 0.02, I)
            end
            gnew
        end
        @test maximum(abs, out[1] .- out[2]) < 1e-15
        @test any(!iszero, out[1])
    end

    @testset "construction and argument checks" begin
        phase = PhaseField(D2Q9(), (16, 12); mobility = 0.05, width = 4, solid = (i, j) -> j == 1,
                           initial = (i, j) -> interface_profile(4 - abs(i - 8.5), 4))
        @test size(phase) == (16, 12)
        @test eltype(phase) == Float32
        @test mobility(phase) ≈ 0.05f0
        @test interface_width(phase) == 4.0f0
        @test phase.lattice === D2Q9() && phase.stencil === D2Q9()
        ## The kernel form is chosen by whether there are solid nodes
        @test phase.walls === Val(true)
        @test PhaseField(D2Q9(), (8, 8); mobility = 0.05, width = 4).walls === Val(false)
        @test issolid(phase) == [j == 1 for i in 1:16, j in 1:12]
        @test occursin("PhaseField(D2Q9, 16×12, Float32", sprint(show, phase))
        φ = scalar(phase)
        @test φ isa Matrix{Float32}
        @test all(iszero, φ[:, 1])                       # 0 in solid nodes
        @test φ[8, 5] ≈ interface_profile(3.5, 4)
        ## Default stencil: D2Q9 in 2D, D3Q19 in 3D
        sim3 = Simulation(D3Q19(), (6, 6, 6); collision = BGK(ν = 0.1))
        p3 = PhaseField(sim3; mobility = 0.05, width = 4)
        @test p3.lattice === D3Q19() && p3.stencil === D3Q19()
        @test p3.flags === sim3.flags
        ## TRT
        trt = PhaseField(D2Q5(), (8, 8); mobility = 0.05, width = 3, Λ = 1 / 12, T = Float64)
        @test trt.ωs != trt.ωa
        @test mobility(trt) ≈ 0.05
        @test occursin("TRT", sprint(show, trt))
        ## D3Q7 has a different sound speed
        @test mobility(PhaseField(D3Q7(), (4, 4, 4); mobility = 0.03, width = 4, T = Float64)) ≈ 0.03

        @test_throws ArgumentError PhaseField(D2Q9(), (8, 8); mobility = 0, width = 4)
        @test_throws ArgumentError PhaseField(D2Q9(), (8, 8); mobility = -0.1, width = 4)
        @test_throws ArgumentError PhaseField(D2Q9(), (8, 8); mobility = 0.05, width = 0)
        @test_throws ArgumentError PhaseField(D2Q9(), (8, 8); mobility = 0.05, width = Inf)
        ## Combinations whose sharpening-flux coefficient cannot be represented after rounding
        @test_throws ArgumentError PhaseField(D2Q9(), (8, 8); mobility = 0.05, width = 1e-40)
        @test_throws ArgumentError PhaseField(D2Q9(), (8, 8); mobility = 0.05, width = 4, stencil = D3Q19())
        @test_throws ArgumentError PhaseField(D2Q9(), (8, 8, 8); mobility = 0.05, width = 4)
        @test_throws ArgumentError PhaseField(D2Q9(), (8, 8); mobility = 0.05, width = 4, velocity = (0.1,))
        @test_throws ArgumentError PhaseField(D2Q9(), (8, 8); mobility = 0.05, width = 4, initial = zeros(4, 4))
        @test_throws ArgumentError PhaseField(D2Q9(), (8, 8); mobility = 0.05, width = 4, initial = NaN)
        @test_throws ArgumentError PhaseField(sim3; mobility = 0.05, width = 4, lattice = D2Q9())
        @test_throws ArgumentError step!(p3)                       # has no velocity field
        @test_throws ArgumentError step!(phase, -1)
        @test_throws ArgumentError step!(phase, zeros(Float32, 16, 12, 3))
        @test_throws ArgumentError step!(phase, zeros(Float64, 16, 12, 2))
        other = Simulation(D3Q19(), (6, 6, 6); collision = BGK(ν = 0.1))
        @test_throws ArgumentError step!(p3, other)
        @test_throws ArgumentError step!(phase, sim3)
        @test step!(phase, 0) === phase
        @test phase.nsteps == 0
        @test step!(phase, 3).nsteps == 3
    end

    @testset "flat interface at rest $(nameof(typeof(lat))) W = $W" for lat in (D2Q9(), D2Q5(), D3Q19(), D3Q7()),
        W in (3, 5)

        ## A strip (two interfaces). It keeps the tanh profile without moving, and the width stays W
        D, N = spacedim(lat), 48
        dims = (N, ntuple(_ -> 4, D - 1)...)
        phase = PhaseField(lat, dims; mobility = 0.05, width = W, T = Float64,
                           initial = (I...) -> interface_profile(N / 4 - abs(I[1] - (N + 1) / 2), W))
        φ0 = scalar(phase)
        step!(phase, 3000)
        φ = scalar(phase)
        line = φ[:, ntuple(_ -> 1, D - 1)...]
        @test maximum(abs, φ .- φ0) < 0.012
        @test pf_width(line) / 2 ≈ W rtol = 1e-3
        @test abs(sum(φ) / sum(φ0) - 1) < 1e-12
        @test -1e-6 < minimum(φ) && maximum(φ) < 1 + 1e-6
        ## Stays uniform in the transverse direction
        @test all(φ[:, ntuple(_ -> 3, D - 1)...] .≈ line)
    end

    @testset "A step relaxes to the tanh profile" begin
        ## Starting from a sharp step, it settles to the equilibrium profile (tanh with width W)
        N, W = 64, 4
        phase = PhaseField(D2Q9(), (N, 4); mobility = 0.05, width = W, T = Float64,
                           initial = (i, j) -> abs(i - (N + 1) / 2) < N / 4)
        step!(phase, 3000)
        φ = scalar(phase)
        exact = [interface_profile(N / 4 - abs(i - (N + 1) / 2), W) for i in 1:N, j in 1:4]
        @test maximum(abs, φ .- exact) < 0.01
        @test pf_width(φ[:, 1]) / 2 ≈ W rtol = 1e-3
        ## Without the sharpening flux (ScalarField), the interface keeps spreading over the same time
        linear = ScalarField(D2Q9(), (N, 4); κ = 0.05, T = Float64,
                             initial = (i, j) -> abs(i - (N + 1) / 2) < N / 4)
        step!(linear, 3000)
        @test pf_width(scalar(linear)[:, 1]) / 2 > 5W
    end

    @testset "circle at rest $(nameof(typeof(lat)))" for lat in (D2Q9(), D2Q5())
        ## The circle does not shrink and keeps its shape and width (curvature does not move the interface)
        N, R, W = 64, 16, 4
        x0 = ((N + 1) / 2, (N + 1) / 2)
        phase = PhaseField(lat, (N, N); mobility = 0.05, width = W, T = Float64, initial = pf_ball(x0, R, W))
        φ0 = scalar(phase)
        step!(phase, 5000)
        φ = scalar(phase)
        @test pf_l2(φ, φ0) < 6e-3
        @test maximum(abs, φ .- φ0) < 0.012
        @test pf_width(φ[:, N ÷ 2]) / 2 ≈ W rtol = 5e-3                               # along an axis
        @test pf_width([φ[k, k] for k in 1:N]) * sqrt(2) / 2 ≈ W rtol = 5e-3          # along the diagonal
        @test abs(sum(φ) / sum(φ0) - 1) < 1e-12
        @test -1e-6 < minimum(φ) && maximum(φ) < 1 + 1e-6
        ## Stays four-fold symmetric. Far from the interface (φ around 1e-8) the normal direction is set by
        ## rounding error, so symmetry holds only to that size
        @test maximum(abs, φ .- permutedims(φ)) < 1e-6
        @test maximum(abs, φ .- reverse(φ; dims = 1)) < 1e-6
    end

    @testset "stencil for the gradient differences" begin
        ## Differences along the axes only (D2Q5 weights) give a direction-dependent error in the normal,
        ## which distorts the circle
        N, R, W = 64, 16, 4
        x0 = ((N + 1) / 2, (N + 1) / 2)
        errs = map((D2Q5(), D2Q9())) do stencil
            phase = PhaseField(D2Q9(), (N, N); mobility = 0.05, width = W, stencil, T = Float64,
                               initial = pf_ball(x0, R, W))
            φ0 = scalar(phase)
            pf_l2(scalar(step!(phase, 5000)), φ0)
        end
        @test errs[2] < errs[1] / 2
    end

    @testset "total is conserved $(nameof(typeof(lat))) $T Λ = $Λ" for lat in (D2Q9(), D2Q5(), D3Q19(), D3Q7()),
        T in (Float32, Float64), Λ in (nothing, 1 / 12)

        ## A domain with an obstacle and a wall, and a velocity field with nonzero divergence. The interface
        ## touches both the obstacle and the wall
        D = spacedim(lat)
        dims = ntuple(_ -> 20, D)
        solid = (I...) -> sum(abs2, I .- 10.5) < 3.2^2 || I[end] == 1
        velocity = (I...) -> ntuple(d -> 0.05 * sin(2π * I[mod1(d + 1, D)] / 20) + 0.03 * sin(2π * I[d] / 20), D)
        phase = PhaseField(lat, dims; mobility = 0.02, width = 4, Λ, T, solid, velocity,
                           initial = (I...) -> interface_profile(6 - abs(I[1] - 8), 4))
        fluid = .!issolid(phase)
        φ0 = scalar(phase)
        total0 = sum(Float64, φ0[fluid])
        step!(phase, 400)
        ## Keep `phase.φ` as written during the step (the sum gathered from upstream) before it is
        ## recomputed from the distributions
        φstep = Array(phase.φ)
        φ = scalar(phase)
        @test φ isa Array{T,D}
        @test all(isfinite, φ)
        @test abs(sum(Float64, φ[fluid]) / total0 - 1) < (T == Float64 ? 1e-13 : 2e-6)
        @test maximum(abs, φ[fluid] .- φ0[fluid]) > 0.1
        @test all(iszero, φ[.!fluid])
        ## The value written during the step agrees with the sum of the post-collision distributions to
        ## rounding error
        @test maximum(abs, φstep .- φ) < 20 * eps(T)
    end

    @testset "walls (neutral wetting)" begin
        ## A flat interface normal to the wall and a half-circle sitting on the wall (the equilibrium shape
        ## for a 90° contact angle) do not move
        N, R, W = 48, 12, 4
        solid = (i, j) -> j == 1 || j == N
        fluid = [!solid(i, j) for i in 1:N, j in 1:N]
        for initial in ((i, j) -> interface_profile(N / 4 - abs(i - (N + 1) / 2), W),
                        (i, j) -> interface_profile(R - hypot(i - (N + 1) / 2, j - 1.5), W))
            phase = PhaseField(D2Q9(), (N, N); mobility = 0.02, width = W, T = Float64, solid, initial)
            φ0 = scalar(phase)
            step!(phase, 5000)
            φ = scalar(phase)
            @test maximum(abs, (φ .- φ0)[fluid]) < 0.015
            @test abs(sum(φ) / sum(φ0) - 1) < 1e-12
            ## The width along the wall (the row touching the wall) does not change
            @test sum(φ[:, 2]) ≈ sum(φ0[:, 2]) rtol = 5e-3
        end
        ## An interface normal to the walls in a narrow walled channel has the same shape as the same
        ## interface on a periodic domain (the differences are mirrored at the wall face, so the wall does
        ## not affect the gradient). On lattices with axis directions only they agree to rounding error. On
        ## lattices with diagonal velocities, bounce-back also reverses the wall-parallel component of the
        ## diagonal distributions, so they differ slightly
        strip = (i, j) -> interface_profile(8 - abs(i - 16.5), W)
        for (lat, tol) in ((D2Q5(), 1e-12), (D2Q9(), 1e-5))
            walled = PhaseField(lat, (32, 6); mobility = 0.05, width = W, T = Float64, initial = strip,
                                solid = (i, j) -> j == 1 || j == 6)
            free = PhaseField(lat, (32, 4); mobility = 0.05, width = W, T = Float64, initial = strip)
            step!(walled, 500)
            step!(free, 500)
            @test maximum(abs, scalar(walled)[:, 2:5] .- scalar(free)) < tol
        end
    end

    @testset "translating circle" begin
        ## One pass across the periodic domain in a diagonal uniform flow. First relax at rest to the
        ## discrete equilibrium shape, then measure
        function translate(N; lattice = D2Q9(), M = 0.05, W = 4, U = 0.05, T = Float64)
            x0 = ((N + 1) / 2, (N + 1) / 2)
            phase = PhaseField(lattice, (N, N); mobility = M, width = W, T, velocity = (U, U),
                               initial = pf_ball(x0, N / 4, W))
            step!(phase, zero(phase.u), 1000)
            φ0 = scalar(phase)
            φ1 = scalar(step!(phase, round(Int, N / U)))
            φ2 = scalar(step!(phase, round(Int, N / U)))
            return (; first = pf_l2(φ1, φ0), lap = pf_l2(φ2, φ1), shift = pf_centroid(φ1, 1) - pf_centroid(φ0, 1),
                    mass = sum(Float64, φ2) / sum(Float64, φ0) - 1, lo = minimum(φ2), hi = maximum(φ2),
                    width = pf_width(φ2[:, N ÷ 2]) / 2)
        end
        r32, r64 = translate(32), translate(64)
        ## Difference from the original shape. Mostly the position lag from starting to move suddenly
        ## from rest (about τ U)
        @test r64.first < 8e-3
        @test -0.05 < r64.shift < 0
        ## The shape error added per pass is small and decreases on a finer lattice
        @test r64.lap < 1e-3
        @test r64.lap < r32.lap / 2
        @test abs(r64.mass) < 1e-12
        @test -1e-5 < r64.lo && r64.hi < 1 + 1e-5
        @test r64.width ≈ 4 rtol = 0.01
        ## A lower mobility (Pe = 28) reduces the shape error further, with overshoot below 1e-3
        low = translate(64; M = 0.01)
        @test low.lap < r64.lap / 2
        @test -1e-3 < low.lo && low.hi < 1 + 1e-3
        ## D2Q5 cannot represent the second-order velocity terms, so the error is larger (the reason the
        ## default is D2Q9)
        @test translate(64; lattice = D2Q5()).lap > 3 * r64.lap
        ## Single precision
        single = translate(64; T = Float32)
        @test single.first < 8e-3
        @test single.lap < 1.2e-3
        @test abs(single.mass) < 2e-5
        @test -1e-4 < single.lo && single.hi < 1 + 1e-4

        ## Advection-diffusion without the sharpening flux spreads the interface over the same time
        N, W = 64, 4
        linear = ScalarField(D2Q9(), (N, N); κ = 0.05, T = Float64, velocity = (0.05, 0.05),
                             initial = pf_ball(((N + 1) / 2, (N + 1) / 2), N / 4, W))
        step!(linear, 2 * round(Int, N / 0.05))
        @test pf_width(scalar(linear)[:, N ÷ 2]) / 2 > 4W
    end

    @testset "Zalesak's disk" begin
        ## One rigid-body rotation of a slotted disk. The slot is 8 lattice units wide (2W)
        N, W, U = 160, 4, 0.05
        ω = U / (0.4N)
        u = zeros(N, N, 2)
        for j in 1:N, i in 1:N
            u[i, j, 1] = -ω * (j - (N + 1) / 2)
            u[i, j, 2] = ω * (i - (N + 1) / 2)
        end
        initial = (i, j) -> interface_profile(pf_zalesak_distance(i, j, N), W)
        phase = PhaseField(D2Q9(), (N, N); mobility = 0.01, width = W, T = Float64, velocity = u, initial)
        linear = ScalarField(D2Q9(), (N, N); κ = 0.01, T = Float64, velocity = u, initial)
        φ0 = scalar(phase)
        nsteps = round(Int, 2π / ω)
        φ = scalar(step!(phase, nsteps))
        sharp0 = [pf_zalesak_distance(i, j, N) > 0 for i in 1:N, j in 1:N]
        @test pf_l1(φ, φ0) < 0.04
        @test count(xor.(φ .> 0.5, sharp0)) / count(sharp0) < 0.03
        @test abs(sum(φ) / sum(φ0) - 1) < 1e-12
        @test -1e-3 < minimum(φ) && maximum(φ) < 1 + 1e-3
        ## The slot survives: inside it φ is close to 0, and on both sides close to 1
        cx, cy = round(Int, 0.5N), round(Int, 0.7N)
        @test φ[cx, cy] < 0.1
        @test φ[cx - round(Int, 0.07N), cy] > 0.9 && φ[cx + round(Int, 0.07N) + 1, cy] > 0.9
        ## Linear advection-diffusion is an order of magnitude worse
        @test pf_l1(scalar(step!(linear, nsteps)), φ0) > 10 * pf_l1(φ, φ0)
    end

    @testset "time-reversed vortex" begin
        ## Rider-Kothe single vortex. Stretched and brought back (T = 2)
        function vortex(N; W = 4, M = 0.01, U = 0.05, period = 2)
            u0 = zeros(N, N, 2)
            for j in 1:N, i in 1:N
                x, y = (i - 0.5) / N, (j - 0.5) / N
                u0[i, j, 1] = sinpi(x)^2 * sinpi(2y)
                u0[i, j, 2] = -sinpi(2x) * sinpi(y)^2
            end
            phase = PhaseField(D2Q9(), (N, N); mobility = M, width = W, T = Float64,
                               initial = pf_ball((0.5N + 0.5, 0.75N + 0.5), 0.15N, W))
            φ0 = scalar(phase)
            nsteps = round(Int, period * N / U)
            pf_reversing_flow!(phase, u0, U, nsteps ÷ 2 * 2)
            φ = scalar(phase)
            return (; l1 = pf_l1(φ, φ0), mass = sum(φ) / sum(φ0) - 1, lo = minimum(φ), hi = maximum(φ))
        end
        r64, r128 = vortex(64), vortex(128)
        @test r128.l1 < 0.03
        @test r128.l1 < r64.l1 / 2
        @test abs(r128.mass) < 1e-12
        @test -1e-3 < r128.lo && r128.hi < 1 + 1e-3
    end

    @testset "3D: translating sphere and deformation flow" begin
        N, W, U = 32, 4, 0.04
        phase = PhaseField(D3Q19(), (N, N, N); mobility = 0.01, width = W, T = Float64, velocity = (U, U, U),
                           initial = pf_ball(ntuple(_ -> (N + 1) / 2, 3), N / 4, W))
        step!(phase, zero(phase.u), 300)
        φ0 = scalar(phase)
        φ1 = scalar(step!(phase, round(Int, N / U)))
        φ2 = scalar(step!(phase, round(Int, N / U)))
        @test pf_l2(φ1, φ0) < 0.02
        @test pf_l2(φ2, φ1) < 5e-3
        @test abs(sum(φ2) / sum(φ0) - 1) < 1e-12
        @test -1e-3 < minimum(φ2) && maximum(φ2) < 1 + 1e-3
        ## Symmetric under permuting the three axes
        @test maximum(abs, φ2 .- permutedims(φ2, (2, 3, 1))) < 1e-6

        ## LeVeque deformation flow (half the stretching, T = 1.5). The lattice is coarse, so the error is large
        u0 = zeros(N, N, N, 3)
        for k in 1:N, j in 1:N, i in 1:N
            x, y, z = (i - 0.5) / N, (j - 0.5) / N, (k - 0.5) / N
            u0[i, j, k, 1] = 2 * sinpi(x)^2 * sinpi(2y) * sinpi(2z)
            u0[i, j, k, 2] = -sinpi(2x) * sinpi(y)^2 * sinpi(2z)
            u0[i, j, k, 3] = -sinpi(2x) * sinpi(2y) * sinpi(z)^2
        end
        deform = PhaseField(D3Q19(), (N, N, N); mobility = 0.01, width = W, T = Float64,
                            initial = pf_ball(ntuple(_ -> 0.35N + 0.5, 3), 0.15N, W))
        φ0 = scalar(deform)
        pf_reversing_flow!(deform, u0, U, round(Int, 1.5 * N / U))
        φ = scalar(deform)
        @test pf_l1(φ, φ0) < 0.5
        @test abs(sum(φ) / sum(φ0) - 1) < 1e-12
        @test -0.02 < minimum(φ) && maximum(φ) < 1.02
    end

    @testset "one-way coupling to the flow $(nameof(typeof(lat))) $(nameof(typeof(streaming)))" for
        lat in (D2Q9(), D3Q19()), streaming in (TwoGrid(), EsotericPull())

        ## A droplet in a channel driven by a body force. The flow is not affected by the phase field
        D, n = spacedim(lat), 20
        dims = (32, ntuple(_ -> 6, D - 2)..., n)
        make() = Simulation(lat, dims; T = Float64, collision = TRT(ν = 0.1), streaming,
                            force = ntuple(d -> d == 1 ? 2e-5 : 0, D),
                            solid = (I...) -> I[end] == 1 || I[end] == n)
        sim, alone = make(), make()
        step!(sim, 500)
        step!(alone, 500)
        initial = (I...) -> interface_profile(5 - hypot(I[1] - 10, I[end] - 10.5), 3)
        phase = PhaseField(sim; mobility = 0.02, width = 3, initial)
        @test phase.flags === sim.flags
        @test isempty(phase.u)
        ## Same result as passing the velocity field as an array
        manual = PhaseField(lat, dims; mobility = 0.02, width = 3, T = Float64, initial,
                            velocity = velocity(sim), solid = (I...) -> I[end] == 1 || I[end] == n)
        φ0 = scalar(phase)
        @test φ0 == scalar(manual)
        for _ in 1:300
            step!(sim)
            step!(phase, sim)
            step!(manual, sim.u)
            step!(alone)
        end
        φ = scalar(phase)
        @test φ == scalar(manual)
        @test phase.nsteps == 300
        @test velocity(sim) == velocity(alone)
        @test abs(sum(φ) / sum(φ0) - 1) < 1e-12
        ## The droplet is carried downstream (about 300 u at the center velocity)
        fluid = .!issolid(sim)
        umax = maximum(velocity(sim)[fluid, 1])
        @test 0.5 * 300 * umax < pf_centroid(φ, 1) - pf_centroid(φ0, 1) < 300 * umax
        @test -1e-3 < minimum(φ) && maximum(φ) < 1 + 1e-3
    end
end
