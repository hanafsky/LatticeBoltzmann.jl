using LatticeBoltzmann
using LatticeBoltzmann: equilibrium, moments, collide, with_precision
using LatticeBoltzmann: esoteric_step!, StaticWalls, MovingWalls, OpenBoundaries, open_flag, SVector
using Test

# The tests of the old implementation are at the tag v0.1.0.

const LATTICES = (D2Q9(), D3Q19(), D3Q27())

# The suite is split into groups so that CI can run them in parallel (see .github/workflows/CI.yml).
# LBM_TEST_GROUP selects one group: "core", "physics" or "adjoint_mpi". Unset or "all" runs everything.
# Files that share helpers (validation.jl with regularized.jl and cumulant.jl, geometry_stl.jl with
# mesh_links.jl, wall_links.jl and scalar_walls.jl, scalar_boundaries.jl with electrokinetics.jl) must stay in the same group.
const TEST_GROUP = get(ENV, "LBM_TEST_GROUP", "all")
TEST_GROUP in ("all", "core", "physics", "adjoint_mpi") ||
    error("unknown LBM_TEST_GROUP = $(repr(TEST_GROUP)); use core, physics, adjoint_mpi or all")
ingroup(g) = TEST_GROUP == "all" || TEST_GROUP == g

# Flow between parallel plates. Both ends of the last axis are solid, and the walls lie halfway between the
# solid and fluid nodes. The channel width is H = n - 2 and the distance from the wall is y = j - 3/2.
function channel(lattice, n; kwargs...)
    D = spacedim(lattice)
    dims = (ntuple(_ -> 4, D - 1)..., n)
    wall = (I...) -> I[end] == 1 || I[end] == n
    return Simulation(lattice, dims; solid = wall, kwargs...)
end

# An array that records the indices read and written. Used to check that, with in-place streaming,
# the reads and writes of different nodes do not overlap.
struct Recording{T,N} <: AbstractArray{T,N}
    data::Array{T,N}
    reads::Vector{NTuple{N,Int}}
    writes::Vector{NTuple{N,Int}}
end
Recording(data::Array{T,N}) where {T,N} = Recording(data, NTuple{N,Int}[], NTuple{N,Int}[])
Base.size(A::Recording) = size(A.data)
Base.getindex(A::Recording{T,N}, I::Vararg{Int,N}) where {T,N} = (push!(A.reads, I); A.data[I...])
Base.setindex!(A::Recording{T,N}, v, I::Vararg{Int,N}) where {T,N} = (push!(A.writes, I); A.data[I...] = v)

# Profile of the velocity along the first axis, on the column at the centre of the channel.
function profile(sim)
    u = velocity(sim)
    D = ndims(u) - 1
    n = size(u, D)
    return [u[ntuple(_ -> 1, D - 1)..., j, 1] for j in 2:n-1]
end

if ingroup("core")
@testset "LatticeBoltzmann.jl" begin
    @testset "lattice $(nameof(typeof(lat)))" for lat in LATTICES
        D, Q = spacedim(lat), nq(lat)
        c, w = velocities(lat), weights(lat, Float64)
        @test length(c) == length(w) == Q
        @test sum(w) ≈ 1
        @test all(iszero, c[1])
        @test all(c[opposite(q)] == -c[q] for q in 1:Q)
        @test all(opposite(opposite(q)) == q for q in 1:Q)
        @test allunique(c)
        ## isotropy of the moments up to second order (the speed of sound squared is 1/3)
        @test all(abs(sum(w[q] * c[q][a] for q in 1:Q)) < 1e-15 for a in 1:D)
        @test all(sum(w[q] * c[q][a] * c[q][b] for q in 1:Q) ≈ (a == b) / 3 for a in 1:D, b in 1:D)
        ## the third-order moments vanish
        @test all(abs(sum(w[q] * c[q][a] * c[q][b] * c[q][d] for q in 1:Q)) < 1e-15
                  for a in 1:D, b in 1:D, d in 1:D)
        ## the fourth-order moments are isotropic: Σ w c_a c_b c_d c_e = (δab δde + δad δbe + δae δbd) / 9
        δ(i, j) = i == j
        @test all(sum(w[q] * c[q][a] * c[q][b] * c[q][d] * c[q][e] for q in 1:Q) ≈
                  (δ(a, b) * δ(d, e) + δ(a, d) * δ(b, e) + δ(a, e) * δ(b, d)) / 9
                  for a in 1:D, b in 1:D, d in 1:D, e in 1:D)
        ## opposite pairs have equal weights, so that the odd-order moments vanish exactly
        @test all(w[opposite(q)] == w[q] for q in 1:Q)
        ## the weights are built from rationals, so their sum stays 1 at lower precision
        @test weights(lat, Rational{Int}) isa NTuple{Q,Rational{Int}}
        @test sum(weights(lat, Rational{Int})) == 1
        @test weights(lat, Float32) isa NTuple{Q,Float32}
        @test sum(weights(lat, Float32)) ≈ 1
    end

    @testset "equilibrium and collision $(nameof(typeof(lat))) $T" for lat in LATTICES, T in (Float32, Float64)
        D, Q = spacedim(lat), nq(lat)
        V = LatticeBoltzmann.SVector{D,T}
        ρ = T(1.1)
        u = V(ntuple(d -> T(0.02) * d, D))
        zeroF = zero(V)
        ## the distributions are stored with the weights subtracted, the density as the deviation δρ = ρ - 1
        feq = equilibrium(ρ - 1, u, lat)
        @test feq isa NTuple{Q,T}
        δρ2, u2 = moments(feq, lat, zeroF)
        @test 1 + δρ2 ≈ ρ
        @test u2 ≈ u
        ## the state at rest is exactly zero
        @test all(iszero, equilibrium(zero(T), zero(V), lat))

        ## with distributions moved away from equilibrium, the collision conserves mass and changes the
        ## momentum by exactly the force
        fl = ntuple(q -> feq[q] * (1 + T(0.01) * T(sin(q))), Q)
        F = V(ntuple(d -> T(1e-3) / d, D))
        c = velocities(lat)
        for op in (BGK(τ = 0.8), TRT(τ = 0.8), TRT(ν = 0.05, Λ = 0.25))
            opT = with_precision(T, op)
            δρl, ul = moments(fl, lat, F)
            fo = collide(opT, fl, δρl, ul, lat, F)
            @test fo isa NTuple{Q,T}
            @test sum(fo) ≈ sum(fl)
            @test sum(fo[q] * c[q] for q in 1:Q) ≈ sum(fl[q] * c[q] for q in 1:Q) + F rtol = 100eps(T)
        end
    end

    @testset "specifying the collision operator" begin
        @test viscosity(BGK(ν = 0.1)) ≈ 0.1
        @test viscosity(BGK(τ = 0.8)) ≈ 0.1
        @test viscosity(TRT(ν = 0.1)) ≈ 0.1
        trt = TRT(τ = 0.8)
        @test (1 / trt.ωp - 0.5) * (1 / trt.ωm - 0.5) ≈ 3 / 16
        @test_throws ArgumentError BGK()
        @test_throws ArgumentError BGK(ν = 0.1, τ = 0.8)
        ## τ ≤ 1/2 (ν ≤ 0) and non-finite values are rejected by every operator built from ν or τ
        for Op in (BGK, TRT, Regularized, RecursiveRegularized, CentralMoment, Cumulant)
            for bad in (0.5, 1 // 2, 0.4, 0, -1.0, NaN, Inf, -Inf)
                @test_throws ArgumentError Op(τ = bad)
            end
            for bad in (0, 0.0, -0.01, -1 // 10, NaN, Inf, -Inf, 1e-20)
                @test_throws ArgumentError Op(ν = bad)
            end
            ## Values just above the limit are accepted
            @test Op(τ = 0.5 + 1e-6) isa Op
            @test Op(ν = 1e-6) isa Op
        end
        @test_throws "relaxation time τ must be a finite number above 1/2" BGK(τ = 0.5)
        @test_throws "kinematic viscosity ν must be a positive finite number" BGK(ν = 0)
        ## The relaxation rates of valid inputs are unchanged
        @test BGK(ν = 0.1).ω === 1 / (3 * 0.1 + 0.5)
        @test BGK(τ = 0.8).ω === 1 / 0.8
        @test TRT(τ = 0.8, Λ = 1 / 4).ωm === 1 / ((1 / 4) / (0.8 - 0.5) + 0.5)
        ## The magic parameter of TRT must be positive: Λ ≤ 0 would put τ⁻ at or below 1/2
        for bad in (0, -3 / 16, NaN, Inf, 1e-20, 1e308)   # the last two round τ⁻ to 1/2 or overflow it
            @test_throws ArgumentError TRT(τ = 0.8, Λ = bad)
        end
        ## Float32, integer and rational τ, ν and Λ are accepted (TRT(τ = 0.8f0) was a MethodError) and
        ## promoted to one floating-point type
        for Op in (BGK, TRT, Regularized, RecursiveRegularized, CentralMoment, Cumulant)
            @test Op(τ = 0.8f0) isa Op{Float32}
            @test viscosity(Op(τ = 0.8f0)) ≈ 0.1f0
            for kw in ((τ = 1,), (τ = 4 // 5,), (ν = 0.1f0,), (ν = 1 // 10,), (ν = 1,))
                @test Op(; kw...) isa Op{Float64}
            end
            @test LatticeBoltzmann.shear_relaxation(Op(τ = 4 // 5)) === LatticeBoltzmann.shear_relaxation(Op(τ = 0.8))
        end
        @test TRT(τ = 0.8f0, Λ = 1 // 4) isa TRT{Float32}
        @test TRT(τ = 0.8f0, Λ = 0.25f0) isa TRT{Float32}
        @test TRT(τ = 0.8f0, Λ = 1) isa TRT{Float32}
        @test TRT(τ = 0.8f0, Λ = 0.25) isa TRT{Float64}
        @test TRT(τ = 1, Λ = 1 // 4).ωm === 1 / ((1 / 4) / (1 - 0.5) + 0.5)
        ## The exact default Λ = 3//16 gives the same Float64 rates as the former 3/16
        for τ in (0.5001, 0.7, 0.8, 1.0, 1.23456789, 10.0)
            @test TRT(; τ).ωp === 1 / τ
            @test TRT(; τ).ωm === 1 / ((3 / 16) / (τ - 0.5) + 0.5)
        end
        ## A rate just inside (0, 2) must stay inside after the promotion to the type of τ
        @test_throws ArgumentError Cumulant(τ = 0.8f0, ωb = 1999999999 // 1000000000)
        @test (1 / TRT(τ = 0.8f0).ωp - 0.5f0) * (1 / TRT(τ = 0.8f0).ωm - 0.5f0) ≈ 3 / 16
        @test Smagorinsky(TRT(τ = 0.8f0); C = 1 // 10).op isa TRT{Float32}
        @test WALE(BGK(τ = 1); C = 1).constant === 1.0
        ## A rate valid in double precision that rounds to 2 (zero viscosity) in the precision of the
        ## simulation is rejected when the Simulation is built: ω = 1/(1/2 + 3e-9) is 2.0f0 in Float32
        tiny = (BGK(ν = 1e-9), TRT(ν = 1e-9), Regularized(ν = 1e-9), RecursiveRegularized(ν = 1e-9),
                CentralMoment(ν = 1e-9), Cumulant(ν = 1e-9), Smagorinsky(BGK(ν = 1e-9)), WALE(TRT(ν = 1e-9)))
        for op in tiny
            @test_throws "too small for Float32" Simulation(D2Q9(), (6, 5); collision = op)
            @test_throws ArgumentError Simulation(D2Q9(), (6, 5); collision = op, storage = FP16S())
            @test Simulation(D2Q9(), (6, 5); collision = op, T = Float64) isa Simulation{2,9,Float64}
        end
        ## The other rates are checked too: τ⁻ of TRT with a tiny Λ, ωb of the central-moment family
        @test_throws "antisymmetric part of TRT" Simulation(D2Q9(), (6, 5); collision = TRT(τ = 0.8, Λ = 1e-9))
        @test_throws "ωb" Simulation(D2Q9(), (6, 5); collision = Cumulant(ν = 0.1, ωb = 2 - 1e-9))
        @test_throws "ωh" Simulation(D2Q9(), (6, 5); collision = CentralMoment(ν = 0.1, ωh = 1e-50))
        @test_throws "too large for Float32" Simulation(D2Q9(), (6, 5); collision = BGK(τ = 1e50))
        ## Rates close to 2 that stay below 2 after rounding are accepted, and keep their value
        sim = Simulation(D2Q9(), (6, 5); collision = BGK(τ = 0.5001))
        @test sim.collision.ω === Float32(1 / 0.5001) < 2
        @test Simulation(D2Q9(), (6, 5); collision = BGK{Float32}(prevfloat(2.0f0))).collision.ω === prevfloat(2.0f0)
        ## The rates scaled by a sponge layer are checked too (the extreme factors)
        @test_throws "antisymmetric part of TRT" Simulation(D2Q9(), (6, 5); collision = TRT(τ = 0.8, Λ = 1e-8),
                                                            sponge = fill(10, 6, 5))
        @test_throws "rounds to 0" Simulation(D2Q9(), (6, 5); collision = BGK(τ = 1e8), sponge = fill(1e38, 6, 5))
        @test Simulation(D2Q9(), (6, 5); collision = TRT(τ = 0.8, Λ = 1e-8)) isa Simulation
    end

    @testset "loosely typed inputs become concrete types" begin
        sim = Simulation(D2Q9(), [8, 8]; collision = BGK(ν = 1 // 10), force = [1e-5, 0])
        @test sim isa Simulation{2,9,Float32}
        @test isconcretetype(typeof(sim))
        @test sim.collision isa BGK{Float32}
        @test size(sim) == (8, 8)
        @test_throws ArgumentError Simulation(D2Q9(), (8, 8, 8); collision = BGK(ν = 0.1))
        step!(sim, 3)
        @test sim.nsteps == 3
        @test sum(density(sim)) ≈ 64
    end

    @testset "Poiseuille $(nameof(typeof(lat))) $(nameof(typeof(op)))" for lat in LATTICES,
        op in (BGK(τ = 0.5 + sqrt(3 / 16)), TRT(τ = 0.8))

        ## with Λ = 3/16 the parabolic profile is reproduced to rounding error
        n, umax = 18, 0.05
        H = n - 2
        ν = viscosity(op)
        g = 8ν * umax / H^2
        force = (g, ntuple(_ -> 0, spacedim(lat) - 1)...)
        sim = channel(lat, n; collision = op, force, T = Float64)
        step!(sim, 12_000)
        y = (2:n-1) .- 1.5
        exact = @. g / (2ν) * y * (H - y)
        @test maximum(abs, profile(sim) .- exact) / umax < 1e-10
        @test sum(density(sim)[.!issolid(sim)]) ≈ count(!, issolid(sim))
    end

    @testset "Poiseuille, second-order convergence" begin
        ## with Λ ≠ 3/16 the wall position shifts, and the error falls with the square of the grid spacing
        errs = map((10, 18, 34)) do n
            H, umax, op = n - 2, 0.05, BGK(τ = 0.8)
            ν = viscosity(op)
            g = 8ν * umax / H^2
            sim = channel(D2Q9(), n; collision = op, force = (g, 0), T = Float64)
            step!(sim, 60 * H^2)
            y = (2:n-1) .- 1.5
            maximum(abs, profile(sim) .- @. g / (2ν) * y * (H - y)) / umax
        end
        @test 3.9 < errs[1] / errs[2] < 4.1
        @test 3.9 < errs[2] / errs[3] < 4.1
    end

    @testset "Couette $(nameof(typeof(lat)))" for lat in LATTICES
        ## only the top wall moves. The steady solution is linear and halfway bounce-back reproduces it exactly
        n, U = 18, 0.05
        H = n - 2
        D = spacedim(lat)
        lid = (I...) -> I[end] == n ? (U, ntuple(_ -> 0, D - 1)...) : ntuple(_ -> 0, D)
        sim = channel(lat, n; collision = TRT(τ = 0.8), wall_velocity = lid, T = Float64)
        step!(sim, 12_000)
        y = (2:n-1) .- 1.5
        @test maximum(abs, profile(sim) .- U .* y ./ H) / U < 1e-10
    end

    @testset "fields right after construction are the given initial fields" begin
        ## density and velocity keep the given values, even with a body force or a non-equilibrium part
        N, k = 16, 2π / 16
        ρ0 = (i, j) -> 1 + 0.01 * cos(k * (i - 1))
        u0 = (i, j) -> (0.02 * sin(k * (j - 1)), 0.01 * cos(k * (i - 1)))
        for op in (BGK(ν = 0.1), TRT(ν = 0.1)), nonequilibrium in (true, false)
            sim = Simulation(D2Q9(), (N, N); collision = op, T = Float64, force = (1e-3, -2e-3),
                             density = ρ0, velocity = u0, nonequilibrium)
            @test sim.nsteps == 0
            @test density(sim) ≈ [ρ0(i, j) for i in 1:N, j in 1:N] rtol = 1e-13
            u = velocity(sim)
            @test u[:, :, 1] ≈ [u0(i, j)[1] for i in 1:N, j in 1:N] rtol = 1e-12
            @test u[:, :, 2] ≈ [u0(i, j)[2] for i in 1:N, j in 1:N] rtol = 1e-12
        end
    end

    @testset "EsotericPull matches TwoGrid $(nameof(typeof(lat))) $(nameof(typeof(op))) U = $U" for
        lat in LATTICES, op in (BGK(τ = 0.9), TRT(τ = 0.8)), U in (0.0, 0.05)

        ## a channel with an obstacle that is not aligned with the lattice. Driven by a body force, with the
        ## top wall moving at velocity U. Starts from a non-uniform initial field and compares after both
        ## even and odd numbers of steps
        D, n = spacedim(lat), 12
        dims = (ntuple(d -> 6 + d, D - 1)..., n)
        solid = (I...) -> I[end] == 1 || I[end] == n || sum(abs2, I .- 5) < 5
        make(streaming) = Simulation(lat, dims; collision = op, T = Float64, streaming, solid,
            force = ntuple(d -> d == 1 ? 1e-4 : -2e-5, D),
            wall_velocity = (I...) -> ntuple(d -> d == 1 && I[end] == n ? U : 0.0, D),
            density = (I...) -> 1 + 0.01 * sin(I[1]),
            velocity = (I...) -> ntuple(d -> 0.01 * cos(I[1] + d), D))
        a, b = make(TwoGrid()), make(EsotericPull())
        @test length(b.ftmp) == 0
        for nsteps in (0, 1, 2, 7, 40)
            step!(a, nsteps - a.nsteps)
            step!(b, nsteps - b.nsteps)
            @test velocity(b) ≈ velocity(a) rtol = 1e-12
            @test density(b) ≈ density(a) rtol = 1e-13
        end
    end

    @testset "EsotericPull: no read/write overlap between nodes $(nameof(typeof(lat))) $(nameof(typeof(walls))) P = $P" for
        lat in LATTICES, walls in (StaticWalls(), MovingWalls(), OpenBoundaries()), P in (false, true)

        ## process the nodes one at a time and record where each reads and writes the distribution array.
        ## To be safe in parallel, no node may read or write a location that another node writes
        D, Q = spacedim(lat), nq(lat)
        dims = ntuple(d -> 4 + d, D)
        flags = zeros(UInt8, dims)
        for I in CartesianIndices(dims)
            ## a layout with walls, an isolated solid node and fluid that crosses the periodic boundary
            (I[D] == 1 || sum(abs2, Tuple(I) .- 3) <= 1) && (flags[I] = 0x01)
        end
        u = zeros(dims..., D)
        u[flags .== 0x01, 1] .= 0.05
        ρ = ones(dims)
        if walls isa OpenBoundaries
            ## one velocity-boundary node and one density-boundary node (the normal is lattice velocity 2)
            flags[CartesianIndex(ntuple(d -> d == D ? 2 : 1, D))] = open_flag(0x02, 2)
            flags[CartesianIndex(ntuple(d -> d == D ? 3 : 1, D))] = open_flag(0x03, 2)
        end
        f = Recording(0.01 .* rand(dims..., Q))
        op, F = with_precision(Float64, TRT(τ = 0.8)), zero(SVector{D,Float64})
        readers, writers = Dict{NTuple{D + 1,Int},Vector{Int}}(), Dict{NTuple{D + 1,Int},Vector{Int}}()
        for (node, I) in enumerate(CartesianIndices(dims))
            empty!(f.reads)
            empty!(f.writes)
            esoteric_step!(f, flags, ρ, u, lat, op, F, walls, I, Val(P))
            if flags[I] == 0x01
                ## a solid node writes, if at all, only its own rest slot
                @test all(==((Tuple(I)..., 1)), f.writes)
                walls isa StaticWalls || @test isempty(f.reads) && isempty(f.writes)
            else
                @test length(f.reads) == Q && allunique(f.reads)
                @test length(f.writes) == Q && allunique(f.writes)
            end
            foreach(loc -> push!(get!(readers, loc, Int[]), node), f.reads)
            foreach(loc -> push!(get!(writers, loc, Int[]), node), f.writes)
        end
        @test all(allequal, values(writers))
        @test all(loc -> all(==(writers[loc][1]), get(readers, loc, Int[])), keys(writers))
    end

    @testset "padding of the distribution array" begin
        pad, crowding = LatticeBoltzmann._storage_padding, LatticeBoltzmann._stream_crowding
        ## no padding unless the plane size is a multiple of the cache ways, and none for small simulations
        @test pad(D2Q9(), (1000, 1000), 4) == (0, 0)
        @test pad(D3Q19(), (100, 100, 100), 4) == (0, 0, 0)
        @test pad(D2Q9(), (8, 8), 8) == (0, 0)
        ## with power-of-two dims all the streams fall into the same set. Padding brings this to 4 or fewer
        for (lat, dims, s) in ((D2Q9(), (1024, 1024), 4), (D2Q9(), (1024, 1024), 8),
                               (D3Q19(), (128, 128, 128), 4), (D3Q27(), (128, 128, 128), 8),
                               (D3Q19(), (96, 96, 96), 4), (D2Q9(), (1000, 1024), 4))
            p = pad(lat, dims, s)
            @test crowding(lat, dims, s)[1] > 8
            @test any(>(0), p) && all(in(0:4), p)
            @test crowding(lat, dims .+ p, s)[1] <= 4
        end
    end

    @testset "contents of the padded array" begin
        A = rand(Float32, 3, 4, 5)
        B = LatticeBoltzmann._padded(A, (2, 1))
        @test size(B) == (5, 5, 5)
        @test B[1:3, 1:4, :] == A
        @test iszero(B[4:5, :, :]) && iszero(B[:, 5:5, :])
        @test LatticeBoltzmann._padded(A, (0, 0)) === A
    end

    @testset "padding does not change the result $(nameof(typeof(lat))) $(nameof(typeof(streaming))) U = $U" for
        (lat, dims) in ((D2Q9(), (64, 64)), (D3Q19(), (16, 16, 16))),
        streaming in (TwoGrid(), EsotericPull()), U in (0.0, 0.05)

        ## with dims that get padding, matches bit for bit a simulation whose arrays have the padding removed
        D = spacedim(lat)
        make() = Simulation(lat, dims; collision = TRT(τ = 0.8), T = Float32, streaming,
            solid = (I...) -> I[end] == 1 || I[end] == dims[end] || sum(abs2, I .- 6) < 6,
            force = ntuple(d -> d == 1 ? 1e-4 : -2e-5, D),
            wall_velocity = (I...) -> ntuple(d -> d == 1 && I[end] == dims[end] ? U : 0.0, D),
            velocity = (I...) -> ntuple(d -> 0.01 * cos(I[1] + d), D))
        a, b = make(), make()
        @test size(a.f)[1:D] != dims && size(a.f, D + 1) == nq(lat)
        b.f = b.f[axes(b.flags)..., :]
        isempty(b.ftmp) || (b.ftmp = b.ftmp[axes(b.flags)..., :])
        for nsteps in (0, 1, 8)
            step!(a, nsteps - a.nsteps)
            step!(b, nsteps - b.nsteps)
            @test reinterpret(UInt32, velocity(a)) == reinterpret(UInt32, velocity(b))
            @test reinterpret(UInt32, density(a)) == reinterpret(UInt32, density(b))
        end
        if streaming isa TwoGrid && U == 0
            body = (I...) -> sum(abs2, I .- 6) < 6
            @test wall_force(a, body) == wall_force(b, body)
        end
    end

    @testset "step count checks $(nameof(typeof(streaming)))" for streaming in (TwoGrid(), EsotericPull())
        sim = Simulation(D2Q9(), (4, 4); collision = BGK(ν = 0.1), streaming,
                         velocity = (i, j) -> (0.01 * i, 0.0))
        u0 = velocity(sim)
        @test step!(sim, 0) === sim
        @test step!(sim, UInt(0)).nsteps == 0
        @test_throws ArgumentError step!(sim, -1)
        @test sim.nsteps == 0
        @test velocity(sim) == u0
        @test step!(sim, UInt(3)).nsteps == 3
    end

    @testset "Float32" begin
        n, umax, op = 18, 0.05, TRT(τ = 0.8)
        H, ν = n - 2, viscosity(op)
        g = 8ν * umax / H^2
        sim = channel(D2Q9(), n; collision = op, force = (g, 0))
        step!(sim, 12_000)
        @test eltype(velocity(sim)) == Float32
        y = (2:n-1) .- 1.5
        ## the distributions are stored with the weights subtracted, so even in single precision the
        ## rounding error is below 1e-4
        @test maximum(abs, profile(sim) .- @. g / (2ν) * y * (H - y)) / umax < 1e-4

        ## rounding error does not grow at small velocities: measured against the same simulation in double
        ## precision
        N, k = 32, 2π / 32
        tg(T, u0) = Float64.(velocity(step!(Simulation(D2Q9(), (N, N); collision = BGK(ν = 0.05), T,
            velocity = (i, j) -> (-u0 * cos(k * (i - 1)) * sin(k * (j - 1)),
                                  u0 * sin(k * (i - 1)) * cos(k * (j - 1)))), N^2 ÷ 4)))
        for u0 in (1e-2, 1e-4)
            u32, u64 = tg(Float32, u0), tg(Float64, u0)
            @test sqrt(sum(abs2, u32 .- u64) / sum(abs2, u64)) < 1e-4
        end
    end
end
end # ingroup("core")

if ingroup("core")
    include("validation.jl")
    include("open_boundaries.jl")
    include("outflow.jl")
    include("tuning.jl")
    include("storage16.jl")
    include("time_dependent_open_bc.jl")
    include("geometry_sdf.jl")
    include("geometry_stl.jl")
    include("geometry_isosurface.jl")
    include("geometry_fixture.jl")
    include("interpolated.jl")
    include("vtk.jl")
    include("moving_walls.jl")
    include("mesh_links.jl")
    include("wall_links.jl")
    include("scalar.jl")
    include("scalar_boundaries.jl")
    include("scalar_diffusivity.jl")
    include("scalar_walls.jl")   # uses the meshes of geometry_stl.jl
    include("poisson.jl")
    include("electrokinetics.jl")
    include("electrode.jl")
    include("regularized.jl")
    include("cumulant.jl")
    include("sponge.jl")
    include("units.jl")
    include("units_unitful.jl")   # after units.jl, which runs without Unitful loaded
    include("skills.jl")
    include("readme.jl")
    include("commonsolve.jl")
    include("plots.jl")
end
if ingroup("physics")
    include("phasefield.jl")
    include("twophase.jl")
    include("contact_angle.jl")
    include("turbulence.jl")
    include("porosity.jl")
    include("force_field.jl")
    include("open_force.jl")
    include("thermal.jl")
    include("turbulent_prandtl.jl")
    include("thermal_walls.jl")
    include("conjugate_heat.jl")
    include("solid_bodies.jl")
    include("reference.jl")
    include("kolmogorov.jl")
    include("openings.jl")
    include("refinement.jl")
    include("visualization.jl")
end
if ingroup("adjoint_mpi")
    include("adjoint.jl")
    include("parameter_identification.jl")
    include("checkpointing.jl")
    include("learned.jl")
    include("topology.jl")
    include("shape.jl")
end

# MPI is a weak dependency. If it loads, test domain decomposition and the halo exchange (package
# extension LatticeBoltzmannMPIExt). With `Pkg.test` it comes from `[extras]`. On CI, failing to load
# it is a failure.
const HAS_MPI = try
    @eval using MPI
    true
catch
    false
end
if !ingroup("adjoint_mpi")
    # the MPI tests belong to the adjoint_mpi group
elseif HAS_MPI
    include("mpi.jl")
elseif get(ENV, "CI", "false") == "true"
    @test HAS_MPI
end
