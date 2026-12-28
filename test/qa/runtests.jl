# Static analysis and quality checks. JET requires a newer Julia, so these run in an environment separate
# from the main tests.
#
#     julia --project=test/qa test/qa/runtests.jl

using LatticeBoltzmann
using LatticeBoltzmann: pull, moments, collide, with_precision, SVector, StaticWalls, MovingWalls
using LatticeBoltzmann: esoteric_step!, OpenBoundaries, open_flag
using LatticeBoltzmann: scalar_stream_collide!, scalar_macroscopic!, ScalarBoundaries, UniformSource, NodeSource
using LatticeBoltzmann: phase_stream_collide!, phase_pull_sum!
using LatticeBoltzmann: poisson_apply, poisson_gradient
using LatticeBoltzmann: twophase_stream_collide!
using LatticeBoltzmann: adjoint_collide!, adjoint_stream!, stream_collide!, Brinkman, VELOCITY_BC, DENSITY_BC
using LatticeBoltzmann: InterpolatedAdjoint, adjoint_stream_interpolated!, adjoint_wall_distance!
using LatticeBoltzmann: StoredArray, encode_storage, store!
using Test
using JET
using Aqua

# The body of a kernel (the update of one node), checked as a plain function without the `@kernel` shell.
# The pull differs between stationary and moving walls, so check both.
function node_update(walls, f, flags, ρ, u, lat, op, F, I)
    fl, δρ, v = LatticeBoltzmann.node_state(pull(walls, f, flags, u, lat, I), flags[I], ρ, u, lat, F, I)
    return collide(op, fl, δρ, v, lat, F)
end

"""
    min_allocated(f, args...)

Bytes allocated by `f(args...)` in the steady state: the call is made twice, then measured up to ten
times, and the smallest measurement is returned (stopping at the first 0).

Every allocation check of this file goes through this function, so that they are all measured the
same way. Measuring a single call after a fixed number of warm-up calls is flaky (issue #69):

- KernelAbstractions (POCL on the CPU) caches per world age, and fills lazily: the kernel lookup in
  GPUCompiler (`cached_lookup`, about 160–750 B on a miss) and the job closure of a ThreadTeams team
  launch (about 130 B). Whether a launch runs on a team of threads, and whether it steals work, is
  decided from timings of earlier launches, so with several threads on a loaded machine the first
  team launch, and its allocation, can come at any call. With one thread (as in CI) there are no team
  launches.
- `@allocated` takes the difference of the allocation counter of all threads, so allocations of
  other tasks that run meanwhile (a launch may yield) are counted too.

Both only add bytes to some calls. An allocation in the code under test is made on every call, so it
is in every sample and in the minimum: the check stays as strict as before for it. The minimum only
hides allocations that skip at least one sample (one-off, or periodic with a period of more than one
call), which a single measurement after a warm-up would mostly miss as well.
"""
function min_allocated(f::F, args::Vararg{Any,N}) where {F,N}
    for _ in 1:2
        kept_call(f, args...)
    end
    best = typemax(Int)
    for _ in 1:10
        best = min(best, @allocated kept_call(f, args...))
        best == 0 && break
    end
    return best
end

# `f(args...)` with its result kept: the compiler may delete a call without side effects whose result
# is unused (`@allocated f(args...)` alone measures 0 B for `f(x) = [x]` on Julia 1.12). Not inlined:
# inlining would compile the body of every `f` once more (it doubled the time of the node-level
# testsets), and could move a small result to the stack.
kept_call(f::F, args::Vararg{Any,N}) where {F,N} = (Base.donotdelete(@noinline f(args...)); nothing)

# The Poisson solver starts from the given potential: reset it, so that every measured call does the
# same iterations
solve_from_zero!(s, ψ, f) = (fill!(ψ, 0); solve_poisson!(s, ψ, f))

# Pairs of lattice and collision operator. central-moment and cumulant are only for lattices whose velocity
# set is a tensor product (D2Q9, D3Q27). The relaxation rates are set away from the default 1, so that the
# higher-order terms do not vanish as constants.
const CENTRAL_OPERATORS = (CentralMoment(τ = 0.8, ωb = 1.2, ωh = 0.9), Cumulant(τ = 0.8, ωb = 1.2, ωh = 0.9))
const NODE_UPDATE_CASES = [
    [(lat, op) for lat in (D2Q9(), D3Q19(), D3Q27()),
                   op in (BGK(τ = 0.8), TRT(τ = 0.8), Regularized(τ = 0.8), RecursiveRegularized(τ = 0.8))]...,
    [(lat, op) for lat in (D2Q9(), D3Q27()), op in CENTRAL_OPERATORS]...]

@testset "QA" begin
    @testset "Aqua" begin
        Aqua.test_all(LatticeBoltzmann)
    end

    @testset "JET: whole package" begin
        JET.test_package(LatticeBoltzmann; target_modules = (LatticeBoltzmann,))
    end

    @testset "JET: node update $(nameof(typeof(lat))) $(nameof(typeof(op))) $T $(nameof(typeof(walls)))" for
        (lat, op) in NODE_UPDATE_CASES,
        T in (Float32, Float64), walls in (StaticWalls(), MovingWalls(), OpenBoundaries())

        D, Q = spacedim(lat), nq(lat)
        dims = ntuple(_ -> 4, D)
        f = rand(T, dims..., Q)
        flags = zeros(UInt8, dims)
        flags[1] = 0x01
        u = zeros(T, dims..., D)
        ρ = ones(T, dims)
        F = zero(SVector{D,T})
        opT = with_precision(T, op)
        I = CartesianIndex(ntuple(_ -> 2, D))
        ## check the open-boundary path on an open-boundary node itself
        walls isa OpenBoundaries && (flags[I] = open_flag(0x02, 2))

        ## types are inferred and there is no runtime dispatch
        @test_opt node_update(walls, f, flags, ρ, u, lat, opT, F, I)
        @test_call node_update(walls, f, flags, ρ, u, lat, opT, F, I)
        ## precision is kept and nothing is allocated
        @test node_update(walls, f, flags, ρ, u, lat, opT, F, I) isa NTuple{Q,T}
        @test min_allocated(node_update, walls, f, flags, ρ, u, lat, opT, F, I) == 0

        ## in-place streaming. Even and odd steps are different functions
        for par in (Val(false), Val(true))
            @test_opt esoteric_step!(f, flags, ρ, u, lat, opT, F, walls, I, par)
            @test_call esoteric_step!(f, flags, ρ, u, lat, opT, F, walls, I, par)
            @test min_allocated(esoteric_step!, f, flags, ρ, u, lat, opT, F, walls, I, par) == 0
        end
    end

    @testset "JET: node update with 16-bit storage $(nameof(typeof(lat))) $S $(nameof(typeof(walls)))" for
        lat in (D2Q9(), D3Q19()), S in (Float16, FP16S, FP16C),
        walls in (StaticWalls{false}(), StaticWalls{true}(), MovingWalls{true}(), OpenBoundaries())

        T = Float32
        D, Q = spacedim(lat), nq(lat)
        dims = ntuple(_ -> 4, D)
        f = StoredArray{T,S}(map(x -> encode_storage(S, x), rand(T, dims..., Q) .- T(0.5)))
        flags = zeros(UInt8, dims)
        flags[1] = 0x01
        u = zeros(T, dims..., D)
        ρ = ones(T, dims)
        F = zero(SVector{D,T})
        op = with_precision(T, TRT(τ = 0.8))
        I = CartesianIndex(ntuple(_ -> 2, D))
        walls isa OpenBoundaries && (flags[I] = open_flag(0x02, 2))

        @test_opt node_update(walls, f, flags, ρ, u, lat, op, F, I)
        @test_call node_update(walls, f, flags, ρ, u, lat, op, F, I)
        @test node_update(walls, f, flags, ρ, u, lat, op, F, I) isa NTuple{Q,T}
        @test min_allocated(node_update, walls, f, flags, ρ, u, lat, op, F, I) == 0
        fl = ntuple(q -> T(q) / 100, Val(Q))
        @test_opt store!(f, I, fl)
        @test min_allocated(store!, f, I, fl) == 0
        for par in (Val(false), Val(true))
            @test_opt esoteric_step!(f, flags, ρ, u, lat, op, F, walls, I, par)
            @test min_allocated(esoteric_step!, f, flags, ρ, u, lat, op, F, walls, I, par) == 0
        end
    end

    @testset "JET: scalar node update $(nameof(typeof(lat))) $T" for
        lat in (D2Q5(), D3Q7(), D2Q9(), D3Q19()), T in (Float32, Float64)

        D, Q = spacedim(lat), nq(lat)
        dims = ntuple(_ -> 4, D)
        g = rand(T, dims..., Q)
        gnew = similar(g)
        flags = zeros(UInt8, dims)
        flags[1] = 0x01
        u = rand(T, dims..., D) ./ 10
        φ = zeros(T, dims)
        ωs, ωa, φ₀ = T(0.7), T(1.6), T(1)
        I = CartesianIndex(ntuple(_ -> 2, D))

        @test_opt scalar_stream_collide!(gnew, g, flags, u, lat, ωs, ωa, φ₀, I)
        @test_call scalar_stream_collide!(gnew, g, flags, u, lat, ωs, ωa, φ₀, I)
        @test min_allocated(scalar_stream_collide!, gnew, g, flags, u, lat, ωs, ωa, φ₀, I) == 0
        @test_opt scalar_macroscopic!(φ, g, φ₀, lat, I)
        @test_call scalar_macroscopic!(φ, g, φ₀, lat, I)
        @test min_allocated(scalar_macroscopic!, φ, g, φ₀, lat, I) == 0

        ## With boundary conditions (every kind of node present) and sources
        kind = fill(LatticeBoltzmann.BC_NONE, dims)
        kind[1] = LatticeBoltzmann.BC_VALUE
        kind[2] = LatticeBoltzmann.BC_WALL
        kind[ntuple(_ -> 2, D)...] = LatticeBoltzmann.bc_open(LatticeBoltzmann.BC_INFLOW, velocities(lat)[2])
        kind[ntuple(_ -> 3, D)...] = LatticeBoltzmann.bc_open(LatticeBoltzmann.BC_OUTFLOW, velocities(lat)[3])
        bc = ScalarBoundaries(kind, rand(T, dims))
        for src in (nothing, UniformSource(T(1e-3)), NodeSource(rand(T, dims))), b in (nothing, bc),
            J in (I, CartesianIndex(ntuple(_ -> 3, D)))

            @test_opt scalar_stream_collide!(gnew, g, flags, u, lat, ωs, ωa, φ₀, b, src, J)
            @test_call scalar_stream_collide!(gnew, g, flags, u, lat, ωs, ωa, φ₀, b, src, J)
            @test min_allocated(scalar_stream_collide!, gnew, g, flags, u, lat, ωs, ωa, φ₀, b, src, J) == 0
        end
        ## The rates of a diffusivity per node
        for Λ in (nothing, T(1 / 4))
            κ = LatticeBoltzmann.NodeDiffusivity(rand(T, dims), Λ)
            @test_opt LatticeBoltzmann.relaxation_at(κ, lat, I)
            @test_call LatticeBoltzmann.relaxation_at(κ, lat, I)
            @test min_allocated(LatticeBoltzmann.relaxation_at, κ, lat, I) == 0
        end
        ## Conducting solids: a heat capacity per node
        flags[ntuple(_ -> 2, D)...] = LatticeBoltzmann.CONDUCTING
        C, low = ones(T, dims), T === Float64 ? nothing : zeros(T, dims)
        for (Λ, src, b) in ((nothing, nothing, nothing), (T(1 / 4), UniformSource(T(1e-3)), nothing), (T(1 / 4), NodeSource(rand(T, dims)), bc))
            lat isa Union{D2Q5,D3Q7} || continue
            κ = LatticeBoltzmann.NodeDiffusivity(rand(T, dims), Λ)
            args = (gnew, g, flags, u, lat, κ, C, low, one(T), φ₀, b, src, I)
            @test_opt LatticeBoltzmann.capacity_stream_collide!(args...)
            @test_call LatticeBoltzmann.capacity_stream_collide!(args...)
            @test min_allocated(LatticeBoltzmann.capacity_stream_collide!, args...) == 0
            args = (g, flags, φ, φ₀, C, low, one(T), src, lat, I)
            @test_opt LatticeBoltzmann.capacity_set!(args...)
            @test_call LatticeBoltzmann.capacity_set!(args...)
            @test min_allocated(LatticeBoltzmann.capacity_set!, args...) == 0
        end
        ## The links of interpolated walls
        ball = ScalarField(lat, ntuple(_ -> 8, D); κ = 0.1, T, shape = Sphere(ntuple(_ -> 4.1, D), 2.2), wall_value = 1.0)
        b, links = ball.boundary, ball.wall_links
        @test_opt LatticeBoltzmann.interpolated_wall_term(ball.g, b.kind, b.value, links, lat, 1)
        @test_call LatticeBoltzmann.interpolated_wall_term(ball.g, b.kind, b.value, links, lat, 1)
        @test min_allocated(LatticeBoltzmann.interpolated_wall_term, ball.g, b.kind, b.value, links, lat, 1) == 0
        for src in (UniformSource(T(1e-3)), NodeSource(rand(T, dims)))
            @test_opt scalar_macroscopic!(φ, g, flags, φ₀, src, lat, I)
            @test_call scalar_macroscopic!(φ, g, flags, φ₀, src, lat, I)
            @test min_allocated(scalar_macroscopic!, φ, g, flags, φ₀, src, lat, I) == 0
        end
    end

    # Adjoint node operations (hand-written VJP). The Enzyme version is checked in the main tests
    # (test/adjoint.jl, test/porosity.jl). Also check with porosity (Brinkman) and on open-boundary nodes
    # (velocity, density).
    @testset "JET: adjoint node operations $(nameof(typeof(lat))) $(nameof(typeof(op))) $T $case" for
        lat in (D2Q9(), D3Q19(), D3Q27()), op in (BGK(τ = 0.8), TRT(τ = 0.8)), T in (Float32, Float64),
        case in (:plain, :brinkman, :velocity_bc, :density_bc)

        D, Q = spacedim(lat), nq(lat)
        dims = ntuple(_ -> 4, D)
        f = rand(T, dims..., Q) ./ 10
        λ, μ = rand(T, dims..., Q), zeros(T, dims..., Q)
        flags = zeros(UInt8, dims)
        flags[1] = 0x01
        ρ, u = ones(T, dims), zeros(T, dims..., D)
        I = CartesianIndex(ntuple(_ -> 2, D))
        opT = case === :plain ? with_precision(T, op) : Brinkman(with_precision(T, op), fill(T(0.3), dims))
        gω, gF = zeros(T, dims..., length(relaxation_rates(opT))), zeros(T, dims..., D)
        gα = zeros(T, dims)
        open = case in (:velocity_bc, :density_bc)
        walls = open ? OpenBoundaries() : StaticWalls()
        if open
            flags[I] = open_flag(case === :velocity_bc ? VELOCITY_BC : DENSITY_BC, 2)
            opT.α[I] = 0
            u[I, 1] = T(0.02)
        end
        ## simulations with open boundaries have zero body force
        F = open ? zero(SVector{D,T}) : SVector{D,T}(ntuple(d -> T(0.01) * d, D))
        vjp = AnalyticVJP()
        ## with open boundaries, also check a plain fluid node
        for J in (open ? (I, CartesianIndex(ntuple(_ -> 3, D))) : (I,))
            @test_opt adjoint_collide!(μ, gω, gF, gα, λ, f, flags, ρ, u, lat, opT, F, vjp, walls, J)
            @test_call adjoint_collide!(μ, gω, gF, gα, λ, f, flags, ρ, u, lat, opT, F, vjp, walls, J)
            @test min_allocated(adjoint_collide!, μ, gω, gF, gα, λ, f, flags, ρ, u, lat, opT, F, vjp, walls, J) == 0
        end
        @test_opt adjoint_stream!(λ, μ, flags, lat, I)
        @test_call adjoint_stream!(λ, μ, flags, lat, I)
        @test min_allocated(adjoint_stream!, λ, μ, flags, lat, I) == 0

        ## interpolated bounce-back (issue #51). The distances include values on both sides of 1/2
        qw = T(0.3) .+ T(0.4) .* rand(T, dims..., Q)
        iw = InterpolatedAdjoint(qw)
        for J in (open ? (I, CartesianIndex(ntuple(_ -> 3, D))) : (I,))
            @test_opt adjoint_collide!(μ, gω, gF, gα, λ, f, flags, ρ, u, lat, opT, F, vjp, iw, J)
            @test_call adjoint_collide!(μ, gω, gF, gα, λ, f, flags, ρ, u, lat, opT, F, vjp, iw, J)
            @test min_allocated(adjoint_collide!, μ, gω, gF, gα, λ, f, flags, ρ, u, lat, opT, F, vjp, iw, J) == 0
        end
        @test_opt adjoint_stream_interpolated!(λ, μ, flags, qw, lat, I)
        @test_call adjoint_stream_interpolated!(λ, μ, flags, qw, lat, I)
        @test min_allocated(adjoint_stream_interpolated!, λ, μ, flags, qw, lat, I) == 0
        gq = zeros(T, dims..., Q)
        @test_opt adjoint_wall_distance!(gq, μ, f, flags, qw, lat, I)
        @test_call adjoint_wall_distance!(gq, μ, f, flags, qw, lat, I)
        @test min_allocated(adjoint_wall_distance!, gq, μ, f, flags, qw, lat, I) == 0
    end

    # Node update with porosity. Takes the per-node operator out of `Brinkman`, which wraps the operator,
    # and collides with it.
    @testset "JET: porous node update $(nameof(typeof(lat))) $(nameof(typeof(op))) $T" for
        (lat, op) in NODE_UPDATE_CASES, T in (Float32, Float64)

        D, Q = spacedim(lat), nq(lat)
        dims = ntuple(_ -> 4, D)
        f = rand(T, dims..., Q) ./ 10
        fnew = similar(f)
        flags = zeros(UInt8, dims)
        flags[1] = 0x01
        u, ρ = zeros(T, dims..., D), ones(T, dims)
        F = SVector{D,T}(ntuple(d -> T(0.01) * d, D))
        b = Brinkman(with_precision(T, op), fill(T(0.3), dims))
        I = CartesianIndex(ntuple(_ -> 2, D))
        node = LatticeBoltzmann.local_collision(b, I)
        @test node isa BrinkmanNode{typeof(b.op),T} && isbits(node)
        @test_opt LatticeBoltzmann.local_collision(b, I)
        for walls in (StaticWalls(), MovingWalls(), OpenBoundaries())
            @test_opt stream_collide!(fnew, f, flags, ρ, u, lat, b, F, walls, I)
            @test_call stream_collide!(fnew, f, flags, ρ, u, lat, b, F, walls, I)
            @test min_allocated(stream_collide!, fnew, f, flags, ρ, u, lat, b, F, walls, I) == 0
            for par in (Val(false), Val(true))
                @test_opt esoteric_step!(f, flags, ρ, u, lat, b, F, walls, I, par)
                @test min_allocated(esoteric_step!, f, flags, ρ, u, lat, b, F, walls, I, par) == 0
            end
        end
    end

    @testset "JET: node update with a per-node force $(nameof(typeof(lat))) $(nameof(typeof(op))) $T" for
        (lat, op) in NODE_UPDATE_CASES, T in (Float32, Float64)

        D, Q = spacedim(lat), nq(lat)
        dims = ntuple(_ -> 4, D)
        f = rand(T, dims..., Q) ./ 10
        fnew = similar(f)
        flags = zeros(UInt8, dims)
        flags[1] = 0x01
        u, ρ = zeros(T, dims..., D), ones(T, dims)
        F = LatticeBoltzmann.NodeForce{D,T}(rand(T, dims..., D) ./ 100)
        opT = with_precision(T, op)
        I = CartesianIndex(ntuple(_ -> 2, D))
        @test_opt LatticeBoltzmann.node_force(F, I)
        @test LatticeBoltzmann.node_force(F, I) isa SVector{D,T}
        for walls in (StaticWalls(), MovingWalls())
            @test_opt stream_collide!(fnew, f, flags, ρ, u, lat, opT, F, walls, I)
            @test_call stream_collide!(fnew, f, flags, ρ, u, lat, opT, F, walls, I)
            @test min_allocated(stream_collide!, fnew, f, flags, ρ, u, lat, opT, F, walls, I) == 0
            for par in (Val(false), Val(true))
                @test_opt esoteric_step!(f, flags, ρ, u, lat, opT, F, walls, I, par)
                @test min_allocated(esoteric_step!, f, flags, ρ, u, lat, opT, F, walls, I, par) == 0
            end
        end
        ## the open-boundary reconstruction with a force
        for t in (open_flag(VELOCITY_BC, 2), open_flag(DENSITY_BC, 3))
            flags[I] = t
            @test_opt stream_collide!(fnew, f, flags, ρ, u, lat, opT, F, OpenBoundaries(), I)
            @test min_allocated(stream_collide!, fnew, f, flags, ρ, u, lat, opT, F, OpenBoundaries(), I) == 0
        end
        @test_opt LatticeBoltzmann.macroscopic!(ρ, u, f, flags, lat, F, I)
        @test min_allocated(LatticeBoltzmann.macroscopic!, ρ, u, f, flags, lat, F, I) == 0
    end

    @testset "allocations of step! and set_force! with a per-node force" begin
        for lat in (D2Q9(), D3Q19()), T in (Float32, Float64), streaming in (TwoGrid(), EsotericPull())
            D = spacedim(lat)
            dims = ntuple(_ -> 8, D)
            F = zeros(T, dims..., D)
            F[ntuple(_ -> Colon(), D)..., 1] .= T(1e-5)
            sim = Simulation(lat, dims; collision = TRT(ν = 0.1), T, streaming, force = F,
                             solid = (J...) -> J[end] == 1 || J[end] == 8)
            @test min_allocated(step!, sim, 9) == 0
            ## An array of the simulation's own type is copied without allocating
            @test min_allocated(set_force!, sim, F) == 0
            @test min_allocated(macroscopic!, sim) < 2000
        end
    end

    @testset "allocations of step! and the adjoint with porosity" begin
        for lat in (D2Q9(), D3Q19()), T in (Float32, Float64), collision in (BGK(ν = 0.1), TRT(ν = 0.1))
            D = spacedim(lat)
            dims = ntuple(_ -> 8, D)
            wall(J...) = J[end] == 1 || J[end] == 8
            for streaming in (TwoGrid(), EsotericPull())
                sim = Simulation(lat, dims; collision, T, streaming, solid = wall, brinkman = 0.2,
                                 force = ntuple(d -> d == 1 ? 1e-5 : 0, D))
                @test min_allocated(step!, sim, 9) == 0
                @test min_allocated(macroscopic!, sim) < 2000
            end
            ## with open boundaries (porosity everywhere except the open-boundary nodes)
            sim = Simulation(lat, dims; collision, T, solid = wall,
                             brinkman = (J...) -> 1 < J[1] < 8 ? 0.2 : 0.0,
                             velocity_bc = (J...) -> J[1] == 1 && !wall(J...) ? ntuple(d -> d == 1 ? 0.01 : 0.0, D) : nothing,
                             density_bc = (J...) -> J[1] == 8 && !wall(J...) ? 1.0 : nothing)
            @test min_allocated(step!, sim, 9) == 0
            ws = AdjointWorkspace(sim)
            @test ws.walls isa OpenBoundaries && size(ws.brinkman_field) == dims
            @test min_allocated(adjoint_step!, ws, sim.f) == 0
        end
    end

    @testset "allocations of one adjoint step" begin
        for lat in (D2Q9(), D3Q19()), T in (Float32, Float64), collision in (BGK(ν = 0.1), TRT(ν = 0.1))
            D = spacedim(lat)
            sim = Simulation(lat, ntuple(_ -> 8, D); collision, T, solid = (I...) -> I[end] == 1,
                             force = ntuple(d -> d == 1 ? 1e-5 : 0, D))
            ws = AdjointWorkspace(sim)
            @test min_allocated(adjoint_step!, ws, sim.f) == 0
        end
    end

    @testset "allocations of ScalarField step!" begin
        for (lat, fluid) in ((D2Q5(), D2Q9()), (D3Q7(), D3Q19())), T in (Float32, Float64),
            Λ in (nothing, 1 / 4)

            D = spacedim(lat)
            dims = ntuple(_ -> 8, D)
            solid = (I...) -> I[end] == 1
            field = ScalarField(lat, dims; κ = 0.1, Λ, T, solid, velocity = ntuple(_ -> 0.02, D),
                                initial = (I...) -> I[1] / 8)
            @test min_allocated(step!, field, 9) == 0
            ## velocity field given as an array
            @test min_allocated(step!, field, field.u, 3) == 0
            ## velocity taken from the fluid simulation
            for streaming in (TwoGrid(), EsotericPull())
                sim = Simulation(fluid, dims; collision = TRT(ν = 0.1), T, solid, streaming,
                                 force = ntuple(d -> d == 1 ? 1e-5 : 0, D))
                coupled = ScalarField(sim; κ = 0.1, Λ, initial = (I...) -> I[1] / 8)
                step!(sim)
                @test min_allocated(step!, coupled, sim) == 0
            end
            ## With boundary conditions and a source (per node and uniform)
            for source in (0.1, zeros(dims))
                bcfield = ScalarField(lat, dims; κ = 0.1, Λ, T, solid, velocity = ntuple(_ -> 0.02, D),
                                      wall_value = (I...) -> 1.0, source,
                                      inflow = (I...) -> I[1] == 1 && I[end] > 1 ? 0.5 : nothing,
                                      outflow = (I...) -> I[1] == 8 && I[end] > 1)
                @test min_allocated(step!, bcfield, 9) == 0
            end
            ## With interpolated walls
            curved = ScalarField(lat, dims; κ = 0.1, Λ, T, shape = Sphere(ntuple(_ -> 4.1, D), 2.2), wall_value = 1.0)
            @test min_allocated(step!, curved, 9) == 0
            ## With conducting solids
            conjugate = ScalarField(lat, dims; κ = 0.1, Λ, T, solid, conducting = solid, capacity = (I...) -> 1.0 + I[end])
            @test min_allocated(step!, conjugate, 9) == 0
        end
    end

    @testset "JET: Poisson node operations $(D)D $T" for D in (1, 2, 3), T in (Float32, Float64)
        dims = ntuple(_ -> 5, D)
        p = rand(T, dims)
        flags = zeros(UInt8, dims)
        flags[1] = 0x01
        flags[end] = 0x01
        kind = zeros(UInt8, dims)
        kind[1] = LatticeBoltzmann.PW_VALUE
        kind[end] = LatticeBoltzmann.PW_FLUX
        value, diag = rand(T, dims), fill(T(2D), dims)
        I = CartesianIndex(ntuple(_ -> 2, D))
        @test_opt poisson_apply(p, flags, diag, I)
        @test_call poisson_apply(p, flags, diag, I)
        @test min_allocated(poisson_apply, p, flags, diag, I) == 0
        for dist in (nothing, fill(T(0.3), dims..., 2D)), J in (I, CartesianIndex(ntuple(_ -> 4, D)))
            @test_opt poisson_gradient(p, flags, kind, value, dist, T(0.5), J, 1)
            @test_call poisson_gradient(p, flags, kind, value, dist, T(0.5), J, D)
            @test poisson_gradient(p, flags, kind, value, dist, T(0.5), J, 1) isa T
            @test min_allocated(poisson_gradient, p, flags, kind, value, dist, T(0.5), J, D) == 0
        end
    end

    @testset "allocations of solve_poisson! and electric_field!" begin
        for (dims, kw) in (((16, 16), (; solid = (i, j) -> j == 1, wall_value = 0.0)), ((16, 16), (;)),
                           ((8, 8, 8), (; solid = (I...) -> I[3] == 1, wall_flux = 1e-3))),
            T in (Float32, Float64)

            s = PoissonSolver(dims; T, kw...)
            ψ, f = zeros(T, dims), rand(T, dims)
            E = zeros(T, dims..., length(dims))
            @test min_allocated(solve_from_zero!, s, ψ, f) == 0
            @test min_allocated(solve_from_zero!, s, ψ, T(1e-3)) == 0
            @test min_allocated(electric_field!, E, s, ψ) == 0
        end
    end

    @testset "JET: phase field node update $(nameof(typeof(lat))) $T solid = $(walls isa Val{true})" for
        lat in (D2Q9(), D2Q5(), D3Q19(), D3Q7(), D3Q27()), T in (Float32, Float64),
        walls in (Val(false), Val(true))

        D, Q = spacedim(lat), nq(lat)
        stencil = D == 2 ? D2Q9() : lat isa D3Q27 ? D3Q27() : D3Q19()
        dims = ntuple(_ -> 4, D)
        g = rand(T, dims..., Q)
        gnew = similar(g)
        flags = zeros(UInt8, dims)
        ## with solids, check a node whose axial neighbour and diagonal neighbour are solid nodes (nodes that
        ## go through the bounce-back branch)
        if walls isa Val{true}
            flags[CartesianIndex(ntuple(d -> d == 1 ? 3 : 2, D))] = 0x01
            flags[CartesianIndex(ntuple(d -> d <= 2 ? 3 : 2, D))] = 0x01
        end
        u = rand(T, dims..., D) ./ 10
        φ = rand(T, dims)
        ωs, ωa, a = T(0.7), T(1.6), T(0.05)
        I = CartesianIndex(ntuple(_ -> 2, D))

        @test_opt phase_pull_sum!(φ, g, flags, lat, I)
        @test_call phase_pull_sum!(φ, g, flags, lat, I)
        @test min_allocated(phase_pull_sum!, φ, g, flags, lat, I) == 0
        @test_opt phase_stream_collide!(gnew, g, φ, flags, u, lat, stencil, walls, ωs, ωa, a, I)
        @test_call phase_stream_collide!(gnew, g, φ, flags, u, lat, stencil, walls, ωs, ωa, a, I)
        @test min_allocated(phase_stream_collide!, gnew, g, φ, flags, u, lat, stencil, walls, ωs, ωa, a, I) == 0
    end

    @testset "allocations of PhaseField step!" begin
        for lat in (D2Q9(), D2Q5(), D3Q19(), D3Q7()), T in (Float32, Float64), Λ in (nothing, 1 / 12),
            solid in (nothing, (I...) -> I[end] == 1)

            D = spacedim(lat)
            dims = ntuple(_ -> 8, D)
            phase = PhaseField(lat, dims; mobility = 0.05, width = 3, Λ, T, solid,
                               velocity = ntuple(_ -> 0.02, D),
                               initial = (I...) -> interface_profile(2 - abs(I[1] - 4.5), 3))
            @test phase.walls === Val(solid !== nothing)
            @test min_allocated(step!, phase, 9) == 0
            ## velocity field given as an array
            @test min_allocated(step!, phase, phase.u, 3) == 0
            ## velocity taken from the fluid simulation
            for streaming in (TwoGrid(), EsotericPull())
                sim = Simulation(D == 2 ? D2Q9() : D3Q19(), dims; collision = TRT(ν = 0.1), T, solid, streaming,
                                 force = ntuple(d -> d == 1 ? 1e-5 : 0, D))
                coupled = PhaseField(sim; mobility = 0.05, width = 3, Λ, lattice = lat,
                                     initial = (I...) -> interface_profile(2 - abs(I[1] - 4.5), 3))
                step!(sim)
                @test min_allocated(step!, coupled, sim) == 0
            end
        end
    end

    @testset "JET: two-phase node update $(nameof(typeof(lat))) $T $collision $interpolation $dg $pc solid = $(walls isa Val{true})" for
        lat in (D2Q9(), D3Q19(), D3Q27()), T in (Float32, Float64),
        (collision, interpolation, dg) in ((:trt, :dynamic, :log), (:bgk, :harmonic, :linear),
                                           (:regularized, :kinematic, :log), (:trt, :kinematic_harmonic, :log)),
        walls in (Val(true), Val(false)), pc in (:invariant, :force)

        D, Q = spacedim(lat), nq(lat)
        dims = ntuple(_ -> 4, D)
        tp = TwoPhase(lat, dims; density = (1000, 1), viscosity = (0.05, 0.1), surface_tension = 1e-3,
                      width = 3, mobility = 0.05, T, collision, interpolation, density_gradient = dg, pressure_coupling = pc,
                      gravity = ntuple(d -> 1e-6 * d, D), force = ntuple(d -> 1e-6, D),
                      velocity = ntuple(_ -> 0.02, D), solid = (I...) -> I[end] == 1,
                      phase = (I...) -> interface_profile(1 - abs(I[1] - 2.5), 3))
        prm, st = tp.parameters, tp.phase.stencil
        @test isbits(prm)
        g, gnew, p, pnew, ρ = tp.g, tp.gtmp, tp.p, tp.ptmp, tp.ρ
        u, φ, flags = tp.phase.u, tp.phase.φ, tp.phase.flags
        ## a node next to a wall (the gradient stencil goes through the bounce-back branch)
        I = CartesianIndex(ntuple(_ -> 2, D))
        @test_opt twophase_stream_collide!(gnew, pnew, u, g, p, ρ, φ, flags, lat, st, walls, prm, I)
        @test_call twophase_stream_collide!(gnew, pnew, u, g, p, ρ, φ, flags, lat, st, walls, prm, I)
        @test min_allocated(twophase_stream_collide!, gnew, pnew, u, g, p, ρ, φ, flags, lat, st, walls, prm, I) == 0
        @test all(isfinite, gnew[I, :]) && isfinite(pnew[I])
    end

    @testset "allocations of TwoPhase step!" begin
        for lat in (D2Q9(), D3Q19(), D3Q27()), T in (Float32, Float64),
            collision in (:bgk, :trt, :regularized), solid in (nothing, (I...) -> I[end] == 1)

            D = spacedim(lat)
            tp = TwoPhase(lat, ntuple(_ -> 8, D); density = (100, 1), viscosity = (0.05, 0.1),
                          surface_tension = 1e-3, width = 3, mobility = 0.05, T, collision, solid,
                          gravity = ntuple(d -> d == D ? -1e-6 : 0, D),
                          phase = (I...) -> interface_profile(2 - abs(I[1] - 4.5), 3))
            @test tp.phase.walls === Val(solid !== nothing)
            @test min_allocated(step!, tp, 9) == 0
        end
    end

    @testset "sponge layer $(nameof(typeof(lat))) $(nameof(typeof(op))) $T" for lat in (D2Q9(), D3Q19()),
        op in (BGK(τ = 0.8), TRT(τ = 0.8), Regularized(τ = 0.8), RecursiveRegularized(τ = 0.8)),
        T in (Float32, Float64)

        D = spacedim(lat)
        dims = ntuple(_ -> 8, D)
        I = CartesianIndex(ntuple(_ -> 2, D))
        lv = LatticeBoltzmann.LocalViscosity(with_precision(T, op), fill(T(2), dims))
        ## the per-node operator has the same type as the original, and taking it out allocates nothing
        @test_opt LatticeBoltzmann.local_collision(lv, I)
        @test_call LatticeBoltzmann.local_collision(lv, I)
        @test LatticeBoltzmann.local_collision(lv, I) isa typeof(lv.op)
        @test min_allocated(LatticeBoltzmann.local_collision, lv, I) == 0
        ## step! combined with open boundaries
        wall(J...) = J[end] == 1 || J[end] == 8
        for streaming in (TwoGrid(), EsotericPull())
            sim = Simulation(lat, dims; collision = op, T, streaming, solid = wall,
                             sponge = sponge_layer(8, 4, 3),
                             velocity_bc = (J...) -> J[1] == 1 && !wall(J...) ?
                                           ntuple(d -> d == 1 ? 0.01 : 0.0, D) : nothing,
                             density_bc = (J...) -> J[1] == 8 && !wall(J...) ? 1.0 : nothing)
            @test min_allocated(step!, sim, 9) == 0
        end
    end

    @testset "sponge layer $(nameof(typeof(lat))) $(nameof(typeof(op))) $T" for lat in (D2Q9(), D3Q27()),
        op in (CentralMoment(τ = 0.8), Cumulant(τ = 0.8)), T in (Float32, Float64)

        D = spacedim(lat)
        dims = ntuple(_ -> 8, D)
        I = CartesianIndex(ntuple(_ -> 2, D))
        lv = LatticeBoltzmann.LocalViscosity(with_precision(T, op), fill(T(2), dims))
        @test_opt LatticeBoltzmann.local_collision(lv, I)
        @test_call LatticeBoltzmann.local_collision(lv, I)
        @test LatticeBoltzmann.local_collision(lv, I) isa typeof(lv.op)
        @test min_allocated(LatticeBoltzmann.local_collision, lv, I) == 0
        for streaming in (TwoGrid(), EsotericPull())
            sim = Simulation(lat, dims; collision = op, T, streaming, solid = (J...) -> J[end] == 1,
                             sponge = sponge_layer(8, 4, 3))
            @test min_allocated(step!, sim, 9) == 0
        end
    end

    ## turbulence models. Smagorinsky enters the node update directly as a collision operator. WALE takes the
    ## per-node operator out with `local_collision` (reading the velocity array)
    @testset "turbulence model $(nameof(typeof(lat))) $(nameof(typeof(op))) $T" for (lat, op) in NODE_UPDATE_CASES,
        T in (Float32, Float64)

        D, Q = spacedim(lat), nq(lat)
        dims = ntuple(_ -> 4, D)
        f = rand(T, dims..., Q) ./ 100
        flags = zeros(UInt8, dims)
        flags[1] = 0x01
        u = rand(T, dims..., D) ./ 10
        ρ = ones(T, dims)
        F = SVector{D,T}(ntuple(d -> 1e-4 * d, D))
        I = CartesianIndex(ntuple(_ -> 2, D))
        sm = with_precision(T, Smagorinsky(op; C = 0.17))
        @test isbits(sm)
        for walls in (StaticWalls(), MovingWalls(), OpenBoundaries())
            @test_opt node_update(walls, f, flags, ρ, u, lat, sm, F, I)
            @test_call node_update(walls, f, flags, ρ, u, lat, sm, F, I)
            @test node_update(walls, f, flags, ρ, u, lat, sm, F, I) isa NTuple{Q,T}
            @test min_allocated(node_update, walls, f, flags, ρ, u, lat, sm, F, I) == 0
        end
        ## stacked with a sponge layer. The per-node operator stays Smagorinsky
        lv = LatticeBoltzmann.LocalViscosity(sm, fill(T(2), dims))
        @test_opt LatticeBoltzmann.local_collision(lv, I)
        @test LatticeBoltzmann.local_collision(lv, I) isa typeof(sm)
        @test min_allocated(LatticeBoltzmann.local_collision, lv, I) == 0

        w = LatticeBoltzmann.attach_fields(with_precision(T, WALE(op; C = 0.5)), flags, u)
        opT = with_precision(T, op)
        for model in (w, LatticeBoltzmann.LocalViscosity(w, fill(T(2), dims)))
            @test_opt LatticeBoltzmann.local_collision(model, I)
            @test_call LatticeBoltzmann.local_collision(model, I)
            @test LatticeBoltzmann.local_collision(model, I) isa typeof(opT)
            @test min_allocated(LatticeBoltzmann.local_collision, model, I) == 0
        end
        @test LatticeBoltzmann.eddy_viscosity(w, I) isa T
        ## the whole kernel body (one step of a node)
        for par in (Val(false), Val(true)), model in (sm, w)
            @test_opt esoteric_step!(f, flags, ρ, u, lat, model, F, StaticWalls(), I, par)
            @test min_allocated(esoteric_step!, f, flags, ρ, u, lat, model, F, StaticWalls(), I, par) == 0
        end
    end

    @testset "allocations of turbulence-model step!" begin
        for Model in (Smagorinsky, WALE), lat in (D2Q9(), D3Q19(), D3Q27()), T in (Float32, Float64),
            streaming in (TwoGrid(), EsotericPull()), collision in (TRT(ν = 0.01), CENTRAL_OPERATORS[2]),
            sponge in (nothing, sponge_layer(8, 4, 3))

            lat isa D3Q19 && collision in CENTRAL_OPERATORS && continue
            D = spacedim(lat)
            for U in (0, 0.05)
                sim = Simulation(lat, ntuple(_ -> 8, D); collision = Model(collision), T, streaming, sponge,
                                 solid = (I...) -> I[end] == 1, force = ntuple(d -> d == 1 ? 1e-5 : 0, D),
                                 wall_velocity = (I...) -> (U, ntuple(_ -> 0, D - 1)...))
                @test min_allocated(step!, sim, 9) == 0
            end
            ## open boundaries
            wall(J...) = J[end] == 1 || J[end] == 8
            sim = Simulation(lat, ntuple(_ -> 8, D); collision = Model(collision), T, streaming, sponge,
                             solid = wall,
                             velocity_bc = (J...) -> J[1] == 1 && !wall(J...) ?
                                           ntuple(d -> d == 1 ? 0.01 : 0.0, D) : nothing,
                             density_bc = (J...) -> J[1] == 8 && !wall(J...) ? 1.0 : nothing)
            @test min_allocated(step!, sim, 9) == 0
        end
    end

    @testset "domain-decomposed simulation (exchange within one process)" begin
        ## gpu_aware = false: halos staged through host buffers (the path of GPUs without a GPU-aware MPI)
        for lat in (D2Q9(), D3Q19()), T in (Float32, Float64), streaming in (TwoGrid(), EsotericPull()),
            gpu_aware in (:auto, false)

            D = spacedim(lat)
            dsim = DistributedSimulation(lat, ntuple(_ -> 6, D); comm = LocalExchange(), halo = :all, gpu_aware,
                                         collision = TRT(ν = 0.1), T, streaming, solid = (I...) -> I[end] == 1)
            ## kernel launches (inside KernelAbstractions) are not checked
            @test_opt target_modules = (LatticeBoltzmann,) LatticeBoltzmann.exchange_halos!(dsim)
            @test_call target_modules = (LatticeBoltzmann,) LatticeBoltzmann.exchange_halos!(dsim)
            @test_opt target_modules = (LatticeBoltzmann,) step!(dsim, 3)
            @test min_allocated(step!, dsim, 3) == 0
        end
        ## the halo exchange of the temperature
        for lat in (D2Q9(), D3Q19()), T in (Float32, Float64), gpu_aware in (:auto, false)
            D = spacedim(lat)
            dsim = DistributedSimulation(lat, ntuple(_ -> 6, D); comm = LocalExchange(), halo = :all, gpu_aware, T,
                                         collision = TRT(ν = 0.1), solid = (I...) -> I[end] == 1, force = (I...) -> nothing)
            tf = ThermalFlow(dsim; κ = 0.05, gravity = ntuple(d -> d == D ? -1e-5 : 0.0, D), T_ref = 0.5,
                             boundaries = ((I...) -> I[end] == 1) => WallTemperature(1.0))
            @test_opt target_modules = (LatticeBoltzmann,) LatticeBoltzmann.exchange_halos!(tf.field)
            @test_call target_modules = (LatticeBoltzmann,) LatticeBoltzmann.exchange_halos!(tf.field)
            @test min_allocated(step!, tf, 3) == 0
        end
    end

    @testset "allocations of step!" begin
        for lat in (D2Q9(), D3Q19(), D3Q27()), T in (Float32, Float64), U in (0, 0.05),
            streaming in (TwoGrid(), EsotericPull()),
            collision in (TRT(ν = 0.1), Regularized(ν = 0.1), RecursiveRegularized(ν = 0.1), CENTRAL_OPERATORS...)

            lat isa D3Q19 && collision in CENTRAL_OPERATORS && continue
            D = spacedim(lat)
            sim = Simulation(lat, ntuple(_ -> 8, D); collision, T, streaming,
                             solid = (I...) -> I[end] == 1,
                             wall_velocity = (I...) -> (U, ntuple(_ -> 0, D - 1)...))
            @test sim.moving_walls == (U != 0)
            ## An odd number of steps, so that every measured call runs both the even and the odd step
            ## of EsotericPull and starts from either: the minimum over calls cannot skip one of them
            @test min_allocated(step!, sim, 9) == 0
        end
        ## 16-bit storage of the distributions (issue #120)
        for lat in (D2Q9(), D3Q19()), storage in (Float16, FP16S, FP16C), streaming in (TwoGrid(), EsotericPull()),
            U in (0, 0.05)

            D = spacedim(lat)
            sim = Simulation(lat, ntuple(_ -> 8, D); collision = TRT(ν = 0.1), streaming, storage,
                             solid = (I...) -> I[end] == 1,
                             wall_velocity = (I...) -> (U, ntuple(_ -> 0, D - 1)...))
            @test min_allocated(step!, sim, 9) == 0
        end
    end
end

# Kernels must not keep calls to other Julia functions (issue #91). Since KernelAbstractions 0.10 the CPU
# backend compiles kernels with GPUCompiler, so the IR checked here is the same kind as on a GPU (see
# kernel_calls.jl). GPUCompiler comes through KernelAbstractions, which is not a direct dependency here.
include("kernel_calls.jl")
@testset "Kernel calls (CPU)" begin
    test_kernel_calls(LatticeBoltzmann.KernelAbstractions.GPUCompiler, CPU())
end
