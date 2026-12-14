# Adjoint checkpointing (issue #85): unit tests of the schedules, bit-for-bit match with storing every state,
# observations at several times.
using LatticeBoltzmann, Test
using LatticeBoltzmann: UniformCheckpoints, _reverse_sweep!, binomial_split, _forward_step!, _initial_state

const CKPT_HAS_ENZYME = try
    @eval using Enzyme
    true
catch
    false
end

# Run a schedule on a toy forward pass whose state is a single integer.
function toy_sweep(sched, N)
    forward, reverse = Int[], Int[]
    tape = _reverse_sweep!(sched, [0], N, (dst, src) -> (dst[1] = src[1] + 1; dst),
                           (n, f) -> (@assert f[1] == n; push!(forward, n)),
                           (n, f) -> (@assert f[1] == n; push!(reverse, n)))
    return forward, reverse, tape
end

# Minimum number of forward steps for binomial checkpointing (segment length l, s snapshots, including the
# initial state).
function optimal_steps(lmax, smax)
    p = fill(typemax(Int) ÷ 4, lmax, smax)
    for s in 1:smax
        p[1, s] = 0
    end
    for l in 2:lmax
        p[l, 1] = l * (l - 1) ÷ 2
        for s in 2:smax
            p[l, s] = minimum(m + p[l-m, s-1] + p[m, s] for m in 1:l-1)
        end
    end
    return p
end

# Reference implementation of the adjoint that stores every state, built from the public parts
# (adjoint_step!).
function reference_gradient(sim, obj, N; collision = sim.collision, vjp = LatticeBoltzmann.default_vjp(collision))
    ws = AdjointWorkspace(sim; collision, vjp)
    f0 = _initial_state(sim, nothing)
    states = [f0]
    for n in 1:N
        push!(states, _forward_step!(zero(f0), states[n], sim, ws.collision, ws.force, ws.qw))
    end
    LatticeBoltzmann._add_objective_gradient!(ws.λ, ws.brinkman_field, obj, states[N+1], ws.flags,
                                              ws.lattice, ws.force, ws.collision, 1.0)
    for n in N-1:-1:0
        adjoint_step!(ws, states[n+1])
    end
    return ws
end

# The state after n steps from f0 with operator `op`, and its velocity field (no body force).
function forward_states(sim, op, f0, n)
    f = copy(f0)
    for _ in 1:n
        f = _forward_step!(zero(f), f, sim, op, sim.force, sim.qw)
    end
    return f
end
function velocity_of(sim, f)
    lat = sim.lattice
    Q = size(f, ndims(f))
    u = zeros(size(sim.flags)..., 2)
    for I in CartesianIndices(sim.flags)
        _, v = LatticeBoltzmann.moments(ntuple(q -> f[I, q], Q), lat, zero(sim.force))
        u[I, 1], u[I, 2] = v
    end
    return u
end

const GRAD_FIELDS = (:value, :initial, :force, :force_field, :relaxation, :relaxation_field, :viscosity,
                     :brinkman_field, :wall_distance_field)

same_gradient(a, b) = all(getfield(a, k) == getfield(b, k) for k in GRAD_FIELDS)

@testset "adjoint checkpointing" begin
    @testset "the checkpoints argument" begin
        @test checkpoint_schedule(:all, 100) == UniformCheckpoints(1)
        @test checkpoint_schedule(:auto, 100) == UniformCheckpoints(10)
        @test checkpoint_schedule(:auto, 0) == UniformCheckpoints(1)
        @test checkpoint_schedule(7, 100) == UniformCheckpoints(7)
        @test checkpoint_schedule(BinomialCheckpoints(3), 100) == BinomialCheckpoints(3)
        @test_throws ArgumentError checkpoint_schedule(0, 100)
        @test_throws ArgumentError checkpoint_schedule(:some, 100)
        @test_throws ArgumentError checkpoint_schedule(1.5, 100)
        @test_throws ArgumentError BinomialCheckpoints(0)
        @test_throws ArgumentError checkpoint_schedule(true, 100)
    end

    @testset "uniform: each step is reversed exactly once (N = $N, k = $k)" for N in (0, 1, 2, 7, 12, 30),
                                                                                k in (1, 2, 3, 5, 12, 40)
        forward, reverse, tape = toy_sweep(UniformCheckpoints(k), N)
        @test forward == 0:N
        @test reverse == N:-1:0
        nseg = cld(N, k)
        @test tape.steps == (N == 0 ? 0 : 2N - nseg)
        ## Arrays held: the checkpoints (excluding the initial state) and the work arrays for a segment
        @test tape.allocated <= max(nseg - 1, 0) + max(k - 1, 2) + 1
        k == 1 && @test tape.allocated == N
    end

    @testset "binomial: each step reversed exactly once, with at most s snapshots (N = $N, s = $s)" for
            N in (0, 1, 2, 3, 10, 37, 100), s in (1, 2, 3, 4, 8, 200)
        forward, reverse, tape = toy_sweep(BinomialCheckpoints(s), N)
        @test forward == 0:N
        @test reverse == N:-1:0
        @test tape.peak_held <= s
        @test tape.allocated <= (min(s, max(N, 1)) - 1) + 2
    end

    @testset "binomial: the number of forward steps is minimal" begin
        p = optimal_steps(60, 6)
        for N in 2:60, s in 1:6
            _, _, tape = toy_sweep(BinomialCheckpoints(s), N)
            ## Add the one step that produces the final state f^N
            @test tape.steps == p[N, s] + 1
        end
        @test all(1 <= binomial_split(l, s) <= l - 1 for l in 2:200, s in 2:10)
    end

    @testset "binomial: long unroll and many snapshots (recursion depth)" begin
        for (N, s) in ((20_000, 19_999), (20_000, 20_000), (20_000, 5_000), (20_000, 2))
            forward, reverse, tape = toy_sweep(BinomialCheckpoints(s), N)
            @test forward == 0:N && reverse == N:-1:0
            @test tape.peak_held <= s
        end
    end

    D2 = D2Q9()
    channel(; kw...) = Simulation(D2, (16, 12); collision = TRT(ν = 0.05), T = Float64,
                                  solid = (i, j) -> j == 1 || j == 12 || (6 <= i <= 8 && 5 <= j <= 7), kw...)
    cases = [
        ("periodic + body force + walls", () -> channel(force = (2e-5, 0.0)), KineticEnergy(), (;)),
        ("open boundaries", () -> Simulation(D2, (16, 10); collision = BGK(ν = 0.05), T = Float64,
                                             solid = (i, j) -> j == 1 || j == 10,
                                             velocity_bc = (i, j) -> i == 1 && 1 < j < 10 ? (0.02, 0.0) : nothing,
                                             density_bc = (i, j) -> i == 16 && 1 < j < 10 ? 1.0 : nothing),
         FlowRate(1), (;)),
        ("Brinkman", () -> channel(force = (2e-5, 0.0),
                                   brinkman = (i, j) -> 10 <= i <= 12 && 3 <= j <= 9 ? 0.1 * j : 0.0),
         BrinkmanDissipation(), (;)),
        ("interpolated bounce-back", () -> Simulation(D2, (20, 12); collision = TRT(ν = 0.05), T = Float64,
                                                      solid = (i, j) -> j == 1 || j == 12, force = (2e-5, 0.0),
                                                      shape = Sphere((8.3, 6.4), 2.7)),
         KineticEnergy(), (;)),
        ("time = :mean", () -> channel(force = (2e-5, 0.0)), KineticEnergy(), (; time = :mean)),
    ]
    @testset "bit-for-bit match with storing every state: $name" for (name, make, obj, kw) in cases
        sim = make()
        N = 13
        full = adjoint_gradient(sim, obj, N; kw...)
        @test full.checkpointing.stored_states == N + 1
        @test full.checkpointing.recomputed_steps == 0
        for c in (1, 2, 4, 5, 13, 20, :auto, BinomialCheckpoints(1), BinomialCheckpoints(3))
            r = adjoint_gradient(sim, obj, N; kw..., checkpoints = c)
            @test same_gradient(r, full)
        end
        ## Edge cases N = 0, 1
        for M in (0, 1), c in (:all, 3, BinomialCheckpoints(2))
            haskey(kw, :time) && M == 0 && continue
            @test same_gradient(adjoint_gradient(sim, obj, M; kw..., checkpoints = c),
                                adjoint_gradient(sim, obj, M; kw...))
        end
    end

    @testset "initial state with values at solid nodes (not modified)" begin
        sim = channel(force = (2e-5, 0.0))
        f0 = _initial_state(sim, nothing)
        for I in CartesianIndices(sim.flags)
            sim.flags[I] == LatticeBoltzmann.SOLID && (f0[I, :] .= 0.3)
        end
        f0copy = copy(f0)
        full = adjoint_gradient(sim, KineticEnergy(), 11; initial = f0)
        for c in (3, :auto, BinomialCheckpoints(2))
            @test same_gradient(adjoint_gradient(sim, KineticEnergy(), 11; initial = f0, checkpoints = c), full)
        end
        @test f0 == f0copy
    end

    @testset "matches the reference implementation that stores every state" begin
        sim = channel(force = (2e-5, 0.0))
        ws = reference_gradient(sim, KineticEnergy(), 9)
        r = adjoint_gradient(sim, KineticEnergy(), 9; checkpoints = 4)
        @test r.initial == ws.λ
        @test r.relaxation_field == ws.relaxation_field
    end

    @testset "memory bookkeeping" begin
        sim = channel(force = (2e-5, 0.0))
        N = 100
        for (c, bound) in ((10, 10 + 10 + 1), (:auto, 22), (BinomialCheckpoints(4), 4 + 2))
            r = adjoint_gradient(sim, KineticEnergy(), N; checkpoints = c)
            @test r.checkpointing.stored_states <= bound
            @test r.checkpointing.state_bytes == 16 * 12 * 9 * 8
        end
        r = adjoint_gradient(sim, KineticEnergy(), N; checkpoints = 10)
        @test r.checkpointing.forward_steps == 2N - 10
    end

    if CKPT_HAS_ENZYME
        @testset "Smagorinsky(Enzyme)" begin
            sim = Simulation(D2, (12, 12); collision = BGK(ν = 0.01), T = Float64, nonequilibrium = false,
                             velocity = (i, j) -> (0.05 * sin(2π * j / 12), 0.03 * sin(2π * i / 12)))
            op = Smagorinsky(BGK(ν = 0.01); C = 0.17)
            obj = VelocityMisfit(zeros(12, 12, 2))
            full = adjoint_gradient(sim, obj, 11; collision = op)
            for c in (3, :auto, BinomialCheckpoints(2))
                @test same_gradient(adjoint_gradient(sim, obj, 11; collision = op, checkpoints = c), full)
            end
        end
    end

    @testset "VelocityMisfit at several times" begin
        ν0 = 0.04
        sim = Simulation(D2, (12, 10); collision = BGK(ν = ν0), T = Float64, nonequilibrium = false,
                         velocity = (i, j) -> (0.04 * sin(2π * j / 10), 0.02 * cos(2π * i / 12)))
        ## Observations made with ν = 0.05 (times 3, 8, 14)
        truth = BGK(ν = 0.05)
        f0 = _initial_state(sim, nothing)
        observe(n) = (f = forward_states(sim, truth, f0, n); velocity_of(sim, f))
        times = [8, 3, 14]
        targets = [observe(t) for t in times]
        obj = VelocityMisfit(targets, times)
        N = 14
        J(ν) = forward_objective(sim, obj, N; collision = BGK(; ν))
        ## Equals the sum of the misfits at each time on its own
        @test J(ν0) ≈ sum(forward_objective(sim, VelocityMisfit(targets[k]), times[k]) for k in 1:3)
        full = adjoint_gradient(sim, obj, N)
        @test full.value ≈ J(ν0)
        @test minimum(gradient_check(J, ν0, full.viscosity).relative_error) < 1e-7
        for c in (2, 5, :auto, BinomialCheckpoints(2))
            r = adjoint_gradient(sim, obj, N; checkpoints = c)
            @test same_gradient(r, full)
        end
        ## An observation at time 0 goes into the gradient with respect to the initial state
        obj0 = VelocityMisfit([targets[2], targets[1]], [0, 3])
        r0 = adjoint_gradient(sim, obj0, 3; checkpoints = 2)
        @test r0.value ≈ forward_objective(sim, obj0, 3)
        @test same_gradient(r0, adjoint_gradient(sim, obj0, 3))
        Jf(θ) = forward_objective(sim, obj0, 3; initial = θ)
        @test minimum(gradient_check(Jf, f0, r0.initial).relative_error) < 1e-7
        ## The last observation is before N (starts from λ^N = 0)
        obj1 = VelocityMisfit(targets[1:2], times[1:2])
        J1(ν) = forward_objective(sim, obj1, N; collision = BGK(; ν))
        r1 = adjoint_gradient(sim, obj1, N; checkpoints = 4)
        @test same_gradient(r1, adjoint_gradient(sim, obj1, N))
        @test minimum(gradient_check(J1, ν0, r1.viscosity).relative_error) < 1e-7
        ## With a region
        region = [i <= 6 for i in 1:12, j in 1:10]
        obj2 = VelocityMisfit(targets, times; region)
        J2(ν) = forward_objective(sim, obj2, N; collision = BGK(; ν))
        r2 = adjoint_gradient(sim, obj2, N; checkpoints = BinomialCheckpoints(3))
        @test minimum(gradient_check(J2, ν0, r2.viscosity).relative_error) < 1e-7
        @test_throws ArgumentError steady_adjoint(sim, obj)
        ## Invalid arguments
        @test_throws ArgumentError VelocityMisfit(targets, [1, 2])
        @test_throws ArgumentError VelocityMisfit(targets, [3, 3, 4])
        @test_throws ArgumentError VelocityMisfit(targets, [-1, 3, 4])
        @test_throws ArgumentError adjoint_gradient(sim, obj, 13)
        @test_throws ArgumentError adjoint_gradient(sim, obj, N; time = :mean)
        @test_throws ArgumentError forward_objective(sim, obj, 10)
        @test_throws ArgumentError objective_value(sim, obj)
        @test_throws ArgumentError adjoint_gradient(sim, VelocityMisfit([zeros(3, 3, 2)], [1]), 2)
    end
end
