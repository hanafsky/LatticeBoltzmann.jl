# Learned closure: LearnedCumulant and StaticMLP (issue #55), and the adjoint with a per-node force and
# VelocityMisfit with brinkman that its a-posteriori training uses.

using LatticeBoltzmann, Test, Enzyme
using LatticeBoltzmann: node_collide, collision_vjp, moments, nonequilibrium_stress, to_moments, to_relaxed
using LatticeBoltzmann: SVector, nparameters
using StaticArrays: SMatrix

# Bytes allocated by 100 calls of `f(x)` (each reduced to a scalar), after a warm-up call
function allocations_of(f::Fn, x::X) where {Fn,X}
    repeat_sum(f, x, 1)
    return @allocated repeat_sum(f, x, 100)
end
function repeat_sum(f::Fn, x::X, n) where {Fn,X}
    s = 0.0
    for _ in 1:n
        s += f(x)
    end
    return s
end

# Random is not a test dependency: a small deterministic generator of normal deviates (LCG + Box-Muller)
mutable struct TestRNG
    state::UInt64
end
function uniform01(r::TestRNG)
    r.state = r.state * 0x5851f42d4c957f2d + 0x14057b7ef767814f
    return ((r.state >> 11) + 0.5) * 2.0^-53
end
normal(r::TestRNG) = sqrt(-2log(uniform01(r))) * cospi(2uniform01(r))
randn_test(r::TestRNG) = normal(r)
randn_test(r::TestRNG, dims::Integer...) = [normal(r) for _ in CartesianIndices(dims)]

# A random network 4 → H → H → nout with weights of size `σ`
function random_mlp(rng, T; H = 6, nout = 2, σ = 0.5)
    layer(o, i) = StaticDense(SMatrix{o,i,T}(σ * randn_test(rng, o, i)), SVector{o,T}(σ * randn_test(rng, o)))
    return StaticMLP(layer(H, 4), layer(H, H), layer(nout, H))
end
zero_like(m) = with_network_parameters(m, zeros(nparameters(m)))

const SCALE = (1e-3, 1e-4, 1e-5)

# A non-equilibrium distribution (weights subtracted) of a moving fluid with stress and higher moments
function random_node(rng, T)
    lat = D2Q9()
    u = SVector{2,T}(0.05 * randn_test(rng), 0.05 * randn_test(rng))
    δρ = T(0.01) * T(randn_test(rng))
    return ntuple(q -> LatticeBoltzmann.equilibrium(δρ, u, lat, q) + T(2e-3) * T(randn_test(rng)), 9)
end

# Mirror and rotate a D2Q9 distribution: the direction q goes to the one with velocity R c_q
function transform(fl, R)
    c = velocities(D2Q9())
    return ntuple(q -> fl[findfirst(==(R * c[q]), c)], 9)
end
const D4 = [SMatrix{2,2,Int}(a) for a in ([0 -1; 1 0], [-1 0; 0 -1], [0 1; -1 0], [-1 0; 0 1], [1 0; 0 -1],
                                           [0 1; 1 0], [0 -1; -1 0])]

# Pre-collision cumulants (tensor order) of a node, for a zero force
function node_cumulants(fl)
    T, lat = eltype(fl), D2Q9()
    F = zero(SVector{2,T})
    base = LatticeBoltzmann.with_precision(T, Cumulant(ν = 0.1))
    δρ, u = moments(fl, lat, F)
    ρinv = 1 / (1 + δρ)
    return to_relaxed(base, to_moments(base, fl, δρ, u, lat, F), u, ρinv), ρinv
end

function node_rates(op, fl)
    x, ρinv = node_cumulants(fl)
    return closure_features(op, x, ρinv), closure_rates(op, x, ρinv)
end

@testset "learned closure" begin
    rng = TestRNG(55)

    @testset "StaticMLP" begin
        ## The parameter layout of a Lux `Chain(Dense(4 => 3, tanh), Dense(3 => 2))`
        W1, b1, W2, b2 = randn_test(rng, 3, 4), randn_test(rng, 3), randn_test(rng, 2, 3), randn_test(rng, 2)
        ps = (layer_1 = (weight = W1, bias = b1), layer_2 = (weight = W2, bias = b2))
        m = StaticMLP(ps; T = Float64)
        x = randn_test(rng, 4)
        @test m(SVector{4}(x)) ≈ W2 * tanh.(W1 * x .+ b1) .+ b2
        @test isbits(m)
        @test collect(network_parameters(m)) == vcat(vec(W1), b1, vec(W2), b2)
        @test nparameters(m) == 23
        θ = randn_test(rng, 23)
        @test collect(network_parameters(with_network_parameters(m, θ))) == θ
        @test eltype(network_parameters(StaticMLP(ps))) == Float32
        @test_throws ArgumentError with_network_parameters(m, zeros(22))
        @test_throws ArgumentError StaticMLP((layer_1 = (weight = W1,),))
        @test_throws ArgumentError StaticMLP((layer_1 = (weight = W1, bias = b1), layer_2 = (weight = W1, bias = b1)))
        @test_throws ArgumentError StaticMLP((;))
    end

    @testset "construction" begin
        m = random_mlp(rng, Float64)
        op = LearnedCumulant(ν = 0.01, model = m, scale = SCALE)
        @test viscosity(op) ≈ 0.01
        @test op isa LearnedCumulant{Float64}
        @test isbits(op)
        @test relaxation_rates(op) == (op.ω, op.ωb, network_parameters(op.model)...)
        @test closure_gradient(op, relaxation_rates(op)) == collect(network_parameters(op.model))
        @test LatticeBoltzmann.with_precision(Float32, op) isa LearnedCumulant{Float32}
        @test eltype(network_parameters(LatticeBoltzmann.with_precision(Float32, op).model)) == Float32
        @test_throws ArgumentError LearnedCumulant(ν = 0.01, model = m, scale = SCALE, bounds = (0.0, 1.5))
        @test_throws ArgumentError LearnedCumulant(ν = 0.01, model = m, scale = SCALE, bounds = (0.5, 2.0))
        @test_throws ArgumentError LearnedCumulant(ν = 0.01, model = m, scale = (1.0, 0.0, 1.0))
        @test_throws ArgumentError LearnedCumulant(ν = 0.01, model = m, scale = (1.0, 1.0))
        @test_throws ArgumentError LearnedCumulant(ν = 0.01, model = m, scale = SCALE, ωb = 2)
        ## Float32 τ is accepted; a viscosity that rounds to zero in the precision of the simulation is not
        @test LearnedCumulant(τ = 0.8f0, model = m, scale = SCALE) isa LearnedCumulant{Float64}
        @test_throws "too small for Float32" Simulation(D2Q9(), (6, 5);
                                                        collision = LearnedCumulant(ν = 1e-9, model = m, scale = SCALE))
        wrong = StaticMLP(StaticDense(SMatrix{2,3,Float64}(zeros(2, 3)), SVector{2,Float64}(0, 0)))
        @test_throws ArgumentError LearnedCumulant(ν = 0.01, model = wrong, scale = SCALE)
        notbits = let v = [1.0]
            x -> v[1] * x
        end
        @test_throws ArgumentError LearnedCumulant(ν = 0.01, model = notbits, scale = SCALE)
        ## layers that do not connect
        @test_throws ArgumentError StaticMLP(StaticDense(SMatrix{6,4,Float64}(zeros(6, 4)), zero(SVector{6,Float64})),
                                             StaticDense(SMatrix{2,5,Float64}(zeros(2, 5)), zero(SVector{2,Float64})))
        ## a bound that rounds to 2 in Float32
        near2 = LearnedCumulant(ν = 0.01, model = m, scale = SCALE, bounds = (0.5, 1.99999999))
        @test_throws ArgumentError LatticeBoltzmann.with_precision(Float32, near2)
        @test_throws ArgumentError Simulation(D3Q27(), (4, 4, 4); collision = op)
        @test_throws ArgumentError Simulation(D3Q19(), (4, 4, 4); collision = op)
    end

    @testset "zero weights reproduce Cumulant bitwise: $T" for T in (Float32, Float64)
        m = zero_like(random_mlp(rng, T))
        op = LearnedCumulant(ν = 0.01, model = m, scale = SCALE)
        base = Cumulant(ν = 0.01)
        lat = D2Q9()
        for _ in 1:20
            fl = random_node(rng, T)
            F = SVector{2,T}(1e-5 * randn_test(rng), 1e-5 * randn_test(rng))
            ## `===` on isbits tuples compares the bits (it tells -0.0 from 0.0)
            @test node_collide(LatticeBoltzmann.with_precision(T, op), fl, lat, F) ===
                  node_collide(LatticeBoltzmann.with_precision(T, base), fl, lat, F)
        end
        ## A whole simulation with a per-node force and a linear drag
        N = 12
        make(op) = Simulation(D2Q9(), (N, N); collision = op, T,
                              force = (i, j) -> (1e-6 * sin(2π * j / N), 0.0), brinkman = 1e-4,
                              velocity = (i, j) -> (0.03 * sin(2π * j / N), 0.02 * cos(2π * i / N)))
        a, b = make(op), make(base)
        step!(a, 30)
        step!(b, 30)
        @test reinterpret(UInt8, vec(distribution(a))) == reinterpret(UInt8, vec(distribution(b)))
        ## and through Smagorinsky
        a, b = make(Smagorinsky(op; C = 0.1)), make(Smagorinsky(base; C = 0.1))
        step!(a, 10)
        step!(b, 10)
        @test reinterpret(UInt8, vec(distribution(a))) == reinterpret(UInt8, vec(distribution(b)))
    end

    @testset "bounded rates, fixed viscosity, conservation" begin
        lat = D2Q9()
        for T in (Float32, Float64), σ in (0.5, 50.0)
            op = LatticeBoltzmann.with_precision(T, LearnedCumulant(ν = 0.002, model = random_mlp(rng, T; σ),
                                                                     scale = SCALE, bounds = (0.3, 1.9)))
            base = LatticeBoltzmann.with_precision(T, Cumulant(ν = 0.002))
            for _ in 1:20
                fl = random_node(rng, T)
                F = SVector{2,T}(1e-5 * randn_test(rng), 1e-5 * randn_test(rng))
                _, (ω3, ω4) = node_rates(op, fl)
                @test op.lo <= ω3 <= op.hi && op.lo <= ω4 <= op.hi
                @test all(isfinite, node_collide(op, fl, lat, F))
                ## mass and momentum: the collision adds the force to the momentum
                post, pre = node_collide(op, fl, lat, F), fl
                @test sum(post) ≈ sum(pre) atol = 10eps(T)
                c = velocities(lat)
                @test sum(post[q] * c[q] for q in 1:9) ≈ sum(pre[q] * c[q] for q in 1:9) + F atol = 10eps(T)
                ## the second-order moments (stress) after collision are those of the fixed Cumulant:
                ## the network changes the third- and fourth-order rates only
                δρ, u = moments(post, lat, -F)
                Πl = nonequilibrium_stress(post, δρ, u, lat, F)
                Πc = nonequilibrium_stress(node_collide(base, fl, lat, F), δρ, u, lat, F)
                ## (rounding of the moments of distributions of order one: an absolute tolerance)
                @test all(isapprox.(Πl, Πc; atol = eps(T)))
            end
        end
        ## the two rates act on the third- and fourth-order cumulants: with zero weights and biases (z₃, z₄)
        ## the rates are constant, and the post-collision cumulants are (1 - ω₃) and (1 - ω₄) times the
        ## pre-collision ones (zero force, so that the frame of the central moments does not move)
        m = zero_like(random_mlp(rng, Float64))
        out = m.layers[end]
        m = StaticMLP(m.layers[1], m.layers[2], StaticDense(out.W, SVector(0.7, -1.3)))
        op2 = LearnedCumulant(ν = 0.002, model = m, scale = SCALE)
        ω3, ω4 = (op2.lo + (op2.hi - op2.lo) * (1 + tanh(z / 2)) / 2 for z in (0.7, -1.3))
        for _ in 1:5
            fl = random_node(rng, Float64)
            x0, _ = node_cumulants(fl)
            x1, _ = node_cumulants(node_collide(op2, fl, lat, zero(SVector{2,Float64})))
            @test x1[6] ≈ (1 - ω3) * x0[6] rtol = 1e-9
            @test x1[8] ≈ (1 - ω3) * x0[8] rtol = 1e-9
            @test x1[9] ≈ (1 - ω4) * x0[9] rtol = 1e-9
        end
        ## saturated outputs stay inside the bounds after rounding, also next to 2 in single precision
        for T in (Float32, Float64), b in (-1000, 1000)
            sat = LatticeBoltzmann.with_precision(T, StaticMLP(m.layers[1], m.layers[2],
                                                               StaticDense(out.W, SVector{2,Float64}(b, b))))
            ops = LearnedCumulant{T,typeof(sat)}(T(0.01), one(T), sat, SVector{3,T}(SCALE), T(0.49999994), prevfloat(T(2)))
            _, (ω3, ω4) = node_rates(ops, random_node(rng, T))
            @test ops.lo <= ω3 <= ops.hi && ops.lo <= ω4 <= ops.hi
        end
        ## one output: the same rate for both orders
        op1 = LearnedCumulant(ν = 0.002, model = random_mlp(rng, Float64; nout = 1), scale = SCALE)
        _, (ω3, ω4) = node_rates(op1, random_node(rng, Float64))
        @test ω3 == ω4
    end

    @testset "features are invariant under the symmetries of the square lattice" begin
        op = LearnedCumulant(ν = 0.002, model = random_mlp(rng, Float64), scale = SCALE)
        for _ in 1:10
            fl = random_node(rng, Float64)
            x0, r0 = node_rates(op, fl)
            for R in D4
                x, r = node_rates(op, transform(fl, R))
                @test x ≈ x0 rtol = 1e-10
                @test all(r .≈ r0)
            end
        end
    end

    @testset "Enzyme VJP of the node collision with respect to the weights" begin
        lat = D2Q9()
        m = random_mlp(rng, Float64; H = 3)
        fl = random_node(rng, Float64)
        F = SVector(1e-5, -2e-5)
        λ = ntuple(_ -> randn_test(rng), 9)
        make(θ) = LearnedCumulant(ν = 0.002, model = with_network_parameters(m, θ), scale = SCALE)
        θ0 = collect(network_parameters(m))
        _, gω, _ = collision_vjp(EnzymeVJP(), make(θ0), fl, lat, F, λ)
        J(θ) = sum(λ .* node_collide(make(θ), fl, lat, F))
        c = gradient_check(J, θ0, closure_gradient(make(θ0), gω))
        @test minimum(c.relative_error) < 1e-6
    end

    # The adjoint calls these once per node and step inside `Threads.@threads`. Flattening the weights by
    # splatting long tuples allocated there, and the training crashed (garbage values, then a segfault)
    @testset "flattening the weights and the node VJP do not allocate" begin
        lat = D2Q9()
        op = LearnedCumulant(ν = 0.002, model = random_mlp(rng, Float64; H = 8), scale = SCALE)
        fl = random_node(rng, Float64)
        F = SVector(1e-5, -2e-5)
        λ = ntuple(_ -> randn_test(rng), 9)
        @test length(relaxation_rates(op)) == 2 + nparameters(op.model) == 132
        ## (returning the long tuples to the caller would box them in the measurement on Julia 1.10: reduce
        ## them to a scalar inside functions of concrete argument types, as in test/adjoint.jl)
        @test allocations_of(op -> relaxation_rates(op)[end], op) == 0
        @test allocations_of(m -> network_parameters(m)[end], op.model) == 0
        @test allocations_of(op -> sum(collision_vjp(EnzymeVJP(), op, fl, lat, F, λ)[2]), op) == 0
    end

    @testset "adjoint: per-node force, drag and the weights" begin
        N = 8
        u0(i, j) = (0.03 * sin(2π * j / N) + 0.01 * cos(4π * i / N), 0.02 * cos(2π * i / N))
        force = (i, j) -> (2e-5 * sin(2π * (j - 0.5) / N), 0.0)
        model = random_mlp(rng, Float64; H = 3, σ = 0.3)
        op = LearnedCumulant(ν = 0.002, model = model, scale = SCALE)
        sim = Simulation(D2Q9(), (N, N); collision = op, T = Float64, force, brinkman = 2e-3, velocity = u0,
                         nonequilibrium = true)
        ref = Simulation(D2Q9(), (N, N); collision = Cumulant(ν = 0.004), T = Float64, force, brinkman = 2e-3,
                         velocity = u0, nonequilibrium = true)
        targets = [Float64.(velocity(step!(ref, 3))) for _ in 1:2]
        obj = VelocityMisfit(targets, [3, 6])
        r = adjoint_gradient(sim, obj, 6; vjp = EnzymeVJP())
        @test r.value ≈ forward_objective(sim, obj, 6)
        @test length(r.relaxation) == 2 + nparameters(model)
        θ0 = collect(network_parameters(model))
        J(θ) = forward_objective(sim, obj, 6;
                                 collision = LearnedCumulant(ν = 0.002, model = with_network_parameters(model, θ),
                                                             scale = SCALE))
        @test minimum(gradient_check(J, θ0, closure_gradient(op, r.relaxation)).relative_error) < 1e-5
        ## the drag (inverse permeability) with the explicit dependence of the misfit on it
        α = inverse_permeability(sim)
        ## (steps small enough that α stays positive)
        @test minimum(gradient_check(a -> forward_objective(sim, obj, 6; brinkman = a), α, r.brinkman_field;
                                     steps = 10.0 .^ (-4:-1:-8)).relative_error) < 1e-5
        ## the per-node force, with an objective that does not depend on the force explicitly
        w = randn_test(rng, N, N, 9)
        lin = adjoint_gradient(sim, LinearObjective(w), 6; vjp = EnzymeVJP())
        Fx = Array(sim.force.F)
        ## the explicit dependence of the misfit on the force (u = (Σ c h - F/2)/ρ) is in `force` (a uniform
        ## increment of the per-node force), not in `force_field`
        e = zeros(N, N, 2)
        e[:, :, 1] .= 1
        @test minimum(gradient_check(ε -> forward_objective(sim, obj, 6; force = Fx .+ ε .* e), 0.0, r.force[1];
                                     steps = 10.0 .^ (-7:-1:-10)).relative_error) < 1e-5
        @test minimum(gradient_check(F -> forward_objective(sim, LinearObjective(w), 6; force = F), Fx,
                                     lin.force_field).relative_error) < 1e-5
    end
end
