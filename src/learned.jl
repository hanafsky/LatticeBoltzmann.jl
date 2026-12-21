# Learned closures (issue #55): a cumulant collision whose higher-order relaxation rates are given, node by node,
# by a small neural network of the local non-equilibrium moments.
#
# The network has to run inside the collision kernels (CPU threads and GPUs), so the operator must be isbits:
# the weights live in `SMatrix`/`SVector` fields of a `StaticMLP`, not in the arrays of a deep-learning
# framework. A model trained with Lux.jl (or anything else) is converted with `StaticMLP(ps)`, where `ps` is a
# `NamedTuple` of layers with `weight` and `bias` fields (the layout of the parameters of a Lux `Chain` of
# `Dense` layers). The package itself does not depend on Lux.
#
# Gradients for training come from the discrete adjoint (adjoint.jl): `relaxation_rates(op)` lists the shear
# and bulk rates followed by every weight of the network, so the Enzyme VJP of the node collision returns the
# per-node sensitivity to each weight in `relaxation_field`, and their sum over the nodes is the gradient of
# the objective with respect to the weights.

using StaticArrays: SMatrix

# ---------------------------------------------------------------------------------------
# A small static multilayer perceptron
# ---------------------------------------------------------------------------------------

"""
    StaticDense(W, b)

One affine layer `x -> W x + b` of a [`StaticMLP`](@ref), with an `SMatrix` weight and an `SVector` bias.
"""
struct StaticDense{O,I,T,L}
    W::SMatrix{O,I,T,L}
    b::SVector{O,T}
end

"""
    StaticMLP(layers::StaticDense...)
    StaticMLP(ps::NamedTuple; T = Float32)

A small fully connected network whose weights are static arrays, so that it is isbits and can be evaluated
inside the collision kernels on the CPU and on GPUs. Every layer but the last is followed by `tanh`; the last
layer is linear.

The second form builds the network from the parameters of a chain of dense layers, given as a `NamedTuple`
of layers, each with a `weight` matrix (outputs × inputs) and a `bias` vector. This is the layout of the
parameters `ps` of a Lux.jl `Chain` of `Dense` layers (`Lux.setup`), so a Lux model with `tanh` hidden
activations and a linear output layer converts directly; the activations of the Lux model are not read and
must match.

Keep the network small (tens to a few hundred weights): it is evaluated at every node and step, and the
adjoint stores one sensitivity per weight and node.
"""
struct StaticMLP{L<:Tuple}
    layers::L
    function StaticMLP(layers::Tuple{Vararg{StaticDense}})
        isempty(layers) && throw(ArgumentError("the network needs at least one layer"))
        for k in 2:length(layers)
            size(layers[k].W, 2) == size(layers[k-1].W, 1) || throw(ArgumentError(
                "layer $k takes $(size(layers[k].W, 2)) inputs but layer $(k - 1) gives $(size(layers[k-1].W, 1))"))
        end
        return new{typeof(layers)}(layers)
    end
end
StaticMLP(layers::StaticDense...) = StaticMLP(layers)

function StaticMLP(ps::NamedTuple; T::Type{<:AbstractFloat} = Float32)
    isempty(ps) && throw(ArgumentError("the network needs at least one layer"))
    layers = map(values(ps)) do layer
        hasproperty(layer, :weight) && hasproperty(layer, :bias) || throw(ArgumentError(
            "each layer of ps needs `weight` and `bias` fields (a Lux `Dense` layer with a bias)"))
        W, b = layer.weight, layer.bias
        O, I = size(W)
        length(b) == O || throw(ArgumentError("bias of length $(length(b)) does not match a weight of size $(size(W))"))
        StaticDense(SMatrix{O,I,T}(W), SVector{O,T}(vec(b)))
    end
    return StaticMLP(Tuple(layers))
end

@inline _apply_layers(x, last::StaticDense) = last.W * x + last.b
@inline _apply_layers(x, l::StaticDense, rest::StaticDense...) = _apply_layers(map(tanh, l.W * x + l.b), rest...)
@inline (m::StaticMLP)(x::SVector) = _apply_layers(x, m.layers...)

"""
    network_parameters(m::StaticMLP)

All weights of the network as one flat tuple, layer by layer: the weight matrix in column-major order, then
the bias. This is the order of the weights in [`relaxation_rates`](@ref) of a [`LearnedCumulant`](@ref), and
the order expected by [`with_network_parameters`](@ref). (`vec(weight)` followed by `bias` for each layer of a
Lux parameter `NamedTuple` gives the same order.)
"""
@inline network_parameters(m::StaticMLP) = _flat_parameters((), m.layers)

# The tuple `(head..., W₁..., b₁..., W₂..., b₂..., ...)` written out element by element. Splatting long tuples
# (`(t1..., t2...)` with more than 32 elements), and on Julia 1.10 also `vcat` of long static vectors, is not
# type stable and allocates, which matters in the adjoint (one call per node and step).
@generated function _flat_parameters(head::Tuple, layers::Tuple{Vararg{StaticDense}})
    args = Any[:(head[$k]) for k in 1:fieldcount(head)]
    for (n, L) in enumerate(layers.parameters)
        O, I = L.parameters[1], L.parameters[2]
        append!(args, (:(layers[$n].W[$j]) for j in 1:O*I))
        append!(args, (:(layers[$n].b[$j]) for j in 1:O))
    end
    return :(@inbounds tuple($(args...)))
end

"""
    with_network_parameters(m::StaticMLP, θ)

A network of the same shape as `m` with the weights `θ` (a vector or tuple in the order of
[`network_parameters`](@ref)).
"""
function with_network_parameters(m::StaticMLP, θ)
    length(θ) == nparameters(m) || throw(ArgumentError(
        "expected $(nparameters(m)) weights, got $(length(θ))"))
    k = Ref(0)
    layers = map(m.layers) do l
        T = eltype(l.b)
        nW, nb = length(l.W), length(l.b)
        W = typeof(l.W)(ntuple(i -> T(θ[k[]+i]), nW))
        b = typeof(l.b)(ntuple(i -> T(θ[k[]+nW+i]), nb))
        k[] += nW + nb
        StaticDense(W, b)
    end
    return StaticMLP(layers)
end

"""
    nparameters(m::StaticMLP)

The number of weights (and biases) of the network.
"""
nparameters(m::StaticMLP) = sum(l -> length(l.W) + length(l.b), m.layers)

ninputs(m::StaticMLP) = size(first(m.layers).W, 2)
noutputs(m::StaticMLP) = size(last(m.layers).W, 1)

_convert_layer(::Type{T}, l::StaticDense{O,I}) where {T,O,I} = StaticDense(SMatrix{O,I,T}(l.W), SVector{O,T}(l.b))
with_precision(::Type{T}, m::StaticMLP) where {T} = StaticMLP(map(l -> _convert_layer(T, l), m.layers))

# ---------------------------------------------------------------------------------------
# The operator
# ---------------------------------------------------------------------------------------

"""
    LearnedCumulant(; ν, model, scale, ωb = 1, bounds = (0.05, 1.95))
    LearnedCumulant(; τ, model, scale, ωb = 1, bounds = (0.05, 1.95))

The [`Cumulant`](@ref) collision with higher-order relaxation rates predicted at every node and step by a small
network `model` (a [`StaticMLP`](@ref)) from rotation- and reflection-invariant features of the local
non-equilibrium moments (issue #55). `D2Q9` only.

The shear rate (set by `ν` or `τ`, the viscosity) and the bulk rate `ωb` are fixed and never touched by the
network, so the viscosity of the operator is exactly that of `Cumulant(; ν, ωb)`. The network gives the rates
of the third-order cumulants (`C_21`, `C_12`) and of the fourth-order cumulant `C_22`:

    (ω₃, ω₄) = a .+ (b - a) .* (1 .+ tanh.(z ./ 2)) ./ 2,   z = model(x)

with `(a, b) = bounds`, `0 < a < b < 2`. If the network has a single output, the same rate is used for both
orders. The logistic function is written with `tanh` so that it does not overflow (for large `|z|` it
saturates at the bounds, which lie strictly inside `(0, 2)`). With the default bounds (symmetric about 1), a network whose last layer is zero gives `ω₃ = ω₄ = 1`,
and the operator reproduces `Cumulant(; ν, ωb)` (with its default `ωh = 1`) to the last bit.

The features `x` are four invariants of the pre-collision cumulants (central Hermite moments, deviations from
equilibrium) under the symmetry group of the square lattice (rotations by 90° and reflections), made
dimensionless with the density and the scales `scale = (s₂, s₃, s₄)`:

    x₁ = asinh((k₂₀ + k₀₂) / (ρ s₂))                     trace of the non-equilibrium stress
    x₂ = asinh(((k₂₀ - k₀₂)²/4 + k₁₁²) / (ρ s₂)²)         squared deviatoric stress
    x₃ = asinh((k₂₁² + k₁₂²) / (ρ s₃)²)                   squared third-order cumulants
    x₄ = asinh(C₂₂ / (ρ s₄))                              fourth-order cumulant

Choose the scales as typical magnitudes of these moments in the flow (for example their root mean square in
the training data), so that the features are of order one; they are constants of the operator, not trained.

The network can be any isbits callable that maps an `SVector{4,T}` to an `SVector` of length 1 or 2; only a
[`StaticMLP`](@ref) exposes its weights to the adjoint ([`relaxation_rates`](@ref) lists `(ω, ωb, weights...)`,
in the order of [`network_parameters`](@ref)), which is how a closure is trained a-posteriori with
[`adjoint_gradient`](@ref) and `EnzymeVJP()` (see the manual page on learned closures).

External forcing, [`Smagorinsky`](@ref), sponge layers and `brinkman` work as for `Cumulant`. The operator is
isbits when the network is, and runs on GPUs (with `T = Float32`, the default precision of `Simulation`).
"""
struct LearnedCumulant{T<:AbstractFloat,M} <: AbstractMomentCollision
    ω::T
    ωb::T
    model::M
    scale::SVector{3,T}
    lo::T
    hi::T
end

function LearnedCumulant(; ν = nothing, τ = nothing, model, scale, ωb = 1, bounds = (0.05, 1.95))
    lo, hi = bounds
    _check_closure_constants(lo, hi, scale)
    0 < ωb < 2 || throw(ArgumentError("ωb must be between 0 and 2: got $ωb"))
    model isa StaticMLP && (ninputs(model) == 4 && noutputs(model) in (1, 2) || throw(ArgumentError(
        "the network must take 4 inputs and give 1 or 2 outputs: got $(ninputs(model)) → $(noutputs(model))")))
    isbits(model) || throw(ArgumentError("the network must be isbits (a StaticMLP, for example)"))
    ω, b, a, c = promote(1 / _relaxation_time(ν, τ), ωb, lo, hi)
    T = typeof(ω)
    ## Checked again after the promotion (a value just below 2 may round to 2)
    0 < b < 2 || throw(ArgumentError("ωb rounds to $b in $T; it must be between 0 and 2"))
    m = model isa StaticMLP ? with_precision(T, model) : model
    return LearnedCumulant{T,typeof(m)}(ω, b, m, SVector{3,T}(scale), a, c)
end

function _check_closure_constants(lo, hi, scale)
    0 < lo < hi < 2 || throw(ArgumentError("bounds must satisfy 0 < a < b < 2: got $((lo, hi))"))
    length(scale) == 3 && all(s -> isfinite(s) && s > 0, scale) || throw(ArgumentError(
        "scale must be three positive finite numbers (s₂, s₃, s₄): got $scale"))
    return nothing
end

viscosity(op::LearnedCumulant) = (1 / op.ω - 1 // 2) / 3
shear_relaxation(op::LearnedCumulant) = op.ω
_network_precision(::Type{T}, m::StaticMLP) where {T} = with_precision(T, m)
_network_precision(::Type{T}, m) where {T} = m
# The bounds and scales are checked again after rounding (a bound just below 2 may round to 2 in `Float32`)
function with_precision(::Type{T}, op::LearnedCumulant) where {T}
    m = _network_precision(T, op.model)
    lo, hi, scale = T(op.lo), T(op.hi), SVector{3,T}(op.scale)
    _check_closure_constants(lo, hi, scale)
    return LearnedCumulant{T,typeof(m)}(T(op.ω), T(op.ωb), m, scale, lo, hi)
end
function _check_working_precision(op::LearnedCumulant)
    _check_shear_rate(op.ω, "ω")
    _check_rate(op.ωb, "the relaxation rate of the bulk viscosity ωb", "use T = Float64 or a rate farther from 0 and 2")
end
@inline scale_viscosity(op::LearnedCumulant{T,M}, s::T) where {T,M} =
    LearnedCumulant{T,M}(scaled_rate(op.ω, s), op.ωb, op.model, op.scale, op.lo, op.hi)

check_collision(::LearnedCumulant, ::D2Q9) = nothing
check_collision(op::LearnedCumulant, lat::AbstractLattice) = throw(ArgumentError(
    "LearnedCumulant works on D2Q9 only (its features are invariants of the square lattice); " *
    "got $(nameof(typeof(lat)))"))

# The underlying cumulant operator with fixed higher-order rate `ωh`
@inline _cumulant(op::LearnedCumulant{T}, ωh::T = one(T)) where {T} = Cumulant{T}(op.ω, op.ωb, ωh)

"""
    closure_features(op, x, ρinv)

The four invariant features (see [`LearnedCumulant`](@ref)) of the pre-collision cumulants `x` (`D2Q9`, tensor
order: position `1 + n_x + 3 n_y`) of a node with density `1/ρinv`.
"""
@inline function closure_features(op::LearnedCumulant{T}, x::NTuple{9,T}, ρinv::T) where {T}
    s2, s3, s4 = op.scale
    @inbounds k20, k11, k21, k02, k12, c22 = x[3], x[5], x[6], x[7], x[8], x[9]
    a2 = ρinv / s2
    tr = (k20 + k02) * a2
    dev = ((k20 - k02) * (k20 - k02) / 4 + k11 * k11) * a2 * a2
    a3 = ρinv / s3
    third = (k21 * k21 + k12 * k12) * a3 * a3
    fourth = c22 * ρinv / s4
    return SVector{4,T}(asinh(tr), asinh(dev), asinh(third), asinh(fourth))
end

# The clamp only guards against rounding: in single precision the formula can round past `hi` when the tanh
# saturates (for example `hi = prevfloat(2f0)` gives 2). It changes nothing inside the interval (`z = 0` still
# gives exactly `(lo + hi)/2`), and its derivative is that of the formula wherever it does not bind.
# (Written with `ifelse`: `clamp` made the CPU step about 4 times slower.)
@inline function _bounded(op::LearnedCumulant{T}, z::T) where {T}
    ω = op.lo + (op.hi - op.lo) * (1 + tanh(z / 2)) / 2
    return ifelse(ω > op.hi, op.hi, ifelse(ω < op.lo, op.lo, ω))
end

@inline function _higher_rates(op::LearnedCumulant{T}, z::SVector{1,T}) where {T}
    ω = _bounded(op, @inbounds z[1])
    return ω, ω
end
@inline _higher_rates(op::LearnedCumulant{T}, z::SVector{2,T}) where {T} =
    (_bounded(op, @inbounds z[1]), _bounded(op, @inbounds z[2]))

"""
    closure_rates(op, x, ρinv) -> (ω₃, ω₄)

The relaxation rates of the third- and fourth-order cumulants that the network of [`LearnedCumulant`](@ref)
gives for the pre-collision cumulants `x` of a node with density `1/ρinv`.
"""
@inline closure_rates(op::LearnedCumulant{T}, x::NTuple{9,T}, ρinv::T) where {T} =
    _higher_rates(op, op.model(closure_features(op, x, ρinv)))

@inline to_moments(op::LearnedCumulant{T}, fl::NTuple{Q,T}, δρ::T, u::SVector{D,T}, lat::AbstractLattice{D,Q},
                   F::SVector{D,T}) where {D,Q,T} = to_moments(_cumulant(op), fl, δρ, u, lat, F)
@inline from_moments(op::LearnedCumulant{T}, m::NTuple{Q,T}, δρ::T, u::SVector{D,T}, lat::AbstractLattice{D,Q},
                     F::SVector{D,T}) where {D,Q,T} = from_moments(_cumulant(op), m, δρ, u, lat, F)

# The same steps as `relax(::Cumulant, ...)` (cumulant.jl), with the third- and fourth-order rates from the network.
# The second-order part (shear rate, bulk rate and the Galilean correction) is that of the fixed `Cumulant`.
# (D2Q9 only, as `check_collision` enforces: the features read the D2Q9 cumulants.)
@inline function relax(op::LearnedCumulant{T}, m::NTuple{9,T}, δρ::T, u::SVector{2,T}, lat::AbstractLattice{2,9},
                       F::SVector{2,T}) where {T}
    base = _cumulant(op)
    ρinv = 1 / (1 + δρ)
    x = to_relaxed(base, m, u, ρinv)
    ω3, ω4 = closure_rates(op, x, ρinv)
    normal = SVector{2,T}(ntuple(a -> @inbounds(x[1+2*tensor_stride(a)]), Val(2)))
    relaxed = relax_normal(base, normal, u)
    xo = ntuple(Val(9)) do p
        @inline
        o = moment_order(p, Val(2))
        a = squared_axis(p, Val(2))
        o < 2 ? zero(T) : o == 3 ? (1 - ω3) * @inbounds(x[p]) : o > 3 ? (1 - ω4) * @inbounds(x[p]) :
        a == 0 ? (1 - op.ω) * @inbounds(x[p]) : @inbounds(relaxed[a])
    end
    return from_relaxed(base, xo, u, ρinv)
end

# The initial distribution is built as for the fixed operator (higher-order cumulants zero after collision)
initial_higher(op::LearnedCumulant, lat::AbstractLattice{D,Q}, ρ::T, Π::NTuple{D,SVector{D,T}},
               u::SVector{D,T}) where {D,Q,T} = initial_higher(_cumulant(with_precision(T, op)), lat, ρ, Π, u)

# The adjoint: shear rate, bulk rate, then the weights of the network
@inline relaxation_rates(op::LearnedCumulant) = _closure_rates(op, op.model)
@inline _closure_rates(op::LearnedCumulant, m::StaticMLP) = _flat_parameters((op.ω, op.ωb), m.layers)
@inline _closure_rates(op::LearnedCumulant, m) = (op.ω, op.ωb)
viscosity_gradient(op::LearnedCumulant, g) = -3 * op.ω^2 * g[1]

"""
    closure_gradient(op::LearnedCumulant, g)

The part of a sensitivity `g` in the order of [`relaxation_rates`](@ref) (for example the `relaxation` field
returned by [`adjoint_gradient`](@ref)) that belongs to the weights of the network, as a `Vector` in the order
of [`network_parameters`](@ref).
"""
closure_gradient(op::LearnedCumulant, g) = collect(Tuple(g)[3:end])
closure_gradient(b::Union{Brinkman,BrinkmanNode}, g) = closure_gradient(b.op, g)
closure_gradient(sm::Smagorinsky, g) = closure_gradient(sm.op, Base.front(Tuple(g)))
