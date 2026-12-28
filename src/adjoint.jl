# Discrete adjoint infrastructure (issue #48).
#
# One forward step is the composition of the per-node collision `C` and the linear streaming `P`
# (pull and halfway bounce-back, periodic at the domain edges). The array `f` holds post-collision
# distributions, so
#
#     f^{n+1} = Φ(f^n; θ) = M C(P f^n; θ)
#
# (`M` is the mask that zeros solid nodes, `θ` the relaxation rates and the body force). The discrete
# adjoint for an objective `J` is
#
#     λ^n = Pᵀ C'(P f^n)ᵀ λ^{n+1} + ∂J/∂f^n,      dJ/dθ = Σ_n (∂C/∂θ)ᵀ λ^{n+1} + ∂J/∂θ
#
# Only the per-node collision needs differentiating; that alone is done by automatic differentiation
# (Enzyme, package extension) or by a hand-written transposed Jacobian. `Pᵀ` is the reverse shift and
# the transpose of bounce-back, written by hand.
#
# In simulations with porosity (`Brinkman` in porosity.jl) the per-node inverse permeability `α` is also
# part of `θ`. At open-boundary nodes (`velocity_bc`, `density_bc`) the distributions are reconstructed
# before the collision (`open_boundary` in kernels.jl). That map is also closed within the node, so it
# suffices to replace `C` by the composition.
#
# With interpolated bounce-back (`shape`) the streaming `P` is a linear map that depends on the wall
# distance `qw`. Its transpose (`adjoint_stream_interpolated!`) is written by hand, together with the
# sensitivity with respect to `qw`, `(∂P/∂qw)ᵀ μ` (issue #51): the sensitivity when only the distances
# move and the placement of the solid nodes is fixed.
#
# The force may be uniform or given per node (`NodeForce`, issue #55): the node collision and the objectives
# read the force of their node with `node_force(F, I)`, as the forward kernels do.
#
# Supported: CPU `Array`, `TwoGrid`, stationary walls, periodic boundaries, open boundaries and
# interpolated bounce-back. Moving walls, `EsotericPull` and sponge layers are not handled.
#
# Among the turbulence models, `Smagorinsky` is a collision closed within the node, so it enters `C`
# as it is. The model constant `C` is placed in the same `θ` tuple as the relaxation rates
# (`relaxation_rates`), and `(∂C/∂θ)ᵀ λ` is computed with Enzyme (issue #53). `WALE`, which reads the
# velocity of neighbouring nodes, is not handled.

# ---------------------------------------------------------------------------------------
# Gradient check
# ---------------------------------------------------------------------------------------

"""
    GradientCheck

Result of [`gradient_check`](@ref).

- `adjoint`: the directional derivative `g·d` computed from the gradient `g` under test
- `steps`: the finite-difference step sizes
- `finite_difference`: the central difference `(J(θ + h d) - J(θ - h d)) / 2h` for each step size
- `relative_error`: the relative error `|difference - g·d| / max(|difference|, |g·d|)` for each step size

`minimum(check.relative_error)` is the error at the best-matching step size. `show` prints a table.
"""
struct GradientCheck
    adjoint::Float64
    steps::Vector{Float64}
    finite_difference::Vector{Float64}
    relative_error::Vector{Float64}
end

function Base.show(io::IO, ::MIME"text/plain", c::GradientCheck)
    println(io, "GradientCheck: adjoint directional derivative = ", c.adjoint)
    println(io, "  h          central difference        relative error")
    for k in eachindex(c.steps)
        println(io, "  ", rpad(c.steps[k], 9), "  ", rpad(c.finite_difference[k], 24), "  ",
                c.relative_error[k])
    end
    print(io, "  minimum relative error = ", minimum(c.relative_error; init = Inf))
end

"""
    gradient_check(J, θ, g; direction = pseudo-random, steps = 10.0 .^ (-2:-1:-8))

Compare the gradient `g` of a scalar objective `J(θ)` (computed by the adjoint or otherwise) with
central differences.

Taking one difference per design variable is expensive, so the directional derivative `g·d` along a
single direction `d` is compared with `(J(θ + h d) - J(θ - h d)) / 2h`. The step size `h` is swept to
build a table of errors: the truncation error falls as `h²` and the rounding error grows as `1/h`, so
for a correct gradient the error bottoms out in between. If the error does not fall as `h` decreases,
the gradient is wrong.

`θ` is an array of reals or a real. `direction` has the same shape as `θ`; when omitted it is a
pseudo-random unit vector (the same direction on every call). `J` is a function that takes an array of
the same shape as `θ` (a real if `θ` is a real) and returns a scalar.
The result is a [`GradientCheck`](@ref).
"""
function gradient_check(J, θ::AbstractArray{<:Real}, g::AbstractArray{<:Real};
                        direction::AbstractArray{<:Real} = _random_direction(θ),
                        steps = 10.0 .^ (-2:-1:-8))
    size(g) == size(θ) && size(direction) == size(θ) ||
        throw(ArgumentError("the shapes of θ, g and direction $(size(θ)), $(size(g)), $(size(direction)) " *
                            "do not match"))
    predicted = sum(Float64(g[k]) * Float64(direction[k]) for k in eachindex(θ, g, direction);
                    init = 0.0)
    hs = Float64[h for h in steps]
    fd = Float64[(Float64(J(θ .+ h .* direction)) - Float64(J(θ .- h .* direction))) / 2h for h in hs]
    relerr = Float64[abs(d - predicted) / max(abs(d), abs(predicted), floatmin(Float64)) for d in fd]
    return GradientCheck(predicted, hs, fd, relerr)
end

gradient_check(J, θ::Real, g::Real; steps = 10.0 .^ (-2:-1:-8)) =
    gradient_check(x -> J(x[1]), [float(θ)], [float(g)]; direction = [1.0], steps)

# Default direction. Returns the same direction on every call (depending on the RNG state, some
# directions give a small directional derivative and the relative-error check occasionally fails).
# The components are pseudo-random numbers in [-1, 1) (xorshift64*).
function _random_direction(θ::AbstractArray{<:Real})
    d = Array{Float64}(undef, size(θ))
    x = 0x9e3779b97f4a7c15
    for k in eachindex(d)
        x ⊻= x >> 12
        x ⊻= x << 25
        x ⊻= x >> 27
        d[k] = 2 * ((x * 0x2545f4914f6cdd1d) >> 11) / 2.0^53 - 1
    end
    return d ./ sqrt(sum(abs2, d))
end

# ---------------------------------------------------------------------------------------
# Local VJP of the collision
# ---------------------------------------------------------------------------------------

"""
    relaxation_rates(op)

Tuple of the relaxation rates of a collision operator. The sensitivities with respect to the
relaxation rates returned by the adjoint follow this order.
`BGK`, `Regularized` and `RecursiveRegularized` give `(ω,)`, `TRT` gives `(ωp, ωm)`,
`CentralMoment` and `Cumulant` give `(ω, ωb, ωh)`.

[`Smagorinsky`](@ref) appends the model constant `C` to the tuple of the wrapped operator
(`(ω, C)` for `Smagorinsky(BGK)`, `(ωp, ωm, C)` for `Smagorinsky(TRT)`). The last entry of the
`relaxation` returned by the adjoint is then `dJ/dC` ([`smagorinsky_gradient`](@ref)). It is not a
relaxation rate, but it is placed in the same tuple as a scalar held by the collision operator.
"""
relaxation_rates(op::BGK) = (op.ω,)
relaxation_rates(op::TRT) = (op.ωp, op.ωm)
relaxation_rates(op::RegularizedFamily) = (op.ω,)
relaxation_rates(op::CentralFamily) = (op.ω, op.ωb, op.ωh)
relaxation_rates(b::Union{Brinkman,BrinkmanNode}) = relaxation_rates(b.op)
relaxation_rates(sm::Smagorinsky) = (relaxation_rates(sm.op)..., sm.constant)

"""
    viscosity_gradient(op, g)

Convert the sensitivity `g` with respect to the relaxation rates (in the order of
[`relaxation_rates`](@ref)) into the sensitivity with respect to the kinematic viscosity `ν`. For `TRT`
the magic parameter `Λ = (1/ωp - 1/2)(1/ωm - 1/2)` is held fixed while `ν` varies. For `CentralMoment`
and `Cumulant`, `ωb` and `ωh` are held fixed. For [`Smagorinsky`](@ref), the model constant `C` is held
fixed and the molecular viscosity (the `ν` of the wrapped operator) varies.
"""
viscosity_gradient(op::Union{BGK,RegularizedFamily,CentralFamily}, g) = -3 * op.ω^2 * g[1]
function viscosity_gradient(op::TRT, g)
    ## τp = 3ν + 1/2 and τm = Λ / (3ν) + 1/2, so dωp/dν = -3 ωp² and dωm/dν = ωm² (τm - 1/2) / ν
    dωm = op.ωm^2 * (1 / op.ωm - 1 // 2) / viscosity(op)
    return -3 * op.ωp^2 * g[1] + dωm * g[2]
end
viscosity_gradient(b::Union{Brinkman,BrinkmanNode}, g) = viscosity_gradient(b.op, g)
viscosity_gradient(sm::Smagorinsky, g) = viscosity_gradient(sm.op, Base.front(Tuple(g)))

"""
    magic_parameter_gradient(op, g)

Convert the sensitivity `g` with respect to the relaxation rates (in the order of
[`relaxation_rates`](@ref)) into the sensitivity with respect to the `TRT` magic parameter
`Λ = (1/ωp - 1/2)(1/ωm - 1/2)`. The viscosity (`ωp`) is held fixed.
`op` is a `TRT`, or a `Smagorinsky` or `Brinkman` wrapping a `TRT`.
"""
function magic_parameter_gradient(op::TRT, g)
    ## τm = Λ / (τp - 1/2) + 1/2, so dωm/dΛ = -ωm² / (τp - 1/2)
    return -op.ωm^2 / (1 / op.ωp - 1 // 2) * g[2]
end
magic_parameter_gradient(b::Union{Brinkman,BrinkmanNode}, g) = magic_parameter_gradient(b.op, g)
magic_parameter_gradient(sm::Smagorinsky, g) = magic_parameter_gradient(sm.op, Base.front(Tuple(g)))
magic_parameter_gradient(op::AbstractCollision, g) = throw(ArgumentError(
    "only TRT has the magic parameter Λ: $(nameof(typeof(op)))"))

"""
    smagorinsky_gradient(op, g)

Extract the sensitivity with respect to the [`Smagorinsky`](@ref) model constant `C` (the last entry)
from the sensitivity `g` with respect to the relaxation rates (in the order of
[`relaxation_rates`](@ref)). The molecular viscosity is held fixed. `op` is a `Smagorinsky`, or a
`Brinkman` wrapping one.
"""
smagorinsky_gradient(::Smagorinsky, g) = Tuple(g)[end]
smagorinsky_gradient(b::Union{Brinkman,BrinkmanNode}, g) = smagorinsky_gradient(b.op, g)
smagorinsky_gradient(op::AbstractCollision, g) = throw(ArgumentError(
    "only Smagorinsky has the model constant C: $(nameof(typeof(op)))"))

"""
    node_collide(op, hl, lattice, F)

The collision of one node. Compute the macroscopic quantities from the incoming distributions `hl`
(with the weights subtracted), collide, and return the post-collision distributions. This is the
function the adjoint differentiates: the composition of `moments` and `collide`.
"""
@inline function node_collide(op::AbstractCollision, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                              F::SVector{D,T}) where {D,Q,T}
    δρ, u = moments(fl, lat, F)
    return collide(op, fl, δρ, u, lat, F)
end

"""
    AbstractVJP

How the vector-Jacobian product of the collision is computed: [`AnalyticVJP`](@ref) or
[`EnzymeVJP`](@ref).
"""
abstract type AbstractVJP end

"""
    AnalyticVJP()

Hand-written transposed Jacobian. Available for `BGK` and `TRT`. Works without loading Enzyme.
"""
struct AnalyticVJP <: AbstractVJP end

"""
    EnzymeVJP()

Computed with Enzyme's reverse mode. Available for every collision operator. The package extension
must be loaded with `using Enzyme`.
"""
struct EnzymeVJP <: AbstractVJP end

"""
    default_vjp(op)

The default VJP for the collision operator `op`: `AnalyticVJP()` for `BGK` and `TRT`, which have a
hand-written one, and `EnzymeVJP()` for the others.
"""
default_vjp(::Union{BGK,TRT}) = AnalyticVJP()
default_vjp(::AbstractCollision) = EnzymeVJP()
default_vjp(b::Union{Brinkman,BrinkmanNode}) = default_vjp(b.op)

"""
    collision_vjp(vjp, op, hl, lattice, F, λ) -> (λin, gω, gF)

The vector-Jacobian product of the per-node collision `h′ = node_collide(op, hl, lattice, F)`.
Takes the adjoint `λ` (`NTuple{Q}`) of the post-collision distributions and returns three things:

- `λin = (∂h′/∂hl)ᵀ λ`: the adjoint of the incoming distributions (`NTuple{Q}`)
- `gω = (∂h′/∂ω)ᵀ λ`: the sensitivity with respect to the relaxation rates (a tuple in the order of [`relaxation_rates`](@ref))
- `gF = (∂h′/∂F)ᵀ λ`: the sensitivity with respect to the body force (`SVector{D}`)

The dependence of the macroscopic quantities (density and velocity) on `hl` and `F` is included.

If `op` is a [`BrinkmanNode`](@ref) (a porous node), the path through the drag `-α ρ u` is included
and `F` is the uniform body force `G`. Use `node_vjp` when the sensitivity with respect to the inverse
permeability `α` is also needed.
"""
function collision_vjp end

# The body of the Enzyme version. The typed methods are defined by the package extension
# (ext/LatticeBoltzmannEnzymeExt.jl).
enzyme_collision_vjp(op, fl, lat, F, λ) = throw(ArgumentError(
    "EnzymeVJP requires Enzyme to be loaded (using Enzyme)"))

_enzyme_loaded() = Base.get_extension(@__MODULE__, :LatticeBoltzmannEnzymeExt) !== nothing

@inline collision_vjp(::EnzymeVJP, op::AbstractCollision, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                      F::SVector{D,T}, λ::NTuple{Q,T}) where {D,Q,T} =
    enzyme_collision_vjp(op, fl, lat, F, λ)

# Backpropagation through the equilibrium distribution and the forcing term. `ēq`, `s̄p` and `s̄m` are
# the per-direction adjoints of the equilibrium distribution and of the symmetric and antisymmetric
# parts of the forcing term. Returns the part to add to the adjoint of the incoming distributions and
# the sensitivity with respect to the body force.
#
#     δρ = Σ h_q,   j = Σ h_q c_q + F/2,   u = j / (1 + δρ)
#     heq_q = w_q (δρ + ρ (3 c·u + 9/2 (c·u)² - 3/2 u·u))
#     Sp_q = w_q (9 (c·u)(c·F) - 3 u·F),   Sm_q = 3 w_q c·F
@inline function _macroscopic_pullback(fl::NTuple{Q,T}, lat::AbstractLattice{D,Q}, F::SVector{D,T},
                                       ēq::NTuple{Q,T}, s̄p::NTuple{Q,T},
                                       s̄m::NTuple{Q,T}) where {D,Q,T}
    c = velocities(lat)
    w = weights(lat, T)
    δρ, u = moments(fl, lat, F)
    ρ = 1 + δρ
    uu = sdot(u, u)
    ## per-direction contributions to (δρ, u, F)
    δρ̄q = ntuple(Val(Q)) do q
        @inline
        cu = sdot(c[q], u)
        ēq[q] * w[q] * (1 + 3 * cu + T(9) / 2 * cu * cu - T(3) / 2 * uu)
    end
    ūq = ntuple(Val(Q)) do q
        @inline
        cq = SVector{D,T}(c[q])
        cu, cF = sdot(cq, u), sdot(cq, F)
        (ēq[q] * w[q] * ρ) * (3 * cq + 9 * cu * cq - 3 * u) + (s̄p[q] * w[q]) * (9 * cF * cq - 3 * F)
    end
    F̄q = ntuple(Val(Q)) do q
        @inline
        cq = SVector{D,T}(c[q])
        (s̄p[q] * w[q]) * (9 * sdot(cq, u) * cq - 3 * u) + (3 * s̄m[q] * w[q]) * cq
    end
    ū = sum(ūq)
    ## u = j / ρ
    j̄ = ū / ρ
    δρ̄ = sum(δρ̄q) - sdot(ū, u) / ρ
    add = ntuple(q -> δρ̄ + sdot(c[q], j̄), Val(Q))
    return add, sum(F̄q) + j̄ / 2
end

@inline function collision_vjp(::AnalyticVJP, op::BGK{T}, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                               F::SVector{D,T}, λ::NTuple{Q,T}) where {D,Q,T}
    ## h′_q = h_q - ω (h_q - heq_q) + (1 - ω/2) (Sp_q + Sm_q)
    ω = op.ω
    δρ, u = moments(fl, lat, F)
    s̄ = map(l -> (1 - ω / 2) * l, λ)
    add, F̄ = _macroscopic_pullback(fl, lat, F, map(l -> ω * l, λ), s̄, s̄)
    λin = ntuple(q -> (1 - ω) * λ[q] + add[q], Val(Q))
    ω̄ = sum(ntuple(Val(Q)) do q
        @inline
        Sp, Sm = guo_source(u, F, lat, q)
        -λ[q] * ((fl[q] - equilibrium(δρ, u, lat, q)) + (Sp + Sm) / 2)
    end)
    return λin, (ω̄,), F̄
end

@inline function collision_vjp(::AnalyticVJP, op::TRT{T}, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                               F::SVector{D,T}, λ::NTuple{Q,T}) where {D,Q,T}
    ## h′_q = h_q - ωp n⁺_q - ωm n⁻_q + (1 - ωp/2) Sp_q + (1 - ωm/2) Sm_q
    ## n±_q = (h_q ± h_q̄)/2 - (heq_q ± heq_q̄)/2, so the transpose goes through the symmetric and
    ## antisymmetric parts λ± of λ
    ωp, ωm = op.ωp, op.ωm
    δρ, u = moments(fl, lat, F)
    ## ωp λ⁺_q + ωm λ⁻_q
    mix = ntuple(Val(Q)) do q
        @inline
        qb = opposite(q)
        ωp * (λ[q] + λ[qb]) / 2 + ωm * (λ[q] - λ[qb]) / 2
    end
    add, F̄ = _macroscopic_pullback(fl, lat, F, mix, map(l -> (1 - ωp / 2) * l, λ),
                                    map(l -> (1 - ωm / 2) * l, λ))
    λin = ntuple(q -> λ[q] - mix[q] + add[q], Val(Q))
    ω̄ = ntuple(Val(Q)) do q
        @inline
        qb = opposite(q)
        feq, feqb = equilibrium(δρ, u, lat, q), equilibrium(δρ, u, lat, qb)
        np = (fl[q] + fl[qb]) / 2 - (feq + feqb) / 2
        nm = (fl[q] - fl[qb]) / 2 - (feq - feqb) / 2
        Sp, Sm = guo_source(u, F, lat, q)
        (-λ[q] * (np + Sp / 2), -λ[q] * (nm + Sm / 2))
    end
    return λin, (sum(map(first, ω̄)), sum(map(last, ω̄))), F̄
end

# ---------------------------------------------------------------------------------------
# VJP of porous nodes and open-boundary nodes
# ---------------------------------------------------------------------------------------

"""
    node_vjp(vjp, op, hl, lattice, G, λ) -> (λin, gω, gG, gα)

[`collision_vjp`](@ref) plus the sensitivity with respect to the inverse permeability `α`,
`gα = (∂h′/∂α)ᵀ λ`. If `op` is not a [`BrinkmanNode`](@ref), `gα = 0`.

The collision of a porous node equals the collision of the wrapped operator with the force
`F = G - a n` (`n = Σ c h + G/2`, `a = α / (1 + α/2)`) (the velocity returned by
`moments(hl, lattice, F)` is then `n / (ρ (1 + α/2))`). So the VJP of the wrapped operator is called
with `F`, and the dependence of `F` on `hl`, `G` and `α` is added by the chain rule. The inner VJP may
be hand-written or Enzyme.
"""
@inline function node_vjp(vjp::AbstractVJP, op::AbstractCollision, fl::NTuple{Q,T},
                          lat::AbstractLattice{D,Q}, F::SVector{D,T}, λ::NTuple{Q,T}) where {D,Q,T}
    λin, gω, gF = collision_vjp(vjp, op, fl, lat, F, λ)
    return λin, gω, gF, zero(T)
end

@inline function node_vjp(vjp::AbstractVJP, b::BrinkmanNode{C,T}, fl::NTuple{Q,T},
                          lat::AbstractLattice{D,Q}, G::SVector{D,T}, λ::NTuple{Q,T}) where {C,D,Q,T}
    c = velocities(lat)
    s = 1 / (1 + b.α / 2)
    a = b.α * s
    n = tuplesum(ntuple(q -> fl[q] * c[q], Val(Q))) + G / 2
    λ0, gω, F̄ = collision_vjp(vjp, b.op, fl, lat, G - a * n, λ)
    ## F = G - a n, n = Σ c h + G/2, da/dα = s²
    n̄ = -a * F̄
    λin = ntuple(q -> λ0[q] + sdot(c[q], n̄), Val(Q))
    return λin, gω, F̄ + n̄ / 2, -s * s * sdot(F̄, n)
end

@inline function collision_vjp(vjp::AbstractVJP, b::BrinkmanNode{C,T}, fl::NTuple{Q,T},
                               lat::AbstractLattice{D,Q}, F::SVector{D,T},
                               λ::NTuple{Q,T}) where {C,D,Q,T}
    λin, gω, gF, _ = node_vjp(vjp, b, fl, lat, F, λ)
    return λin, gω, gF
end

"""
    open_node_collide(op, hl, t, ub, δρb, lattice, F)

The update of one open-boundary node: reconstruct the incoming distributions (`open_boundary`) and
collide. `t` is the node flag, `ub` and `δρb` the prescribed velocity and density deviation. The same
composition as in the forward kernel; this is the function the adjoint differentiates.
"""
@inline function open_node_collide(op::AbstractCollision, fl::NTuple{Q,T}, t::UInt8, ub::SVector{D,T},
                                   δρb::T, lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {D,Q,T}
    freg, δρ, v = open_boundary(fl, t, ub, δρb, lat)
    return collide(op, freg, δρ, v, lat, F)
end

"""
    open_collision_vjp(vjp, op, hl, t, ub, δρb, lattice, F, λ) -> (λin, gω)

The vector-Jacobian product of the open-boundary node update [`open_node_collide`](@ref). Returns the
adjoint of the incoming distributions and the sensitivity with respect to the relaxation rates. The
sensitivities with respect to the prescribed velocity `ub` and density `δρb` are not computed.
In simulations with open boundaries the body force `F` is zero (checked by `_check_adjoint` and `_parameters`).
"""
function open_collision_vjp end

enzyme_open_vjp(op, fl, t, ub, δρb, lat, F, λ) = throw(ArgumentError(
    "EnzymeVJP requires Enzyme to be loaded (using Enzyme)"))

@inline open_collision_vjp(::EnzymeVJP, op::AbstractCollision, fl::NTuple{Q,T}, t::UInt8,
                           ub::SVector{D,T}, δρb::T, lat::AbstractLattice{D,Q}, F::SVector{D,T},
                           λ::NTuple{Q,T}) where {D,Q,T} = enzyme_open_vjp(op, fl, t, ub, δρb, lat, F, λ)

# Place the sensitivity with respect to the shear relaxation rate in the order of `relaxation_rates`.
@inline _shear_sensitivity(::BGK, x) = (x,)
@inline _shear_sensitivity(::TRT, x) = (x, zero(x))

# Hand-written. The reconstructed distributions are `h_q = heq_q(δρ, v) + P_q(Π)`
# (`P_q(Π) = (9/2) w_q (c_q c_q - I/3) : Π`), and the non-equilibrium part `P_q(Π)` is symmetric under
# reversal of the direction, so for both BGK and TRT (with `F = 0`)
#
#     h′_q = heq_q(δρ, v) + (1 - ω) P_q(Π),      ω is the shear relaxation rate (ωp for TRT)
#
# `Π = Σ_q c_q c_q g_q`, `g_q = h_r - heq_r` (`r` is the opposite direction for incoming directions
# `c_q·n > 0`, and `q` itself otherwise). `δρ` and `v` follow from `S = Σ a_q h_q` (`a_q` is 1, 2, 0
# for `c_q·n` zero, negative, positive).
@inline function open_collision_vjp(::AnalyticVJP, op::Union{BGK{T},TRT{T}}, fl::NTuple{Q,T}, t::UInt8,
                                    ub::SVector{D,T}, δρb::T, lat::AbstractLattice{D,Q},
                                    F::SVector{D,T}, λ::NTuple{Q,T}) where {D,Q,T}
    c = velocities(lat)
    w = weights(lat, T)
    ω = shear_relaxation(op)
    n = SVector{D,T}(@inbounds c[node_normal(t)])
    cn = normal_components(c, node_normal(t))
    a = ntuple(q -> ifelse(cn[q] == 0, one(T), ifelse(cn[q] < 0, T(2), zero(T))), Val(Q))
    ## forward (same as open_boundary)
    S = tuplesum(ntuple(q -> a[q] * fl[q], Val(Q)))
    isvelocity = node_kind(t) == VELOCITY_BC
    nu = sdot(n, ub)
    δρ = isvelocity ? (S + nu) / (1 - nu) : δρb
    v = isvelocity ? ub : (δρb - S) / (1 + δρb) * n
    ρ = 1 + δρ
    vv = sdot(v, v)
    feq = equilibrium(δρ, v, lat)
    fneq = ntuple(q -> ifelse(cn[q] > 0, fl[opposite(q)] - feq[opposite(q)], fl[q] - feq[q]), Val(Q))
    Π = ntuple(d -> tuplesum(ntuple(q -> (fneq[q] * c[q][d]) * SVector{D,T}(c[q]), Val(Q))), Val(D))
    ## backpropagation. Π̄ = (1 - ω) Σ_q λ_q (9/2) w_q (c_q c_q - I/3)
    Π̄ = ntuple(Val(D)) do d
        @inline
        tuplesum(ntuple(Val(Q)) do q
            @inline
            cq = SVector{D,T}(c[q])
            e = SVector{D,T}(ntuple(b -> b == d ? one(T) : zero(T), Val(D)))
            ((1 - ω) * λ[q] * w[q] * T(9) / 2) * (cq[d] * cq - e / 3)
        end)
    end
    ## ḡ_q = c_q·Π̄·c_q. It is symmetric under reversal of the direction, so h_r and heq_r receive a_r ḡ_r
    ḡ = ntuple(q -> sum(ntuple(d -> c[q][d] * sdot(c[q], Π̄[d]), Val(D))), Val(Q))
    ēq = ntuple(q -> λ[q] - a[q] * ḡ[q], Val(Q))
    δρ̄ = tuplesum(ntuple(Val(Q)) do q
        @inline
        cv = sdot(c[q], v)
        ēq[q] * w[q] * (1 + 3 * cv + T(9) / 2 * cv * cv - T(3) / 2 * vv)
    end)
    v̄ = tuplesum(ntuple(Val(Q)) do q
        @inline
        cq = SVector{D,T}(c[q])
        (ēq[q] * w[q] * ρ) * (3 * cq + 9 * sdot(cq, v) * cq - 3 * v)
    end)
    S̄ = isvelocity ? δρ̄ / (1 - nu) : -sdot(v̄, n) / (1 + δρb)
    λin = ntuple(q -> a[q] * (ḡ[q] + S̄), Val(Q))
    ω̄ = -tuplesum(ntuple(q -> λ[q] * stress_projection(Π, lat, q), Val(Q)))
    return λin, _shear_sensitivity(op, ω̄)
end

# ---------------------------------------------------------------------------------------
# One adjoint step: transpose of the collision (per node) and transpose of streaming
# ---------------------------------------------------------------------------------------

@inline function accumulate!(g, I, v::NTuple{N}) where {N}
    ntuple(k -> (@inbounds g[I, k] += v[k]; nothing), Val(N))
    return nothing
end

# Zero the components of `v` at a non-fluid node. Written with `ntuple` rather than `map`, which is not type
# stable for tuples longer than 32 (the weights of a `LearnedCumulant` in `relaxation_rates`).
@inline _masked(fluid::Bool, v::Tuple) = ntuple(k -> ifelse(fluid, @inbounds(v[k]), zero(@inbounds(v[k]))), Val(length(v)))

@inline accumulate_brinkman!(gα, ::AbstractCollision, I, v) = nothing
@inline accumulate_brinkman!(gα, ::Brinkman, I, v) = (@inbounds gα[I] += v; nothing)

"""
    adjoint_collide!(μ, gω, gF, gα, λ, f, flags, ρ, u, lattice, op, F, vjp, walls, I)

Transpose of the collision at node `I`. As in the forward step, gather the incoming distributions from
`f` (post-collision distributions), apply the collision VJP there to `λ[I, :]` and write the result to
`μ[I, :]`. The sensitivities with respect to the relaxation rates and the body force are accumulated
into `gω[I, :]` and `gF[I, :]`, and the sensitivity with respect to the inverse permeability into
`gα[I]` (if `op` is a `Brinkman`). Nothing is propagated at solid nodes (the forward step zeros the
output of solid nodes).

`walls` has the same type as in the forward kernel: `StaticWalls()` gives the branch-free form,
`OpenBoundaries()` the form that branches on the node kind (`open_collision_vjp` at open-boundary
nodes; the prescribed values are read from `ρ` and `u`).
"""
@inline function adjoint_collide!(μ, gω, gF, gα, λ, f, flags, ρ, u, lat::AbstractLattice{D,Q}, op, F,
                                  vjp, ::StaticWalls, I::CartesianIndex{D}) where {D,Q}
    fl = pull(f, flags, lat, I)
    λl = ntuple(q -> @inbounds(λ[I, q]), Val(Q))
    λin, dω, dF, dα = node_vjp(vjp, local_collision(op, I), fl, lat, node_force(F, I), λl)
    fluid = @inbounds(flags[I]) == FLUID
    store!(μ, I, _masked(fluid, λin))
    accumulate!(gω, I, _masked(fluid, dω))
    accumulate!(gF, I, _masked(fluid, Tuple(dF)))
    accumulate_brinkman!(gα, op, I, ifelse(fluid, dα, zero(dα)))
    return nothing
end

@inline function adjoint_collide!(μ, gω, gF, gα, λ, f::AbstractArray{T}, flags, ρ, u,
                                  lat::AbstractLattice{D,Q}, op, F, vjp, ::OpenBoundaries,
                                  I::CartesianIndex{D}) where {T,D,Q}
    t = @inbounds flags[I]
    λl = ntuple(q -> @inbounds(λ[I, q]), Val(Q))
    if t == FLUID
        λin, dω, dF, dα = node_vjp(vjp, local_collision(op, I), pull(f, flags, lat, I), lat, node_force(F, I), λl)
        store!(μ, I, λin)
        accumulate!(gω, I, dω)
        accumulate!(gF, I, Tuple(dF))
        accumulate_brinkman!(gα, op, I, dα)
    elseif t != SOLID
        ## α = 0 at open-boundary nodes, so use the unwrapped operator
        λin, dω = open_collision_vjp(vjp, base_collision(op), pull(f, flags, lat, I), t,
                                     node_velocity(u, I, T), @inbounds(ρ[I]) - 1, lat, node_force(F, I), λl)
        store!(μ, I, λin)
        accumulate!(gω, I, dω)
    else
        store!(μ, I, map(zero, λl))
    end
    return nothing
end

"""
    InterpolatedAdjoint(qw)

Wall treatment in the adjoint: interpolated bounce-back with the wall distances `qw` (same shape as
`sim.qw`). Open boundaries are handled too. Corresponds to the forward `InterpolatedWalls`.
"""
struct InterpolatedAdjoint{A}
    qw::A
end

# When passed to a kernel, convert the inner array to its device-side representation
Adapt.adapt_structure(to, w::InterpolatedAdjoint) = InterpolatedAdjoint(Adapt.adapt(to, w.qw))

@inline function adjoint_collide!(μ, gω, gF, gα, λ, f::AbstractArray{T}, flags, ρ, u,
                                  lat::AbstractLattice{D,Q}, op, F, vjp, walls::InterpolatedAdjoint,
                                  I::CartesianIndex{D}) where {T,D,Q}
    t = @inbounds flags[I]
    λl = ntuple(q -> @inbounds(λ[I, q]), Val(Q))
    if t == FLUID
        λin, dω, dF, dα = node_vjp(vjp, local_collision(op, I), pull_interpolated(f, flags, walls.qw, lat, I),
                                   lat, node_force(F, I), λl)
        store!(μ, I, λin)
        accumulate!(gω, I, dω)
        accumulate!(gF, I, Tuple(dF))
        accumulate_brinkman!(gα, op, I, dα)
    elseif t != SOLID
        λin, dω = open_collision_vjp(vjp, base_collision(op), pull_interpolated(f, flags, walls.qw, lat, I), t,
                                     node_velocity(u, I, T), @inbounds(ρ[I]) - 1, lat, node_force(F, I), λl)
        store!(μ, I, λin)
        accumulate!(gω, I, dω)
    else
        store!(μ, I, map(zero, λl))
    end
    return nothing
end

"""
    adjoint_stream!(λ, μ, flags, lattice, I)

The part at node `I` of the transpose `λ = Pᵀ μ` of streaming (pull and halfway bounce-back).

The forward `pull` reads `f[J, q]` if the upstream node `J = I - c_q` of direction `q` is not solid,
and `f[I, q̄]` if it is. In the transpose, the side that was read receives the value of the side that
read it.

- `f[I, q]` is read by the downstream node `N = I + c_q` (if `I` is not solid) → `μ[N, q]`
- `f[I, q]` is read by the opposite direction `q̄` of the same node (if the upstream node `N = I + c_q` of `q̄` is solid) → `μ[I, q̄]`

Values are gathered per destination, so writes from different nodes do not overlap.
"""
@inline function adjoint_stream!(λ, μ, flags, lat::AbstractLattice{D,Q}, I::CartesianIndex{D}) where {D,Q}
    c = velocities(lat)
    sz = size(flags)
    open_here = @inbounds(flags[I]) != SOLID
    store!(λ, I, ntuple(Val(Q)) do q
        @inline
        N = upstream(I, -c[q], sz)
        @inbounds begin
            a = μ[N, q]
            b = μ[I, opposite(q)]
            ifelse(open_here, a, zero(a)) + ifelse(flags[N] == SOLID, b, zero(b))
        end
    end)
    return nothing
end

"""
    adjoint_stream_interpolated!(λ, μ, flags, qw, lattice, I)

The part at node `I` of the transpose `λ = Pᵀ μ` of interpolated bounce-back
([`pull_interpolated`](@ref)).

In the forward step `f[I, p]` is read in four ways (`p̄` is the opposite of `p`, `d` the wall distance):

1. by direction `p` of the downstream node `N = I + c_p` (if `I` is not solid; ordinary streaming)
2. by direction `p̄` of `I` itself (when the upstream node `N` of `p̄` is solid). The weight is `2d` if
   `d = qw[I, p̄]` is below 1/2 (1 if the far neighbour `I - c_p` is solid), and `1/2d` if it is 1/2 or more
3. by direction `p̄` of `N` (when the upstream node `I + 2c_p` of `p̄` at `N` is solid,
   `d = qw[N, p̄] < 1/2` and `I` is not solid). Seen from `N`, `I` is the far neighbour; the weight is `1 - 2d`
4. by direction `p` of `I` itself (when the upstream node `I - c_p` of `p` is solid and
   `d = qw[I, p] ≥ 1/2`). The weight is `(2d - 1)/2d`

Values are gathered at the side that was read, so writes from different nodes do not overlap. If all
of `qw` is 1/2 this equals [`adjoint_stream!`](@ref).
"""
@inline function adjoint_stream_interpolated!(λ, μ::AbstractArray{T}, flags, qw, lat::AbstractLattice{D,Q},
                                              I::CartesianIndex{D}) where {T,D,Q}
    c = velocities(lat)
    sz = size(flags)
    open_here = @inbounds(flags[I]) != SOLID
    store!(λ, I, ntuple(Val(Q)) do p
        @inline
        pb = opposite(p)
        N = upstream(I, -c[p], sz)       # I + c_p
        B = upstream(I, c[p], sz)        # I - c_p
        NN = upstream(N, -c[p], sz)      # I + 2c_p
        @inbounds begin
            ## 1. ordinary streaming
            a = ifelse(open_here, μ[N, p], zero(T))
            ## 2. interpolation in the opposite direction of this node
            solidN = flags[N] == SOLID
            d2 = qw[I, pb]
            w2 = ifelse(d2 < T(0.5), ifelse(flags[B] != SOLID, 2 * d2, one(T)), 1 / (2 * d2))
            a += ifelse(solidN, w2 * μ[I, pb], zero(T))
            ## 3. far neighbour in the interpolation of the downstream node
            d3 = qw[N, pb]
            use3 = open_here & !solidN & (flags[NN] == SOLID) & (d3 < T(0.5))
            a += ifelse(use3, (1 - 2 * d3) * μ[N, pb], zero(T))
            ## 4. interpolation in the same direction of this node
            d4 = qw[I, p]
            use4 = (flags[B] == SOLID) & (d4 >= T(0.5))
            a += ifelse(use4, (2 * d4 - 1) / (2 * d4) * μ[I, p], zero(T))
        end
        a
    end)
    return nothing
end

"""
    interpolation_derivative(f, flags, qw, lattice, I, q)

The derivative, with respect to the wall distance `d = qw[I, q]`, of the distribution of direction `q`
entering node `I` under interpolated bounce-back ([`pull_interpolated`](@ref)). Zero if the upstream
node of `q` is not solid. With `o` the opposite of `q`:

- `d < 1/2`: `2 (f[I, o] - f[I + c_q, o])` (0 if the far neighbour is solid)
- `d ≥ 1/2`: `(f[I, q] - f[I, o]) / 2d²`

The derivative is discontinuous at `d = 1/2` (the value is continuous).
"""
@inline function interpolation_derivative(f::AbstractArray{T}, flags, qw, lat::AbstractLattice{D,Q},
                                          I::CartesianIndex{D}, q::Int) where {T,D,Q}
    c = velocities(lat)
    sz = size(flags)
    J = upstream(I, c[q], sz)
    @inbounds begin
        flags[J] == SOLID || return zero(T)
        o = opposite(q)
        d = qw[I, q]
        if d < T(0.5)
            K = upstream(I, -c[q], sz)
            return flags[K] != SOLID ? 2 * (f[I, o] - f[K, o]) : zero(T)
        else
            return (f[I, q] - f[I, o]) / (2 * d * d)
        end
    end
end

# Add the part at node `I` of the sensitivity with respect to the wall distances, `(∂P/∂qw)ᵀ μ`, to `gq`.
# μ = 0 at solid nodes.
@inline function adjoint_wall_distance!(gq, μ, f, flags, qw, lat::AbstractLattice{D,Q},
                                        I::CartesianIndex{D}) where {D,Q}
    @inbounds flags[I] == SOLID && return nothing
    for q in 2:Q
        @inbounds gq[I, q] += μ[I, q] * interpolation_derivative(f, flags, qw, lat, I, q)
    end
    return nothing
end

@kernel inbounds = true function adjoint_stream_interpolated_kernel!(λ, @Const(μ), @Const(flags), @Const(qw), lat)
    I = @index(Global, Cartesian)
    adjoint_stream_interpolated!(λ, μ, flags, qw, lat, I)
end

@kernel inbounds = true function adjoint_wall_distance_kernel!(gq, @Const(μ), @Const(f), @Const(flags),
                                                               @Const(qw), lat)
    I = @index(Global, Cartesian)
    adjoint_wall_distance!(gq, μ, f, flags, qw, lat, I)
end

@kernel inbounds = true function adjoint_collide_kernel!(μ, gω, gF, gα, @Const(λ), @Const(f),
                                                         @Const(flags), @Const(ρ), @Const(u), lat, op,
                                                         F, vjp, walls)
    I = @index(Global, Cartesian)
    adjoint_collide!(μ, gω, gF, gα, λ, f, flags, ρ, u, lat, op, F, vjp, walls, I)
end

@kernel inbounds = true function adjoint_stream_kernel!(λ, @Const(μ), @Const(flags), lat)
    I = @index(Global, Cartesian)
    adjoint_stream!(λ, μ, flags, lat, I)
end

# Derivatives generated by Enzyme cannot be called from inside a kernel of the CPU backend (PoCL)
# (compiling the kernel fails with InvalidIRError). The Enzyme version of the collision transpose runs
# in a host loop.
_in_kernel(::AnalyticVJP) = true
_in_kernel(::AbstractVJP) = false

# Split along the last axis and distribute over threads. Each write touches only the components of node
# `I`, so threads do not overlap.
function _adjoint_collide_host!(μ::Array{T}, gω::Array{T}, gF::Array{T}, gα::Array{T}, λ::Array{T},
                                f::Array{T}, flags::Array{UInt8,D}, ρ::Array{T}, u::Array{T},
                                lat::AbstractLattice{D}, op, F, vjp, walls) where {T,D}
    Threads.@threads for k in axes(flags, D)
        for I in CartesianIndices(ntuple(d -> d == D ? (k:k) : axes(flags, d), Val(D)))
            adjoint_collide!(μ, gω, gF, gα, λ, f, flags, ρ, u, lat, op, F, vjp, walls, I)
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# Objectives
# ---------------------------------------------------------------------------------------

"""
    AbstractObjective

A scalar objective determined by the state (the post-collision distributions). [`KineticEnergy`](@ref),
[`FlowRate`](@ref), [`BrinkmanDissipation`](@ref), [`BrinkmanForce`](@ref), [`LinearObjective`](@ref),
[`InterpolatedWallForce`](@ref), [`VelocityMisfit`](@ref) (the force on a wall is
[`wall_force_objective`](@ref), the mean pressure [`pressure_objective`](@ref)).

To add an objective that is a sum over nodes, define, for the node distributions `hl` (post-collision,
with the weights subtracted),

    node_objective(obj, hl, lattice, F)            # contribution of the node
    node_objective_gradient(obj, hl, lattice, F)   # the pair (∂/∂hl, ∂/∂F)

and give it a field `region`. The sum runs over plain fluid nodes only (solid nodes and open-boundary
nodes are not counted). To use it in simulations with porosity (`brinkman`) as well, also define
`node_value(obj, hl, lattice, F, node)`, which takes the node operator `BrinkmanNode`, and
`node_gradient` (the triple `(∂/∂hl, ∂/∂F, ∂/∂α)`), and set `supports_brinkman(obj) = true` (the
velocity is computed differently at porous nodes).
"""
abstract type AbstractObjective end

"""
    KineticEnergy(; region = nothing)

The kinetic energy `Σ ρ |u|² / 2`. `region` selects the nodes to sum over: a `Bool` array or a function
of the indices (all fluid nodes when omitted). Solid nodes are not counted.
"""
struct KineticEnergy{R} <: AbstractObjective
    region::R
end
KineticEnergy(; region = nothing) = KineticEnergy(region)

"""
    FlowRate(direction; region = nothing)

The mass flow rate along axis `direction`, `Σ ρ u_d` (a sum over nodes). `region` is as in
[`KineticEnergy`](@ref). Selecting one cross-section gives the flow rate through that section; the
whole domain gives the flow rate times the number of nodes in the flow direction.
"""
struct FlowRate{R} <: AbstractObjective
    direction::Int
    region::R
end
FlowRate(direction::Integer; region = nothing) = FlowRate(Int(direction), region)

"""
    BrinkmanDissipation(; region = nothing)

The dissipation by the porous drag, `Σ α ρ |u|²` (minus the work done per unit time by the drag
`-α ρ u`). `region` is as in [`KineticEnergy`](@ref). An objective that depends explicitly on the
inverse permeability `α`; zero in simulations without porosity (`brinkman`).
"""
struct BrinkmanDissipation{R} <: AbstractObjective
    region::R
end
BrinkmanDissipation(; region = nothing) = BrinkmanDissipation(region)

"""
    BrinkmanForce(direction; region = nothing)

The `direction` component of the force exerted by the fluid on a porous body, `Σ α ρ u_d` (the sum of
the reactions to the drag `-α ρ u`). The drag on a body represented as a porous medium (`brinkman`),
the counterpart of the momentum exchange ([`wall_force`](@ref)) for a body with sharp walls. `region`
is as in [`KineticEnergy`](@ref) (selecting a region that contains the porous nodes of one body and of no
other body gives the force on that body). Zero in simulations without porosity.
"""
struct BrinkmanForce{R} <: AbstractObjective
    direction::Int
    region::R
end
BrinkmanForce(direction::Integer; region = nothing) = BrinkmanForce(Int(direction), region)

"""
    LinearObjective(weights)

A linear function of the distributions, `Σ weights[I, q] h[I, q]` (a sum over fluid nodes). `weights`
is an array of size `(dims..., Q)`. The weights at solid nodes are not used (the distributions of solid
nodes do not enter the simulation).
"""
struct LinearObjective{A<:AbstractArray} <: AbstractObjective
    weights::A
end

"""
    VelocityMisfit(target; region = nothing)
    VelocityMisfit(targets, times; region = nothing)

The squared error against an observed velocity field `target`, `(1/2) Σ |u - target|²` (a sum over
fluid nodes). `target` is an array of size `(dims..., D)`, as returned by [`velocity`](@ref). `region`
is as in [`KineticEnergy`](@ref) and is used to select only the observed nodes. As in
[`velocity`](@ref), the velocity is computed from the post-collision distributions as
`ρu = Σ h c - F/2`.

An objective for identifying the parameters of the collision operator (viscosity, Smagorinsky
constant, ...) from observations (issue #53). `adjoint_gradient(sim, VelocityMisfit(u_obs), nsteps)`
returns the gradient when the velocity after `nsteps` steps is compared with the observation. With `brinkman` (porous nodes, or a uniform linear drag such as the friction of the forced
Kolmogorov flow) the velocity is corrected as in [`velocity`](@ref), and the gradient includes the explicit
dependence on the inverse permeability.

The second form takes observations at several times: `targets[k]` is the velocity field after
`times[k]` steps, and `J = Σ_k (1/2) Σ |u(times[k]) - targets[k]|²`. `times` are distinct non-negative
integers (0 is the initial state) and must be at most the `nsteps` of [`adjoint_gradient`](@ref) and
[`forward_objective`](@ref). The times are held by the objective, so it cannot be combined with
`time = :mean` (leave `time` at its default `:final`). Not available for [`objective_value`](@ref) and
[`steady_adjoint`](@ref).
"""
struct VelocityMisfit{A<:AbstractArray,R,S<:Union{Nothing,Vector{Int}}} <: AbstractObjective
    target::A
    region::R
    ## For observations at several times, `target` is a vector of velocity fields and `times` their
    ## times (nothing for a single observation)
    times::S
end
VelocityMisfit(target::AbstractArray, region) = VelocityMisfit(target, region, nothing)
VelocityMisfit(target::AbstractArray; region = nothing) = VelocityMisfit(target, region, nothing)
function VelocityMisfit(targets::AbstractVector{<:AbstractArray}, times::AbstractVector{<:Integer};
                        region = nothing)
    length(targets) == length(times) || throw(ArgumentError(
        "the number of targets $(length(targets)) does not match the number of times $(length(times))"))
    isempty(times) && throw(ArgumentError("times is empty"))
    all(>=(0), times) || throw(ArgumentError("times must be non-negative integers: $times"))
    allunique(times) || throw(ArgumentError("times contains duplicates: $times"))
    return VelocityMisfit(collect(targets), region, Vector{Int}(times))
end

# Observation at a single time, and observations at several times.
const SingleVelocityMisfit = VelocityMisfit{<:AbstractArray,<:Any,Nothing}
const VelocityMisfitSeries = VelocityMisfit{<:AbstractVector{<:AbstractArray},<:Any,Vector{Int}}

"""
    wall_force_objective(sim, body, direction; wall_distance = sim.qw)

An objective for the `direction` component of the force on the body `body` ([`wall_force`](@ref)).

With halfway bounce-back it is a [`LinearObjective`](@ref): the post-collision distributions heading
to the wall come straight back, so the force is the linear function `Σ 2 c_o h[I, o]` of the
distributions (a sum over the links pointing into the body).

In simulations with interpolated bounce-back (`shape`) it is an [`InterpolatedWallForce`](@ref): the
returning distributions are interpolated with the wall distances `qw`, so the force is linear in the
distributions but its coefficients depend on `qw`. Passing an array in place of `qw` as
`wall_distance` gives the force at those distances (pass the same `wall_distance` as to the adjoint).
"""
function wall_force_objective end

"""
    InterpolatedWallForce

An objective for one component of the force on a body ([`wall_force`](@ref)) in a simulation with
interpolated bounce-back. Built by [`wall_force_objective`](@ref). The fields are the direction
`direction`, the solid nodes of the body `body` (a `Bool` array) and the wall distances `qw`.

Besides the gradient with respect to the distributions, the explicit gradient with respect to `qw`
(through the interpolation coefficients of the returning distributions) is added to the
`wall_distance_field` of the adjoint.
"""
struct InterpolatedWallForce{M<:AbstractArray{Bool},A<:AbstractArray} <: AbstractObjective
    direction::Int
    body::M
    qw::A
end
function wall_force_objective(sim::Simulation{D,Q,T}, body, direction::Integer;
                              wall_distance = nothing) where {D,Q,T}
    _check_adjoint(sim)
    1 <= direction <= D || throw(ArgumentError("direction must be between 1 and $D"))
    flags = sim.flags
    if body isa AbstractArray
        size(body) == size(flags) ||
            throw(ArgumentError("the size of body $(size(body)) does not match the domain $(size(flags))"))
    end
    if !isempty(sim.qw)
        mask = Bool[flags[I] == SOLID && Bool(_at(body, I)) for I in CartesianIndices(flags)]
        return InterpolatedWallForce(Int(direction), mask, _wall_distance_array(sim, wall_distance))
    end
    wall_distance === nothing ||
        throw(ArgumentError("wall_distance is only available in simulations with interpolated bounce-back (shape)"))
    c = velocities(sim.lattice)
    sz = size(flags)
    weights = zeros(T, sz..., Q)
    for I in CartesianIndices(flags)
        flags[I] == FLUID || continue
        for q in 2:Q
            J = upstream(I, c[q], sz)
            (flags[J] == SOLID && _at(body, J)) || continue
            o = opposite(q)
            weights[I, o] += 2 * c[o][direction]
        end
    end
    return LinearObjective(weights)
end

"""
    pressure_objective(sim, region)

A [`LinearObjective`](@ref) for the mean pressure `(1/N) Σ (ρ - 1)/3` over the fluid nodes in `region`
(a `Bool` array or a function of the indices). The density is the sum of the distributions, so this is
linear in the distributions.

In a channel with a velocity inlet and a density (pressure) outlet, selecting the cross-section just
inside the inlet as `region` gives the pressure drop relative to the outlet pressure. Open-boundary
nodes themselves are not counted, so select the adjacent column.
"""
function pressure_objective(sim::Simulation{D,Q,T}, region) where {D,Q,T}
    _check_adjoint(sim)
    flags = sim.flags
    if region isa AbstractArray
        size(region) == size(flags) || throw(ArgumentError(
            "the size of region $(size(region)) does not match the domain $(size(flags))"))
    end
    nodes = [I for I in CartesianIndices(flags) if flags[I] == FLUID && _inregion(region, I)]
    isempty(nodes) && throw(ArgumentError("region contains no fluid nodes"))
    weights = zeros(T, size(flags)..., Q)
    for I in nodes, q in 1:Q
        weights[I, q] = 1 / (3 * length(nodes))
    end
    return LinearObjective(weights)
end

_inregion(::Nothing, I) = true
_inregion(region, I) = Bool(_at(region, I))

# Momentum `ρu = Σ h c - F/2` and density computed from the post-collision distributions (as in
# `macroscopic!` in kernels.jl).
@inline function node_objective(::KineticEnergy, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                                F::SVector{D,T}) where {D,Q,T}
    δρ, u = moments(fl, lat, -F)
    return (1 + δρ) * sdot(u, u) / 2
end

@inline function node_objective_gradient(::KineticEnergy, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                                         F::SVector{D,T}) where {D,Q,T}
    ## e = j·j / 2ρ, so ∂e/∂j = u and ∂e/∂ρ = -u·u/2. j depends on F with coefficient -1/2
    c = velocities(lat)
    _, u = moments(fl, lat, -F)
    uu = sdot(u, u)
    return ntuple(q -> sdot(c[q], u) - uu / 2, Val(Q)), -u / 2
end

@inline function node_objective(obj::FlowRate, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                                F::SVector{D,T}) where {D,Q,T}
    δρ, u = moments(fl, lat, -F)
    return (1 + δρ) * u[obj.direction]
end

@inline function node_objective_gradient(obj::FlowRate, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                                         F::SVector{D,T}) where {D,Q,T}
    c = velocities(lat)
    d = obj.direction
    return ntuple(q -> T(c[q][d]), Val(Q)), SVector{D,T}(ntuple(a -> a == d ? -T(1) / 2 : zero(T), Val(D)))
end

# The dissipation is zero at nodes without porosity.
@inline node_objective(::BrinkmanDissipation, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                       F::SVector{D,T}) where {D,Q,T} = zero(T)
@inline node_objective_gradient(::BrinkmanDissipation, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                                F::SVector{D,T}) where {D,Q,T} = map(zero, fl), zero(F)

"""
    node_value(obj, hl, lattice, F, node)
    node_gradient(obj, hl, lattice, F, node) -> (∂/∂hl, ∂/∂F, ∂/∂α)

The node contribution of an objective and its gradient for the node operator `node` (the value of
`local_collision(op, I)`). Unless the node is porous ([`BrinkmanNode`](@ref)), these are
`node_objective` and `node_objective_gradient` themselves.

At a porous node the momentum computed from the post-collision distributions, `m* - F/2`, is
`(1 - α/2) ρu` (porosity.jl), so the velocity is multiplied by `s = 1/(1 - α/2)`. An objective of
degree `k` in the velocity is multiplied by `s^k`.
"""
@inline node_value(obj::AbstractObjective, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q}, F::SVector{D,T},
                   ::AbstractCollision) where {D,Q,T} = node_objective(obj, fl, lat, F)

@inline function node_gradient(obj::AbstractObjective, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                               F::SVector{D,T}, ::AbstractCollision) where {D,Q,T}
    df, dF = node_objective_gradient(obj, fl, lat, F)
    return df, dF, zero(T)
end

# Degree in the velocity.
velocity_degree(::KineticEnergy) = 2
velocity_degree(::FlowRate) = 1

@inline function node_value(obj::Union{KineticEnergy,FlowRate}, fl::NTuple{Q,T},
                            lat::AbstractLattice{D,Q}, F::SVector{D,T},
                            b::BrinkmanNode{C,T}) where {C,D,Q,T}
    return brinkman_velocity_factor(b.α)^velocity_degree(obj) * node_objective(obj, fl, lat, F)
end

@inline function node_gradient(obj::Union{KineticEnergy,FlowRate}, fl::NTuple{Q,T},
                               lat::AbstractLattice{D,Q}, F::SVector{D,T},
                               b::BrinkmanNode{C,T}) where {C,D,Q,T}
    k = velocity_degree(obj)
    s = brinkman_velocity_factor(b.α)
    sk = s^k
    df, dF = node_objective_gradient(obj, fl, lat, F)
    ## ds/dα = s²/2
    return map(x -> sk * x, df), sk * dF, (k * sk * s / 2) * node_objective(obj, fl, lat, F)
end

# α ρ |u|² = 2 α s² e₀ (e₀ is the kinetic energy before the correction)
@inline function node_value(::BrinkmanDissipation, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                            F::SVector{D,T}, b::BrinkmanNode{C,T}) where {C,D,Q,T}
    s = brinkman_velocity_factor(b.α)
    return (2 * b.α * s * s) * node_objective(KineticEnergy(), fl, lat, F)
end

@inline function node_gradient(::BrinkmanDissipation, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                               F::SVector{D,T}, b::BrinkmanNode{C,T}) where {C,D,Q,T}
    s = brinkman_velocity_factor(b.α)
    a = 2 * b.α * s * s
    df, dF = node_objective_gradient(KineticEnergy(), fl, lat, F)
    ## d(2 α s²)/dα = 2 s² + 2 α s³
    return map(x -> a * x, df), a * dF,
           (2 * s * s + 2 * b.α * s * s * s) * node_objective(KineticEnergy(), fl, lat, F)
end

# The force on the body is zero at nodes without porosity.
@inline node_objective(::BrinkmanForce, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                       F::SVector{D,T}) where {D,Q,T} = zero(T)
@inline node_objective_gradient(::BrinkmanForce, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                                F::SVector{D,T}) where {D,Q,T} = map(zero, fl), zero(F)

# α ρ u_d = α s j_d (j = Σ c h - F/2 is the momentum before the correction, s = 1/(1 - α/2))
@inline function node_value(obj::BrinkmanForce, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                            F::SVector{D,T}, b::BrinkmanNode{C,T}) where {C,D,Q,T}
    s = brinkman_velocity_factor(b.α)
    return (b.α * s) * node_objective(FlowRate(obj.direction), fl, lat, F)
end

@inline function node_gradient(obj::BrinkmanForce, fl::NTuple{Q,T}, lat::AbstractLattice{D,Q},
                               F::SVector{D,T}, b::BrinkmanNode{C,T}) where {C,D,Q,T}
    s = brinkman_velocity_factor(b.α)
    a = b.α * s
    flow = FlowRate(obj.direction)
    df, dF = node_objective_gradient(flow, fl, lat, F)
    ## d(α s)/dα = s + α s²/2 = s²
    return map(x -> a * x, df), a * dF, s * s * node_objective(flow, fl, lat, F)
end

"""
    supports_brinkman(obj)

Whether the objective `obj` can be used in simulations with porosity (`brinkman`).
"""
supports_brinkman(::AbstractObjective) = false
supports_brinkman(::Union{KineticEnergy,FlowRate,BrinkmanDissipation,BrinkmanForce,LinearObjective,VelocityMisfit}) = true

# Value of the objective. The sum is taken in double precision.
function _objective(obj::AbstractObjective, f::Array{T}, flags::Array{UInt8,D},
                    lat::AbstractLattice{D,Q}, F, op) where {T,D,Q}
    J = 0.0
    for I in CartesianIndices(flags)
        (flags[I] == FLUID && _inregion(obj.region, I)) || continue
        fl = ntuple(q -> @inbounds(f[I, q]), Val(Q))
        J += Float64(node_value(obj, fl, lat, node_force(F, I), local_collision(op, I)))
    end
    return J
end

function _objective(obj::LinearObjective, f::Array{T}, flags::Array{UInt8,D},
                    lat::AbstractLattice{D,Q}, F, op) where {T,D,Q}
    J = 0.0
    for q in 1:Q, I in CartesianIndices(flags)
        flags[I] == FLUID || continue
        J += Float64(obj.weights[I, q]) * Float64(f[I, q])
    end
    return J
end

# Add `a ∂J/∂f` to `g` and `a ∂J/∂α` (the explicit dependence on the inverse permeability) to `gα`, and
# return `a ∂J/∂F` (the explicit dependence on the body force).
function _add_objective_gradient!(g::Array{T}, gα::Array{T}, obj::AbstractObjective, f::Array{T},
                                  flags::Array{UInt8,D}, lat::AbstractLattice{D,Q}, F,
                                  op, a::Real) where {T,D,Q}
    dF = zero(SVector{D,Float64})
    for I in CartesianIndices(flags)
        (flags[I] == FLUID && _inregion(obj.region, I)) || continue
        fl = ntuple(q -> @inbounds(f[I, q]), Val(Q))
        df, dFI, dα = node_gradient(obj, fl, lat, node_force(F, I), local_collision(op, I))
        for q in 1:Q
            g[I, q] += T(a) * df[q]
        end
        accumulate_brinkman!(gα, op, I, T(a) * dα)
        dF += a * SVector{D,Float64}(dFI)
    end
    return dF
end

function _add_objective_gradient!(g::Array{T}, gα::Array{T}, obj::LinearObjective, f::Array{T},
                                  flags::Array{UInt8,D}, lat::AbstractLattice{D,Q}, F,
                                  op, a::Real) where {T,D,Q}
    for q in 1:Q, I in CartesianIndices(flags)
        flags[I] == FLUID || continue
        g[I, q] += T(a) * T(obj.weights[I, q])
    end
    return zero(SVector{D,Float64})
end

# Squared error against the observed velocity. The target differs from node to node, so the node
# function interface (`node_objective`) is not used.
# At a porous node (`BrinkmanNode`) the velocity is `s u₀` with `s = 1/(1 - α/2)` and `u₀ = (Σ c h - F/2)/ρ`,
# as returned by `velocity(sim)` (porosity.jl). Elsewhere `s = 1`.
@inline _misfit_velocity_factor(::AbstractCollision, ::Type{T}) where {T} = one(T)
@inline _misfit_velocity_factor(b::BrinkmanNode, ::Type{T}) where {T} = T(brinkman_velocity_factor(b.α))

function _objective(obj::SingleVelocityMisfit, f::Array{T}, flags::Array{UInt8,D}, lat::AbstractLattice{D,Q},
                    F, op) where {T,D,Q}
    J = 0.0
    for I in CartesianIndices(flags)
        (flags[I] == FLUID && _inregion(obj.region, I)) || continue
        fl = ntuple(q -> @inbounds(f[I, q]), Val(Q))
        _, u0 = moments(fl, lat, -node_force(F, I))
        s = _misfit_velocity_factor(local_collision(op, I), Float64)
        J += sum(d -> abs2(s * Float64(u0[d]) - Float64(obj.target[I, d])), 1:D) / 2
    end
    return J
end

function _add_objective_gradient!(g::Array{T}, gα::Array{T}, obj::SingleVelocityMisfit, f::Array{T},
                                  flags::Array{UInt8,D}, lat::AbstractLattice{D,Q}, F,
                                  op, a::Real) where {T,D,Q}
    ## e = |s u₀ - t|²/2, u₀ = j/ρ, j = Σ c h - F/2, ρ = 1 + Σ h, so (with r = s u₀ - t)
    ## ∂e/∂h_q = s r·(c_q - u₀)/ρ, ∂e/∂F = -s r/(2ρ), ∂e/∂α = r·u₀ ds/dα = r·u₀ s²/2
    c = velocities(lat)
    dF = zero(SVector{D,Float64})
    for I in CartesianIndices(flags)
        (flags[I] == FLUID && _inregion(obj.region, I)) || continue
        fl = ntuple(q -> @inbounds(f[I, q]), Val(Q))
        δρ, uT = moments(fl, lat, -node_force(F, I))
        s = _misfit_velocity_factor(local_collision(op, I), Float64)
        ## The residual is taken in double precision like the objective value (the observation is not
        ## rounded to the simulation precision before subtracting)
        u0 = SVector{D,Float64}(uT)
        r = s * u0 - SVector{D,Float64}(ntuple(d -> Float64(obj.target[I, d]), Val(D)))
        ρ = 1 + Float64(δρ)
        for q in 1:Q
            g[I, q] += T(a * s * sdot(r, SVector{D,Float64}(c[q]) - u0) / ρ)
        end
        accumulate_brinkman!(gα, op, I, T(a * sdot(r, u0) * s * s / 2))
        dF -= a * s * r / (2 * ρ)
    end
    return dF
end

_objective(obj::InterpolatedWallForce, f::Array{T}, flags::Array{UInt8,D}, lat::AbstractLattice{D,Q},
           F, op) where {T,D,Q} = _wall_force(f, flags, obj.qw, lat, obj.body)[obj.direction]

# Gradient, with respect to the distributions, of the force `Σ c_o (f[I, o] + fl_q)` (`fl_q` is the
# distribution returned by interpolated bounce-back).
function _add_objective_gradient!(g::Array{T}, gα::Array{T}, obj::InterpolatedWallForce, f::Array{T},
                                  flags::Array{UInt8,D}, lat::AbstractLattice{D,Q}, F,
                                  op, a::Real) where {T,D,Q}
    c = velocities(lat)
    sz = size(flags)
    qw = obj.qw
    for I in CartesianIndices(flags)
        flags[I] == FLUID || continue
        for q in 2:Q
            J = upstream(I, c[q], sz)
            (flags[J] == SOLID && obj.body[J]) || continue
            o = opposite(q)
            w = T(a) * T(c[o][obj.direction])
            d = qw[I, q]
            g[I, o] += w
            if d < T(0.5)
                K = upstream(I, -c[q], sz)
                if flags[K] != SOLID
                    g[I, o] += w * 2d
                    g[K, o] += w * (1 - 2d)
                else
                    g[I, o] += w
                end
            else
                g[I, o] += w / 2d
                g[I, q] += w * (2d - 1) / 2d
            end
        end
    end
    return zero(SVector{D,Float64})
end

# Add the explicit gradient of the objective with respect to the wall distances, `a ∂J/∂qw`, to `gq`.
# Most objectives do not depend on them.
_add_objective_wall_gradient!(gq, obj::AbstractObjective, f, flags, lat, a) = nothing

function _add_objective_wall_gradient!(gq::Array{T}, obj::InterpolatedWallForce, f::Array{T},
                                       flags::Array{UInt8,D}, lat::AbstractLattice{D,Q}, a::Real) where {T,D,Q}
    c = velocities(lat)
    sz = size(flags)
    for I in CartesianIndices(flags)
        flags[I] == FLUID || continue
        for q in 2:Q
            J = upstream(I, c[q], sz)
            (flags[J] == SOLID && obj.body[J]) || continue
            w = T(a) * T(c[opposite(q)][obj.direction])
            gq[I, q] += w * interpolation_derivative(f, flags, obj.qw, lat, I, q)
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# Forward computation (advanced with its own arrays, without modifying sim)
# ---------------------------------------------------------------------------------------

# Used by `topology_optimize!`, whose steady-state path is tested with uniform forces only
_check_uniform_force(sim::Simulation) = sim.force isa SVector || throw(ArgumentError(
    "topology_optimize! does not support a per-node force (force given as an array or a function); " *
    "build the Simulation with a uniform force"))

# The vector-Jacobian product of open boundaries is that of the node-local reconstruction of the default
_check_adjoint_outflow(sim::Simulation) = sim.outflow isa RegularizedOutflow || throw(ArgumentError(
    "the adjoint does not support outflow = $(nameof(typeof(sim.outflow)))(); only the default " *
    "RegularizedOutflow()"))

function _check_adjoint(sim::Simulation)
    sim.streaming isa TwoGrid ||
        throw(ArgumentError("the adjoint is only available with streaming = TwoGrid()"))
    sim.moving_walls && throw(ArgumentError("the adjoint does not support moving walls"))
    sim.openings === nothing || throw(ArgumentError("the adjoint does not support openings (openings)"))
    sim.wall_interpolation isa BouzidiInterpolation || throw(ArgumentError(
        "the adjoint does not support wall_interpolation = $(nameof(typeof(sim.wall_interpolation)))(); only the default BouzidiInterpolation()"))
    _check_adjoint_outflow(sim)
    sim.open_boundaries && sim.force isa NodeForce && throw(ArgumentError(
        "the adjoint does not support open boundaries (velocity_bc, density_bc) together with a per-node force " *
        "(force given as an array or a function)"))
    has_sponge(sim.collision) && throw(ArgumentError("the adjoint does not support sponge layers (sponge)"))
    _check_adjoint_collision(base_collision(sim.collision))
    _check_plain_storage(sim, "the adjoint")
    sim.f isa Array || throw(ArgumentError("the adjoint is only available on CPU Arrays (GPU is not supported)"))
    ## The objective of the current state would need the force of the last step, the forward steps the new one
    sim.force_pending && throw(ArgumentError(
        "the adjoint cannot start right after set_force!; advance the Simulation with step! first"))
    return nothing
end

# With turbulence models the relaxation rate depends on the distributions (Smagorinsky) or on the velocity
# of neighbouring nodes (WALE). Smagorinsky is closed within the node, so the collision VJP (Enzyme) can be
# used as it is (issue #53). WALE reads the velocity of neighbouring nodes, cannot be expressed by a VJP
# closed within the node, and is refused
_check_adjoint_collision(::AbstractCollision) = nothing
_check_adjoint_collision(::AbstractTurbulenceModel) =
    throw(ArgumentError("the adjoint does not support WALE (it reads the velocity of neighbouring nodes); Smagorinsky is supported"))
_check_adjoint_collision(sm::Smagorinsky) = _check_adjoint_collision(sm.op)

function _check_vjp(vjp::AbstractVJP, op::AbstractCollision)
    base = base_collision(op)
    vjp isa AnalyticVJP && !(base isa Union{BGK,TRT}) && throw(ArgumentError(
        "AnalyticVJP is only available for BGK and TRT; use EnzymeVJP() for $(nameof(typeof(base)))"))
    vjp isa EnzymeVJP && !_enzyme_loaded() && throw(ArgumentError(
        "EnzymeVJP requires Enzyme to be loaded (using Enzyme)"))
    return nothing
end

_check_objective(obj::AbstractObjective, sim::Simulation) = nothing
function _check_objective(obj::FlowRate, sim::Simulation{D}) where {D}
    1 <= obj.direction <= D || throw(ArgumentError("the direction of FlowRate must be between 1 and $D"))
    return nothing
end
function _check_objective(obj::BrinkmanForce, sim::Simulation{D}) where {D}
    1 <= obj.direction <= D || throw(ArgumentError("the direction of BrinkmanForce must be between 1 and $D"))
    return nothing
end
function _check_objective(obj::LinearObjective, sim::Simulation{D,Q}) where {D,Q}
    size(obj.weights) == (size(sim.flags)..., Q) || throw(ArgumentError(
        "the size of the LinearObjective weights $(size(obj.weights)) does not match (dims..., Q)"))
    return nothing
end
function _check_objective(obj::VelocityMisfit, sim::Simulation{D,Q}) where {D,Q}
    for target in (obj.times === nothing ? (obj.target,) : obj.target)
        size(target) == (size(sim.flags)..., D) || throw(ArgumentError(
            "the size of the VelocityMisfit target $(size(target)) does not match (dims..., D) = " *
            "$((size(sim.flags)..., D))"))
    end
    if obj.region isa AbstractArray
        size(obj.region) == size(sim.flags) || throw(ArgumentError(
            "the size of region $(size(obj.region)) does not match the domain $(size(sim.flags))"))
    end
    return nothing
end
function _check_objective(obj::InterpolatedWallForce, sim::Simulation{D,Q}) where {D,Q}
    isempty(sim.qw) && throw(ArgumentError(
        "InterpolatedWallForce is only available in simulations with interpolated bounce-back (shape)"))
    size(obj.qw) == size(sim.qw) && size(obj.body) == size(sim.flags) || throw(ArgumentError(
        "the size of the InterpolatedWallForce does not match the simulation"))
    1 <= obj.direction <= D || throw(ArgumentError("direction must be between 1 and $D"))
    return nothing
end

# Check that the wall distances used by the objective are those used by the flow computation.
_check_wall_distance(obj::AbstractObjective, qw) = nothing
_check_wall_distance(obj::InterpolatedWallForce, qw) = obj.qw == qw || throw(ArgumentError(
    "the wall distances of the objective differ from those used by the flow computation; pass the same " *
    "wall_distance to wall_force_objective"))

# Wall distances for interpolated bounce-back. A replacement must have the same shape as `sim.qw`, with
# values in (0, 1].
function _wall_distance_array(sim::Simulation{D,Q,T}, wall_distance) where {D,Q,T}
    wall_distance === nothing && return Array(sim.qw)
    isempty(sim.qw) && throw(ArgumentError("wall_distance is only available in simulations with interpolated bounce-back (shape)"))
    size(wall_distance) == size(sim.qw) || throw(ArgumentError(
        "the size of wall_distance $(size(wall_distance)) does not match (dims..., Q) = $(size(sim.qw))"))
    all(d -> isfinite(d) && 0 < d <= 1, wall_distance) || throw(ArgumentError(
        "wall_distance (the wall distances) must satisfy 0 < d ≤ 1"))
    return Array{T}(wall_distance)
end

# The velocity is computed differently at porous nodes, so only objectives that know this are accepted.
function _check_objective(obj::AbstractObjective, sim::Simulation, op::AbstractCollision)
    _check_objective(obj, sim)
    op isa Brinkman && !supports_brinkman(obj) && throw(ArgumentError(
        "the objective $(nameof(typeof(obj))) does not support simulations with porosity (brinkman)"))
    return nothing
end

# Copy of the distributions without the padding.
function _state(sim::Simulation{D,Q,T}) where {D,Q,T}
    f = Array{T}(undef, size(sim.flags)..., Q)
    R = CartesianIndices(f)
    copyto!(f, R, sim.f, R)
    return f
end

function _initial_state(sim::Simulation{D,Q,T}, initial) where {D,Q,T}
    initial === nothing && return _state(sim)
    size(initial) == (size(sim.flags)..., Q) || throw(ArgumentError(
        "the size of initial $(size(initial)) does not match (dims..., Q)"))
    return Array{T}(initial)
end

# Convert a replacement collision operator, body force and inverse permeability to the simulation
# precision. `collision` replaces the inner operator. The inverse permeability is taken from `brinkman`
# if given, otherwise from `sim`.
function _parameters(sim::Simulation{D,Q,T}, collision, force, brinkman) where {D,Q,T}
    has_sponge(collision) && throw(ArgumentError("the adjoint does not support sponge layers (sponge)"))
    base = base_collision(collision)
    _check_adjoint_collision(base)
    ## Check that the replacement collision operator fits the lattice, as at construction
    check_collision(base, sim.lattice)
    ## A uniform force (tuple or vector of length D) or a per-node force (an array of size `(dims..., D)`,
    ## or the `NodeForce` of `sim.force`); the per-node force is copied to the host
    F = _host_force(T, force isa NodeForce ? Array(force.F) : force, size(sim.flags))
    sim.open_boundaries && !(F isa SVector && iszero(F)) && throw(ArgumentError(
        "open boundaries (velocity_bc, density_bc) cannot be combined with a body force (force)"))
    op = with_precision(T, base)
    _check_working_precision(op)
    ## An inverse permeability passed in goes through the same checks as at construction (size, range,
    ## zero at open boundaries)
    α = brinkman !== nothing ? _brinkman_field(T, brinkman, sim.flags) :
        collision isa Brinkman && collision !== sim.collision ? _brinkman_field(T, Array(collision.α), sim.flags) :
        sim.collision isa Brinkman ? sim.collision.α : nothing
    ## Brinkman with Smagorinsky is allowed: the VJP of `BrinkmanNode` wraps the (Enzyme) VJP of the inner
    ## Smagorinsky collision. WALE was refused above by `_check_adjoint_collision`.
    return (α === nothing ? op : Brinkman(op, α)), F
end

# One step. The open-boundary kernel does not write solid nodes, so pass a zero-filled `fnew`.
function _forward_step!(fnew::Array{T}, f::Array{T}, sim::Simulation, op, F, qw = sim.qw) where {T}
    kernel! = stream_collide_kernel!(sim.backend)
    if !isempty(qw)
        stream_collide_interpolated_kernel!(sim.backend)(fnew, f, sim.flags, sim.ρ, sim.u, qw, sim.lattice,
                                                         op, F, RegularizedOutflow(); ndrange = size(sim.flags))
    elseif sim.open_boundaries
        kernel!(fnew, f, sim.flags, sim.ρ, sim.u, sim.lattice, op, F, OpenBoundaries();
                ndrange = size(sim.flags))
    else
        kernel!(fnew, f, sim.flags, sim.ρ, sim.u, sim.lattice, op, F, StaticWalls();
                ndrange = size(sim.flags))
    end
    KA.synchronize(sim.backend)
    return fnew
end

# Weight applied to the objective at time n (n = 0 is the current state and is not counted).
function _time_weight(time::Symbol, n::Int, nsteps::Int)
    if time === :final
        return n == nsteps ? 1.0 : 0.0
    elseif time === :mean
        nsteps >= 1 || throw(ArgumentError("time = :mean requires nsteps ≥ 1"))
        return n >= 1 ? 1 / nsteps : 0.0
    else
        throw(ArgumentError("time must be :final or :mean: $time"))
    end
end

# The weight applied to the objective at time n (0 ≤ n ≤ N), and the objective evaluated at that time.
_objective_at(obj::AbstractObjective, time::Symbol, n::Int, N::Int) = (_time_weight(time, n, N), obj)
function _objective_at(obj::VelocityMisfitSeries, time::Symbol, n::Int, N::Int)
    k = findfirst(==(n), obj.times)
    k === nothing && return (0.0, VelocityMisfit(first(obj.target), obj.region, nothing))
    return (1.0, VelocityMisfit(obj.target[k], obj.region, nothing))
end

# Check the combination of `time` and `nsteps`.
_check_times(obj::AbstractObjective, time::Symbol, N::Int) = (_time_weight(time, 0, N); nothing)
function _check_times(obj::VelocityMisfitSeries, time::Symbol, N::Int)
    time === :final || throw(ArgumentError(
        "a VelocityMisfit with several times holds its own times; do not give time (:$time)"))
    maximum(obj.times) <= N || throw(ArgumentError(
        "the observation time $(maximum(obj.times)) of the VelocityMisfit exceeds the number of steps $N"))
    return nothing
end

# Whether the objective can be used in evaluations without times (current state, steady state).
_check_single_time(obj::AbstractObjective) = nothing
_check_single_time(obj::VelocityMisfitSeries) = throw(ArgumentError(
    "a VelocityMisfit with several times is only available with adjoint_gradient and forward_objective"))

"""
    objective_value(sim, objective)

The value of the objective in the current state.
"""
function objective_value(sim::Simulation, obj::AbstractObjective)
    _check_adjoint(sim)
    _check_objective(obj, sim, sim.collision)
    _check_single_time(obj)
    _check_wall_distance(obj, Array(sim.qw))
    return _objective(obj, _state(sim), sim.flags, sim.lattice, sim.force, sim.collision)
end

"""
    forward_objective(sim, objective, nsteps; time = :final, initial = current state,
                      collision = sim.collision, force = sim.force, brinkman = inverse permeability of sim,
                      wall_distance = sim.qw)

The value of the objective after advancing `nsteps` steps. `sim` is not modified (the steps are
advanced with its own arrays).

It can be evaluated with replacements for `initial` (post-collision distributions of size
`(dims..., Q)`), `collision`, `force`, `brinkman` (the per-node inverse permeability, in the same form
as the `brinkman` of `Simulation`) and `wall_distance` (the wall distances of interpolated
bounce-back: same shape as `sim.qw`, values `0 < d ≤ 1`; the placement of solid nodes does not
change), so it is used to check the gradient of [`adjoint_gradient`](@ref) by finite differences
([`gradient_check`](@ref)). `time` is as in [`adjoint_gradient`](@ref).
"""
function forward_objective(sim::Simulation, obj::AbstractObjective, nsteps::Integer;
                           time::Symbol = :final, initial = nothing,
                           collision::AbstractCollision = sim.collision, force = sim.force,
                           brinkman = nothing, wall_distance = nothing)
    _check_adjoint(sim)
    nsteps >= 0 || throw(ArgumentError("the number of steps must be non-negative: $nsteps"))
    op, F = _parameters(sim, collision, force, brinkman)
    _check_objective(obj, sim, op)
    qw = _wall_distance_array(sim, wall_distance)
    _check_wall_distance(obj, qw)
    _check_times(obj, time, Int(nsteps))
    return _forward_objective(sim, obj, Int(nsteps), time, _initial_state(sim, initial), op, F, qw)
end

function _forward_objective(sim::Simulation, obj, nsteps::Int, time::Symbol, f::Array, op, F, qw)
    fnew = zero(f)
    a0, o0 = _objective_at(obj, time, 0, nsteps)
    J = a0 * _objective(o0, f, sim.flags, sim.lattice, F, op)
    for n in 1:nsteps
        _forward_step!(fnew, f, sim, op, F, qw)
        f, fnew = fnew, f
        a, o = _objective_at(obj, time, n, nsteps)
        a == 0 || (J += a * _objective(o, f, sim.flags, sim.lattice, F, op))
    end
    return J
end

# ---------------------------------------------------------------------------------------
# Adjoint sweep
# ---------------------------------------------------------------------------------------

"""
    AdjointWorkspace(sim; collision = sim.collision, force = sim.force, brinkman = inverse permeability of sim,
                     wall_distance = sim.qw, vjp = default_vjp(collision))

Work arrays of the adjoint sweep.

- `λ`: the adjoint variable (`(dims..., Q)`)
- `relaxation_field`: the accumulated per-node sensitivity with respect to the relaxation rates (`(dims..., number of relaxation rates)`)
- `force_field`: the accumulated per-node sensitivity with respect to the body force (`(dims..., D)`)
- `brinkman_field`: the accumulated per-node sensitivity with respect to the inverse permeability (dims; length 0 in simulations without porosity)
- `wall_distance_field`: the accumulated sensitivity with respect to the per-link wall distances `qw[I, q]` (`(dims..., Q)`;
  length 0 in simulations without interpolated bounce-back)

[`adjoint_step!`](@ref) advances it backwards one step at a time.
"""
mutable struct AdjointWorkspace{T,D,L<:AbstractLattice{D},C<:AbstractCollision,V<:AbstractVJP,B,W,
                                A<:Array{T},FF<:Union{SVector{D,T},NodeForce{D,T}}}
    const lattice::L
    const collision::C
    ## uniform force (`SVector`) or per-node force (`NodeForce` holding a host `Array`)
    const force::FF
    const vjp::V
    const backend::B
    ## same wall treatment as the forward kernel (`StaticWalls()`, `OpenBoundaries()`, `InterpolatedAdjoint`)
    const walls::W
    const flags::Array{UInt8,D}
    ## density and velocity prescribed at open-boundary nodes (`sim.ρ`, `sim.u`)
    const ρ::Array{T,D}
    const u::A
    λ::A
    ## destination of the streaming transpose; swapped with `λ` every step
    λnext::A
    ## the result of applying the collision transpose
    const μ::A
    const relaxation_field::A
    const force_field::A
    const brinkman_field::Array{T,D}
    ## wall distances of interpolated bounce-back and the sensitivity with respect to them (length 0 when unused)
    const qw::A
    const wall_distance_field::A
end

function AdjointWorkspace(sim::Simulation{D,Q,T}; collision::AbstractCollision = sim.collision,
                          force = sim.force, brinkman = nothing, wall_distance = nothing,
                          vjp::AbstractVJP = default_vjp(collision)) where {D,Q,T}
    _check_adjoint(sim)
    op, F = _parameters(sim, collision, force, brinkman)
    _check_vjp(vjp, op)
    sz = size(sim.flags)
    P = length(relaxation_rates(op))
    qw = _wall_distance_array(sim, wall_distance)
    walls = !isempty(qw) ? InterpolatedAdjoint(qw) : sim.open_boundaries ? OpenBoundaries() : StaticWalls()
    gα = zeros(T, op isa Brinkman ? sz : ntuple(_ -> 0, Val(D)))
    return AdjointWorkspace(sim.lattice, op, F, vjp, sim.backend, walls, sim.flags, sim.ρ, sim.u,
                            zeros(T, sz..., Q), zeros(T, sz..., Q), zeros(T, sz..., Q),
                            zeros(T, sz..., P), zeros(T, sz..., D), gα, qw, zeros(T, size(qw)))
end

# Collision transpose: apply it to `ws.λ`, write to `ws.μ`, and accumulate the parameter sensitivities.
function _adjoint_collide!(ws::AdjointWorkspace{T}, f::Array{T}) where {T}
    if _in_kernel(ws.vjp)
        adjoint_collide_kernel!(ws.backend)(ws.μ, ws.relaxation_field, ws.force_field,
                                            ws.brinkman_field, ws.λ, f, ws.flags, ws.ρ, ws.u,
                                            ws.lattice, ws.collision, ws.force, ws.vjp, ws.walls;
                                            ndrange = size(ws.flags))
        KA.synchronize(ws.backend)
    else
        _adjoint_collide_host!(ws.μ, ws.relaxation_field, ws.force_field, ws.brinkman_field, ws.λ, f,
                               ws.flags, ws.ρ, ws.u, ws.lattice, ws.collision, ws.force, ws.vjp,
                               ws.walls)
    end
    return nothing
end

"""
    adjoint_step!(ws, f)

Advance the adjoint one step backwards: `λ ← Pᵀ C'(P f)ᵀ λ`. `f` is the state that was the input of
that step in the forward direction (post-collision distributions, an `Array` of size at least
`(dims..., Q)`). The sensitivities `(∂C/∂θ)ᵀ λ` with respect to the relaxation rates, the body force
and the inverse permeability are accumulated into `ws.relaxation_field`, `ws.force_field` and
`ws.brinkman_field`. In simulations with interpolated bounce-back, the sensitivity with respect to
the wall distances, `(∂P/∂qw)ᵀ C'ᵀ λ`, is accumulated into `ws.wall_distance_field`.

The contribution of the objective, `∂J/∂f`, is not included; the caller adds it to `ws.λ`.
"""
function adjoint_step!(ws::AdjointWorkspace{T}, f::Array{T}) where {T}
    all(size(f) .>= size(ws.λ)) ||
        throw(ArgumentError("the size of f $(size(f)) is smaller than the size of the adjoint variable $(size(ws.λ))"))
    _adjoint_collide!(ws, f)
    if ws.walls isa InterpolatedAdjoint
        _adjoint_wall_distance!(ws, f)
        adjoint_stream_interpolated_kernel!(ws.backend)(ws.λnext, ws.μ, ws.flags, ws.qw, ws.lattice;
                                                        ndrange = size(ws.flags))
    else
        adjoint_stream_kernel!(ws.backend)(ws.λnext, ws.μ, ws.flags, ws.lattice; ndrange = size(ws.flags))
    end
    KA.synchronize(ws.backend)
    ws.λ, ws.λnext = ws.λnext, ws.λ
    return ws
end

# Accumulate the sensitivity with respect to the wall distances (`ws.μ` after the collision transpose).
function _adjoint_wall_distance!(ws::AdjointWorkspace{T}, f::Array{T}) where {T}
    adjoint_wall_distance_kernel!(ws.backend)(ws.wall_distance_field, ws.μ, f, ws.flags, ws.qw, ws.lattice;
                                              ndrange = size(ws.flags))
    KA.synchronize(ws.backend)
    return nothing
end

_sum_components(A::Array{T}, ::Val{N}) where {T,N} =
    ntuple(k -> sum(Float64, selectdim(A, ndims(A), k); init = 0.0), Val(N))

# Return the sensitivities together. `dF` is the explicit dependence of the objective on the body force.
function _sensitivities(ws::AdjointWorkspace{T,D}, dF::SVector{D,Float64}) where {T,D}
    relaxation = _sum_components(ws.relaxation_field, Val(length(relaxation_rates(ws.collision))))
    force = SVector{D,Float64}(_sum_components(ws.force_field, Val(D))) + dF
    return (; force, force_field = ws.force_field, relaxation, relaxation_field = ws.relaxation_field,
            viscosity = Float64(viscosity_gradient(ws.collision, relaxation)),
            brinkman_field = ws.brinkman_field, wall_distance_field = ws.wall_distance_field)
end

"""
    adjoint_gradient(sim, objective, nsteps; time = :final, vjp = default_vjp(collision),
                     initial = current state, collision = sim.collision, force = sim.force,
                     brinkman = inverse permeability of sim, wall_distance = sim.qw, checkpoints = :all)

Compute, by the discrete adjoint, the objective `J` after advancing `nsteps` steps from the current
state of `sim`, and its gradient. `sim` is not modified.

With `time = :final`, `J = j(f^N)`; with `:mean`, `J = (1/N) Σ_{n=1}^N j(f^n)` (`j` is `objective`).

The return value is a `NamedTuple`:

- `value`: `J`
- `initial`: the gradient `∂J/∂f^0` with respect to the initial state (post-collision distributions `f^0`), of size `(dims..., Q)`
- `force`: the gradient with respect to a uniform body force `F` (`SVector{D}`). With a per-node force, the gradient with respect to
  a uniform increment added to every node
- `force_field`: the gradient when the body force is varied per node (`(dims..., D)`). The explicit
  dependence of the objective on the body force (the `F/2` in the definition of the velocity) is not included
- `relaxation`: the gradient with respect to the relaxation rates (in the order of [`relaxation_rates`](@ref); for `Smagorinsky` the last entry is the gradient with respect to the model constant `C`)
- `relaxation_field`: the gradient when the relaxation rates are varied per node (`(dims..., number of relaxation rates)`)
- `viscosity`: the gradient with respect to the kinematic viscosity `ν` ([`viscosity_gradient`](@ref)). The gradient with respect
  to the `TRT` `Λ` is obtained from `relaxation` with [`magic_parameter_gradient`](@ref), and that with respect to the
  `Smagorinsky` `C` with [`smagorinsky_gradient`](@ref)
- `brinkman_field`: the gradient with respect to the per-node inverse permeability `α` (dims). Includes the explicit
  dependence of the objective on `α`. An array of length 0 in simulations without porosity (`brinkman`)
- `wall_distance_field`: the gradient with respect to the per-link wall distances `qw[I, q]` of interpolated bounce-back
  (`shape`) (`(dims..., Q)`). It is for moving only the distances with the placement of the solid nodes fixed, and
  includes the explicit dependence of the objective on `qw` ([`InterpolatedWallForce`](@ref)). An array of length 0
  in simulations without interpolated bounce-back
- `checkpointing`: a record of how states were stored: `schedule` (the normalized `checkpoints` below), `stored_states`
  (the number of state arrays held at the same time, including the initial state), `state_bytes` (bytes of one state
  array), `stored_bytes` (the sum of `Base.summarysize` of the state arrays held), `forward_steps` (the number of
  forward steps, including recomputation) and `recomputed_steps` (how many of them were recomputed)

The gradients with respect to the parameters are those with the initial state `f^0` held fixed (the
construction of a `Simulation` changes `f^0` according to the body force and the relaxation rates, but
that part is not included).

Simulations with open boundaries (`velocity_bc`, `density_bc`) are handled too. The gradients with
respect to the prescribed velocity and density are not computed. The adjoint does not
support a body force together with open boundaries, so there `force` and `force_field` are hypothetical sensitivities ("if a force were
added at the fluid nodes that are not open-boundary nodes"); what can be checked by finite differences
is `relaxation` and `brinkman_field` of a simulation without a body force.

`Smagorinsky` can also be used as the collision operator (the default `vjp` is `EnzymeVJP()`, which
needs `using Enzyme`). `WALE` cannot.

Going backwards needs the forward states `f^0 … f^N`. `checkpoints` chooses how they are held
([`checkpoint_schedule`](@ref)).

| `checkpoints` | states held at the same time | forward steps |
|---|---|---|
| `:all` (default) | `N + 1` | `N` |
| integer `k` | about `⌈N/k⌉ + k` | `2N - ⌈N/k⌉` |
| `:auto` | about `2√N` with `k = round(√N)` | about `2N - √N` |
| [`BinomialCheckpoints`](@ref)`(s)` | at most `s + 2` | about `t N` for the smallest `t` with `β(s, t) ≥ N` |

One state array is `number of nodes × Q × sizeof(T)` bytes. The forward steps are deterministic, so
every storage choice gives results that match bit for bit. `k ≥ N` uses the same memory as storing
everything and only adds recomputation, so it is pointless.
"""
function adjoint_gradient(sim::Simulation{D,Q,T}, obj::AbstractObjective, nsteps::Integer;
                          time::Symbol = :final, initial = nothing,
                          collision::AbstractCollision = sim.collision, force = sim.force,
                          brinkman = nothing, wall_distance = nothing,
                          vjp::AbstractVJP = default_vjp(collision), checkpoints = :all) where {D,Q,T}
    nsteps >= 0 || throw(ArgumentError("the number of steps must be non-negative: $nsteps"))
    N = Int(nsteps)
    schedule = checkpoint_schedule(checkpoints, N)
    ws = AdjointWorkspace(sim; vjp, collision, force, brinkman, wall_distance)
    _check_objective(obj, sim, ws.collision)
    _check_wall_distance(obj, ws.qw)
    _check_times(obj, time, N)
    return _adjoint_gradient(ws, sim, obj, N, time, _initial_state(sim, initial), schedule)
end

function _adjoint_gradient(ws::AdjointWorkspace{T,D}, sim::Simulation, obj, N::Int, time::Symbol,
                           f0::Array{T}, schedule = UniformCheckpoints(1)) where {T,D}
    lat, flags, op, F = ws.lattice, ws.flags, ws.collision, ws.force
    gα, gq = ws.brinkman_field, ws.wall_distance_field
    J = Ref(0.0)
    dF = Ref(zero(SVector{D,Float64}))
    step! = (fnew, f) -> _forward_step!(fnew, f, sim, op, F, ws.qw)
    ## forward: add the objective when a state is first produced (not for recomputed states)
    onforward = function (n, f)
        a, o = _objective_at(obj, time, n, N)
        a == 0 || (J[] += a * _objective(o, f, flags, lat, F, op))
        return nothing
    end
    ## reverse: λ^N = a_N ∂j/∂f(f^N), λ^n = Pᵀ C'ᵀ λ^{n+1} + a_n ∂j/∂f(f^n)
    onreverse = function (n, f)
        n < N && adjoint_step!(ws, f)
        a, o = _objective_at(obj, time, n, N)
        a == 0 && return nothing
        dF[] += _add_objective_gradient!(ws.λ, gα, o, f, flags, lat, F, op, a)
        _add_objective_wall_gradient!(gq, o, f, flags, lat, a)
        return nothing
    end
    tape = _reverse_sweep!(schedule, f0, N, step!, onforward, onreverse)
    ## size of one state array. `stored_states` is the number of states held at the same time (including
    ## the initial state). At the end, every array allocated by the tape is back in `pool`
    checkpointing = (; schedule, stored_states = tape.allocated + 1, state_bytes = sizeof(f0),
                     stored_bytes = Base.summarysize(tape.pool) + Base.summarysize(f0),
                     forward_steps = tape.steps, recomputed_steps = tape.steps - N)
    return (; value = J[], initial = ws.λ, _sensitivities(ws, dF[])..., checkpointing)
end

# Connected components of the fluid nodes. Fluid nodes connected by lattice-velocity links (periodic at
# the domain edges) get the same label; solid nodes get 0. Distributions move only along links and bounce
# back at solid nodes, so mass is conserved per component.
function _fluid_components(flags::Array{UInt8,D}, lat::AbstractLattice{D,Q}) where {D,Q}
    c = velocities(lat)
    sz = size(flags)
    labels = zeros(Int, sz)
    ncomponents = 0
    stack = CartesianIndex{D}[]
    for I0 in CartesianIndices(flags)
        (flags[I0] == FLUID && labels[I0] == 0) || continue
        ncomponents += 1
        labels[I0] = ncomponents
        push!(stack, I0)
        while !isempty(stack)
            I = pop!(stack)
            for q in 2:Q
                J = upstream(I, c[q], sz)
                if flags[J] == FLUID && labels[J] == 0
                    labels[J] = ncomponents
                    push!(stack, J)
                end
            end
        end
    end
    return labels, ncomponents
end

# Keep only the connected components that conserve mass. Components connected to a density boundary
# (`density_bc`) exchange mass through the boundary, so their label is set to 0 (the mean is not
# subtracted). For components connected only to velocity boundaries the density reference is undetermined
# (adding a uniform density still gives a steady state), and a uniform `λ` is not an eigenvector, so the
# mean subtraction cannot be used. Such configurations are refused.
function _closed_components(flags::Array{UInt8,D}, lat::AbstractLattice{D,Q}) where {D,Q}
    labels, ncomponents = _fluid_components(flags, lat)
    c = velocities(lat)
    sz = size(flags)
    isopen, haspressure = falses(ncomponents), falses(ncomponents)
    for I in CartesianIndices(flags)
        k = labels[I]
        k == 0 && continue
        for q in 2:Q
            t = flags[upstream(I, c[q], sz)]
            t == FLUID || t == SOLID || (isopen[k] = true)
            node_kind(t) == DENSITY_BC && (haspressure[k] = true)
        end
    end
    any(isopen .& .!haspressure) && throw(ArgumentError(
        "steady_adjoint cannot handle a fluid region connected only to velocity boundaries (velocity_bc)" *
        " (the density reference is undetermined); add a density boundary (density_bc)"))
    for I in CartesianIndices(flags)
        k = labels[I]
        k != 0 && isopen[k] && (labels[I] = 0)
    end
    return labels, ncomponents
end

# Subtract the mean per connected component of the fluid nodes.
function _remove_mean!(λ::Array{T}, labels::Array{Int,D}, ncomponents::Int) where {T,D}
    Q = size(λ, D + 1)
    s, n = zeros(ncomponents), zeros(Int, ncomponents)
    for q in 1:Q, I in CartesianIndices(labels)
        k = labels[I]
        k == 0 && continue
        s[k] += Float64(λ[I, q])
        n[k] += 1
    end
    for q in 1:Q, I in CartesianIndices(labels)
        k = labels[I]
        k == 0 || (λ[I, q] -= T(s[k] / n[k]))
    end
    return λ
end

_maxabs(A) = maximum(abs, A; init = zero(eltype(A)))
_maxdiff(A, B) = mapreduce((a, b) -> abs(a - b), max, A, B; init = zero(eltype(A)))

"""
    steady_adjoint(sim, objective; tol = 1e-10, maxiter = 1_000_000, check = 10,
                   vjp = default_vjp(sim.collision), initial = nothing)

Compute the gradient of the objective at the steady state, `J = j(f*)`, by fixed-point iteration of the
adjoint. `sim` must have been advanced to the steady state `f* = Φ(f*)` (`sim` is not modified). No
forward history is needed.

    λ ← Pᵀ C'(P f*)ᵀ λ + ∂j/∂f

is repeated, and every `check` iterations it checks whether the change of `λ` in one iteration (max
norm) is at most `tol × max|λ|`. Passing the previous adjoint variable (the `adjoint` of the return
value) as `initial` starts the iteration from there (this saves iterations when solving a sequence of
slowly changing problems, as in the iterations of an optimization).

The iteration matrix (the transpose of the forward Jacobian) has two kinds of non-decaying eigenvalues.

- Eigenvalue 1: mass is conserved, so the steady state is unique only once the total mass is fixed. The
  eigenvector is a `λ` uniform over the fluid nodes. This component is removed by subtracting the mean
  over the fluid nodes from `λ` every time. A uniform `λ` does not contribute to the parameter
  sensitivities (mass is conserved whatever the parameters), so the result does not change, and the
  gradient obtained is that of "the steady state with the total mass fixed". If the fluid is split by
  walls, mass is conserved per connected component, so the mean is subtracted per connected component.
  Components connected to a density boundary (`density_bc`) exchange mass through the boundary and do
  not have this eigenvalue, so the mean is not subtracted there. Components connected only to velocity
  boundaries have an undetermined density reference and are not handled (`ArgumentError`). Simulations
  with interpolated bounce-back (`shape`) do not conserve mass exactly, so all of the fluid must be
  connected to a density boundary (otherwise `ArgumentError`).
- Eigenvalue -1: the momentum with the sign alternating with the parity of the node,
  `Σ (-1)^{i+n} ρu_x`, is conserved by streaming and halfway bounce-back (the staggered invariant of the
  lattice Boltzmann method). This component only changes sign in the iteration and does not decay, so
  every `check` iterations it is removed by averaging two consecutive iterations (the average equals
  the value at the fixed point).

Cases in which momentum is also conserved, such as a periodic domain without walls, are not handled.
The forward computation has the same eigenvalue -1, and depending on the initial condition a
component with a period of two steps remains. Then `forward_residual` does not vanish and the gradient
is not that at a fixed point (it does not remain in simulations started from rest).

The iteration converges as fast as the forward computation converges to the steady state (the
iteration matrix is the transpose of the forward Jacobian).

The return value holds the `force`, `force_field`, `relaxation`, `relaxation_field`, `viscosity`,
`brinkman_field`, `wall_distance_field` and `value` of [`adjoint_gradient`](@ref) (the wall distances
are `sim.qw`; to replace them, modify `sim.qw` and recompute the steady state), plus

- `adjoint`: the adjoint variable `λ`
- `iterations`, `converged`, `residual`: the number of iterations, whether it converged, and the relative
  change in the last iteration (re-measured on the last iteration also when stopped by `maxiter`)
- `forward_residual`: `max|Φ(f*) - f*|`, the deviation from the steady state; a gauge of the error of
  the gradient
"""
function steady_adjoint(sim::Simulation{D,Q,T}, obj::AbstractObjective; tol::Real = 1e-10,
                        maxiter::Integer = 1_000_000, check::Integer = 10,
                        vjp::AbstractVJP = default_vjp(sim.collision), initial = nothing) where {D,Q,T}
    check >= 1 || throw(ArgumentError("check must be at least 1: $check"))
    ws = AdjointWorkspace(sim; vjp)
    _check_objective(obj, sim, ws.collision)
    _check_single_time(obj)
    _check_wall_distance(obj, ws.qw)
    if initial !== nothing
        size(initial) == size(ws.λ) || throw(ArgumentError(
            "the size of initial $(size(initial)) does not match (dims..., Q)"))
        copyto!(ws.λ, initial)
    end
    return _steady_adjoint(ws, sim, obj, Float64(tol), Int(maxiter), Int(check), _state(sim),
                           initial !== nothing)
end

function _steady_adjoint(ws::AdjointWorkspace{T,D}, sim::Simulation, obj, tol::Float64, maxiter::Int,
                         check::Int, f::Array{T}, warm::Bool) where {T,D}
    lat, flags, op, F = ws.lattice, ws.flags, ws.collision, ws.force
    forward_residual = Float64(_maxdiff(_forward_step!(zero(f), f, sim, op, F, ws.qw), f))
    g = zeros(T, size(f))
    dF = _add_objective_gradient!(g, ws.brinkman_field, obj, f, flags, lat, F, op, 1.0)
    ## explicit dependence of the objective on the inverse permeability; added to the sensitivity after the iteration
    explicit = copy(ws.brinkman_field)
    labels, ncomponents = _closed_components(flags, lat)
    ## interpolated bounce-back does not conserve mass exactly, so subtracting a uniform λ is not valid
    ws.walls isa InterpolatedAdjoint && any(!=(0), labels) && throw(ArgumentError(
        "with interpolated bounce-back (shape), steady_adjoint cannot handle a fluid region not connected" *
        " to a density boundary (density_bc)"))
    warm || (ws.λ .= g)
    _remove_mean!(ws.λ, labels, ncomponents)
    previous = copy(ws.λ)
    iterations, converged, residual = 0, false, Inf
    while iterations < maxiter && !converged
        ## also check on the iteration just before stopping, so that the residual returned is that of the last iteration
        checking = (iterations + 1) % check == 0 || iterations + 1 == maxiter
        checking && copyto!(previous, ws.λ)
        adjoint_step!(ws, f)
        ws.λ .+= g
        _remove_mean!(ws.λ, labels, ncomponents)
        iterations += 1
        if checking
            ## judge by the change over one iteration (so as not to miss a period-2 component)
            residual = Float64(_maxdiff(ws.λ, previous)) / max(Float64(_maxabs(ws.λ)), floatmin(Float64))
            converged = residual <= tol
            ## average two consecutive iterations to remove the eigenvalue -1 component
            ws.λ .= (ws.λ .+ previous) ./ 2
        end
    end
    ## recompute the parameter sensitivities with the converged λ (discard what was accumulated during the iteration)
    fill!(ws.relaxation_field, zero(T))
    fill!(ws.force_field, zero(T))
    fill!(ws.brinkman_field, zero(T))
    fill!(ws.wall_distance_field, zero(T))
    _adjoint_collide!(ws, f)
    ws.walls isa InterpolatedAdjoint && _adjoint_wall_distance!(ws, f)
    _add_objective_wall_gradient!(ws.wall_distance_field, obj, f, flags, lat, 1.0)
    ws.brinkman_field .+= explicit
    isfinite(residual) || iterations == 0 || throw(ErrorException("the adjoint iteration diverged ($iterations iterations)"))
    return (; value = _objective(obj, f, flags, lat, F, op), _sensitivities(ws, dF)..., adjoint = ws.λ,
            iterations, converged, residual, forward_residual)
end
