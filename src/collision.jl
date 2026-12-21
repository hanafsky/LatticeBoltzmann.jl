# Per-node operations. All are plain `@inline` functions that know nothing about the backend.
# Floating-point literals are not used; constants are built with `T(...)` (Metal cannot handle Float64).
#
# The distributions are stored minus the weights, `h_q = f_q - w_q` (DDF shifting). At rest `h = 0`, and
# the density is also handled as `δρ = ρ - 1`, so sums of the form `1 + small number` do not lose the low digits.
# This sets the accuracy in Float32. The collision has the form `f - feq`, so the formulas are the same for `h - heq`.

"""
    tuplesum(t)

Sum of the elements of a tuple of floating-point numbers (and their `SVector`s), added from left to right.
For up to 32 elements the order is the same as `sum(::Tuple)`, so the result matches bit for bit (other
behaviour of `sum`, such as widening integers, is not copied).
On the GPU, `sum(::Tuple)` can remain as a call to `Base.afoldl` (the sum of 19 elements for D3Q19, found
in issue #23), so the sum is fully unrolled by recursion.
"""
@inline tuplesum(t::Tuple) = _tuplesum(t...)
@inline _tuplesum(a) = a
@inline _tuplesum(a, b, rest...) = _tuplesum(a + b, rest...)

"""
    moments(hl, lattice, F)

Density deviation `δρ = ρ - 1` and velocity from the distributions minus the weights, `hl`.
`F/2` is added to the momentum, as Guo forcing requires.
"""
@inline function moments(fl::NTuple{Q,T}, lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {D,Q,T}
    c = velocities(lat)
    δρ = tuplesum(fl)
    j = tuplesum(ntuple(@inline(q -> fl[q] * c[q]), Val(Q))) + F / 2
    return δρ, j / (1 + δρ)
end

"""
    equilibrium(δρ, u, lattice, q)

Second-order equilibrium distribution in direction `q` minus the weight `w_q`. The density is passed as the deviation `δρ = ρ - 1`.
"""
@inline function equilibrium(δρ::T, u::SVector{D,T}, lat::AbstractLattice{D}, q) where {D,T}
    c = velocities(lat)[q]
    w = weights(lat, T)[q]
    cu = sdot(c, u)
    return w * (δρ + (1 + δρ) * (3 * cu + T(9) / 2 * cu * cu - T(3) / 2 * sdot(u, u)))
end

@inline equilibrium(δρ::T, u::SVector{D,T}, lat::AbstractLattice{D,Q}) where {D,Q,T} =
    ntuple(@inline(q -> equilibrium(δρ, u, lat, q)), Val(Q))

# Guo's force term, split into the parts symmetric and antisymmetric under reversal of the direction.
@inline function guo_source(u::SVector{D,T}, F::SVector{D,T}, lat::AbstractLattice{D}, q) where {D,T}
    c = velocities(lat)[q]
    w = weights(lat, T)[q]
    cF = sdot(c, F)
    Sp = w * (9 * sdot(c, u) * cF - 3 * sdot(u, F))
    Sm = w * 3 * cF
    return Sp, Sm
end

"""
    AbstractCollision

Collision operator. It is passed to the kernels, so it must be isbits.
"""
abstract type AbstractCollision end

# The relaxation time from the keyword given by the user. `τ ≤ 1/2` (a zero or negative viscosity) and
# non-finite values are rejected. The check is on the resulting floating-point `τ`, so that a positive `ν`
# too small to move `3ν + 1/2` away from 1/2 in double precision (or a `τ` that rounds to 1/2) is rejected
# as well.
function _relaxation_time(ν, τ)
    if τ !== nothing && ν === nothing
        τ′ = float(τ)
        isfinite(τ′) && τ′ > 0.5 ||
            throw(ArgumentError("the relaxation time τ must be a finite number above 1/2 (a positive viscosity), got τ = $τ"))
        return τ′
    elseif ν !== nothing && τ === nothing
        τ′ = 3 * float(ν) + 0.5
        isfinite(τ′) && τ′ > 0.5 ||
            throw(ArgumentError("the kinematic viscosity ν must be a positive finite number (τ = 3ν + 1/2 above 1/2), got ν = $ν"))
        return τ′
    else
        throw(ArgumentError("give exactly one of the kinematic viscosity ν and the relaxation time τ"))
    end
end

"""
    BGK(; ν) / BGK(; τ)

Single-relaxation-time collision. Give the kinematic viscosity `ν` in lattice units or the relaxation time `τ = 3ν + 1/2`.
`τ` must be above 1/2 (`ν > 0`); other values, and non-finite ones, raise an `ArgumentError`. This holds
for every operator built from `ν` or `τ`.

`Simulation` checks the relaxation rates again after converting them to its precision `T`: a `ν` so
small that `ω = 1/τ` rounds to 2 in `T` (for example `ν = 1e-9` in the default `Float32`, which would be
a zero viscosity) raises an `ArgumentError` there. Use `T = Float64`, or a larger `ν` (a finer grid at
the same Reynolds number raises `ν` in lattice units).
"""
struct BGK{T<:AbstractFloat} <: AbstractCollision
    ω::T
end
BGK(; ν = nothing, τ = nothing) = BGK(1 / _relaxation_time(ν, τ))

"""
    TRT(; ν, Λ = 3/16) / TRT(; τ, Λ = 3/16)

Two-relaxation-time collision. The relaxation of the symmetric part sets the viscosity; the relaxation of
the antisymmetric part follows from the magic parameter `Λ = (τ⁺ - 1/2)(τ⁻ - 1/2)`. With `Λ = 3/16` the
wall of the halfway bounce-back lies exactly halfway between nodes. `Λ` must be positive and finite, and
both relaxation times above 1/2; otherwise an `ArgumentError` is thrown. As for [`BGK`](@ref),
`Simulation` checks both relaxation rates again in its precision `T`. `τ`, `ν` and `Λ` may be any real
numbers (`Float32`, integers, rationals); the rates take their promoted floating-point type.
"""
struct TRT{T<:AbstractFloat} <: AbstractCollision
    ωp::T
    ωm::T
end
# The default `Λ` is the exact rational 3/16, so that it does not widen a `Float32` `τ` to `Float64`
# (as a `Float64` it is the same number, so the rates of `Float64` inputs are unchanged)
function TRT(; ν = nothing, τ = nothing, Λ = 3 // 16)
    τp = _relaxation_time(ν, τ)
    ## Λ ≤ 0 would put the relaxation time of the antisymmetric part at or below 1/2. Extreme values can
    ## also round it to 1/2 or overflow it
    isfinite(Λ) && Λ > 0 || throw(ArgumentError("the magic parameter Λ must be a positive finite number, got Λ = $Λ"))
    half = one(τp) / 2
    τm = Λ / (τp - half) + half
    isfinite(τm) && τm > 0.5 || throw(ArgumentError(
        "the relaxation time of the antisymmetric part, Λ / (τ - 1/2) + 1/2 = $τm, must be finite and above 1/2 (Λ = $Λ, τ = $τp)"))
    return TRT(promote(1 / τp, 1 / τm)...)
end

"""Kinematic viscosity in lattice units."""
viscosity(op::BGK) = (1 / op.ω - 1 // 2) / 3
viscosity(op::TRT) = (1 / op.ωp - 1 // 2) / 3

# Relaxation rate of the shear stress (the component of the non-equilibrium part that carries the viscosity).
shear_relaxation(op::BGK) = op.ω
shear_relaxation(op::TRT) = op.ωp

# Convert an operator built by the user with loose types to the precision of the simulation.
with_precision(::Type{T}, op::BGK) where {T} = BGK{T}(T(op.ω))
with_precision(::Type{T}, op::TRT) where {T} = TRT{T}(T(op.ωp), T(op.ωm))

# After the conversion to the precision `T` of the simulation every relaxation rate must still lie strictly
# between 0 and 2. The constructors check `τ > 1/2` in the precision of their arguments (usually `Float64`),
# but a rate just below 2 can round to 2 in `Float32`: `BGK(ν = 1e-9)` has `ω = 1/(1/2 + 3e-9)`, which is
# `2.0f0`, a zero viscosity. Called once when a `Simulation` (or the adjoint) is built, never in kernels.
# Operators without such rates (user-defined ones) pass.
_check_working_precision(::AbstractCollision) = nothing
_check_working_precision(op::BGK) = _check_shear_rate(op.ω, "ω")
function _check_working_precision(op::TRT)
    _check_shear_rate(op.ωp, "ωp")
    _check_rate(op.ωm, "the relaxation rate of the antisymmetric part of TRT, ωm = 1/τ⁻",
                "τ⁻ = Λ/(τ - 1/2) + 1/2 is too close to 1/2 (or too large) for this precision; " *
                "use T = Float64 or another magic parameter Λ")
end

function _check_shear_rate(ω::T, name) where {T<:AbstractFloat}
    0 < ω < 2 && return nothing
    throw(ArgumentError(ω >= 2 ?
        "the shear relaxation rate $name = 1/τ rounds to $ω in $T (it must be below 2, a positive " *
        "viscosity): the kinematic viscosity ν is too small for $T, where τ = 3ν + 1/2 is not distinguishable " *
        "from 1/2. Use T = Float64, or a larger ν (a finer grid at the same Reynolds number raises ν in " *
        "lattice units)" :
        iszero(ω) ?
        "the shear relaxation rate $name = 1/τ rounds to 0 in $T (it must be above 0): the relaxation " *
        "time τ is too large for $T. Use T = Float64 or a smaller τ" :
        "the shear relaxation rate $name = $ω must lie strictly between 0 and 2"))
end

_check_rate(ω::T, what, hint) where {T<:AbstractFloat} = 0 < ω < 2 ? nothing : throw(ArgumentError(
    "$what rounds to $ω in $T; it must lie strictly between 0 and 2: $hint"))

"""
    collide(op, hl, δρ, u, lattice, F)

Return the post-collision distributions as an `NTuple{Q,T}`. Input and output are distributions minus the weights; the density is passed as the deviation `δρ`.
"""
function collide end

@inline function collide(op::BGK{T}, fl::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                         lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {D,Q,T}
    ω = op.ω
    return ntuple(Val(Q)) do q
        @inline
        Sp, Sm = guo_source(u, F, lat, q)
        fl[q] - ω * (fl[q] - equilibrium(δρ, u, lat, q)) + (1 - ω / 2) * (Sp + Sm)
    end
end

@inline function collide(op::TRT{T}, fl::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                         lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {D,Q,T}
    ωp, ωm = op.ωp, op.ωm
    return ntuple(Val(Q)) do q
        @inline
        qb = opposite(q)
        feq, feqb = equilibrium(δρ, u, lat, q), equilibrium(δρ, u, lat, qb)
        np = (fl[q] + fl[qb]) / 2 - (feq + feqb) / 2
        nm = (fl[q] - fl[qb]) / 2 - (feq - feqb) / 2
        Sp, Sm = guo_source(u, F, lat, q)
        fl[q] - ωp * np - ωm * nm + (1 - ωp / 2) * Sp + (1 - ωm / 2) * Sm
    end
end
