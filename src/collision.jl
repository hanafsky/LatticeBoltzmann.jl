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
    NoForce{D,T}()

The body force passed to the kernels when a simulation has none (its uniform force is zero). With it,
`moments` and the collision of [`BGK`](@ref) and [`TRT`](@ref) leave out the force terms, which only add
zeros, so the update needs fewer operations (issue #119). Other collision operators get a zero force.

Adding zero can only change the sign of an exact zero (`-0.0 + 0.0 == +0.0`), and a NaN or Inf after a
divergence, so the results equal those with a zero force under `==` but not always bit for bit. `step!`
chooses it at every call from the force of the simulation, so a force set later with `set_force!` is
applied (simulation.jl).
"""
struct NoForce{D,T} end

# The force as `-node_force(F, I)` reads it when the macroscopic fields are recovered: still none
Base.:-(F::NoForce) = F

@inline function moments(fl::NTuple{Q,T}, lat::AbstractLattice{D,Q}, ::NoForce{D,T}) where {D,Q,T}
    c = velocities(lat)
    δρ = tuplesum(fl)
    j = tuplesum(ntuple(@inline(q -> fl[q] * c[q]), Val(Q)))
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

_relaxation_time(ν, τ) =
    if τ !== nothing && ν === nothing
        float(τ)
    elseif ν !== nothing && τ === nothing
        3 * float(ν) + 0.5
    else
        throw(ArgumentError("give exactly one of the kinematic viscosity ν and the relaxation time τ"))
    end

"""
    BGK(; ν) / BGK(; τ)

Single-relaxation-time collision. Give the kinematic viscosity `ν` in lattice units or the relaxation time `τ = 3ν + 1/2`.
"""
struct BGK{T<:AbstractFloat} <: AbstractCollision
    ω::T
end
BGK(; ν = nothing, τ = nothing) = BGK(1 / _relaxation_time(ν, τ))

"""
    TRT(; ν, Λ = 3/16) / TRT(; τ, Λ = 3/16)

Two-relaxation-time collision. The relaxation of the symmetric part sets the viscosity; the relaxation of
the antisymmetric part follows from the magic parameter `Λ`. With `Λ = 3/16` the wall of the halfway
bounce-back lies exactly halfway between nodes.
"""
struct TRT{T<:AbstractFloat} <: AbstractCollision
    ωp::T
    ωm::T
end
function TRT(; ν = nothing, τ = nothing, Λ = 3 / 16)
    τp = _relaxation_time(ν, τ)
    τm = Λ / (τp - 0.5) + 0.5
    return TRT(1 / τp, 1 / τm)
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

# Without a body force (`NoForce`): the same updates without the force term
@inline function collide(op::BGK{T}, fl::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                         lat::AbstractLattice{D,Q}, ::NoForce{D,T}) where {D,Q,T}
    ω = op.ω
    return ntuple(@inline(q -> fl[q] - ω * (fl[q] - equilibrium(δρ, u, lat, q))), Val(Q))
end

@inline function collide(op::TRT{T}, fl::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                         lat::AbstractLattice{D,Q}, ::NoForce{D,T}) where {D,Q,T}
    ωp, ωm = op.ωp, op.ωm
    return ntuple(Val(Q)) do q
        @inline
        qb = opposite(q)
        feq, feqb = equilibrium(δρ, u, lat, q), equilibrium(δρ, u, lat, qb)
        np = (fl[q] + fl[qb]) / 2 - (feq + feqb) / 2
        nm = (fl[q] - fl[qb]) / 2 - (feq - feqb) / 2
        fl[q] - ωp * np - ωm * nm
    end
end

# The other operators take a zero force
@inline collide(op::AbstractCollision, fl::NTuple{Q,T}, δρ::T, u::SVector{D,T}, lat::AbstractLattice{D,Q},
                ::NoForce{D,T}) where {D,Q,T} = collide(op, fl, δρ, u, lat, zero(SVector{D,T}))
