# Lattice descriptors. Each lattice is a type without fields; functions return the velocity set and
# the weights as tuples. The tuples are folded into constants inside the kernels.
#
# The velocities follow a convention: the first one is the rest velocity, and after it (q, q+1) are
# pairs of opposite directions (q even). The opposite direction is then found by arithmetic, without a table.

"""
    AbstractLattice{D,Q}

Lattice with `D` dimensions and `Q` velocities.
"""
abstract type AbstractLattice{D,Q} end

"""Two-dimensional lattice with 9 velocities."""
struct D2Q9 <: AbstractLattice{2,9} end

"""Three-dimensional lattice with 19 velocities."""
struct D3Q19 <: AbstractLattice{3,19} end

"""
Three-dimensional lattice with 27 velocities: rest, 6 along the axes, 12 face diagonals and 8 cube
diagonals. It costs more operations than D3Q19 but is more isotropic.
"""
struct D3Q27 <: AbstractLattice{3,27} end

"""
Two-dimensional lattice with 5 velocities (rest and 4 along the axes). For scalar advection-diffusion
([`ScalarField`](@ref)); it is not isotropic enough for the flow. The squared speed of sound is 1/3.
"""
struct D2Q5 <: AbstractLattice{2,5} end

"""
Three-dimensional lattice with 7 velocities (rest and 6 along the axes). For scalar advection-diffusion
([`ScalarField`](@ref)); it is not isotropic enough for the flow. The squared speed of sound is 1/4 (1/3 for
the other lattices).
"""
struct D3Q7 <: AbstractLattice{3,7} end

"""Spatial dimension of the lattice."""
spacedim(::AbstractLattice{D}) where {D} = D

"""Number of velocities of the lattice."""
nq(::AbstractLattice{D,Q}) where {D,Q} = Q

"""
    opposite(q)

Index of the direction opposite to `q`.
"""
@inline opposite(q::Integer) = ifelse(q == 1, 1, ifelse(iseven(q), q + 1, q - 1))

"""
    velocities(lattice)

The discrete velocities as an `NTuple{Q,SVector{D,Int}}`.
"""
function velocities end

velocities(::D2Q9) = (
    SVector(0, 0),
    SVector(1, 0), SVector(-1, 0),
    SVector(0, 1), SVector(0, -1),
    SVector(1, 1), SVector(-1, -1),
    SVector(1, -1), SVector(-1, 1),
)

velocities(::D3Q19) = (
    SVector(0, 0, 0),
    SVector(1, 0, 0), SVector(-1, 0, 0),
    SVector(0, 1, 0), SVector(0, -1, 0),
    SVector(0, 0, 1), SVector(0, 0, -1),
    SVector(1, 1, 0), SVector(-1, -1, 0),
    SVector(1, -1, 0), SVector(-1, 1, 0),
    SVector(1, 0, 1), SVector(-1, 0, -1),
    SVector(1, 0, -1), SVector(-1, 0, 1),
    SVector(0, 1, 1), SVector(0, -1, -1),
    SVector(0, 1, -1), SVector(0, -1, 1),
)

# The first 19 are in the same order as D3Q19, followed by the 8 cube diagonals.
velocities(::D3Q27) = (
    SVector(0, 0, 0),
    SVector(1, 0, 0), SVector(-1, 0, 0),
    SVector(0, 1, 0), SVector(0, -1, 0),
    SVector(0, 0, 1), SVector(0, 0, -1),
    SVector(1, 1, 0), SVector(-1, -1, 0),
    SVector(1, -1, 0), SVector(-1, 1, 0),
    SVector(1, 0, 1), SVector(-1, 0, -1),
    SVector(1, 0, -1), SVector(-1, 0, 1),
    SVector(0, 1, 1), SVector(0, -1, -1),
    SVector(0, 1, -1), SVector(0, -1, 1),
    SVector(1, 1, 1), SVector(-1, -1, -1),
    SVector(1, 1, -1), SVector(-1, -1, 1),
    SVector(1, -1, 1), SVector(-1, 1, -1),
    SVector(-1, 1, 1), SVector(1, -1, -1),
)

velocities(::D2Q5) = (
    SVector(0, 0),
    SVector(1, 0), SVector(-1, 0),
    SVector(0, 1), SVector(0, -1),
)

velocities(::D3Q7) = (
    SVector(0, 0, 0),
    SVector(1, 0, 0), SVector(-1, 0, 0),
    SVector(0, 1, 0), SVector(0, -1, 0),
    SVector(0, 0, 1), SVector(0, 0, -1),
)

"""
    weights(lattice, T)

The weights in precision `T` as an `NTuple{Q,T}`.
"""
function weights end

function weights(::D2Q9, ::Type{T}) where {T}
    a, b, c = T(4) / 9, T(1) / 9, T(1) / 36
    return (a, b, b, b, b, c, c, c, c)
end

function weights(::D3Q19, ::Type{T}) where {T}
    a, b, c = T(1) / 3, T(1) / 18, T(1) / 36
    return (a, b, b, b, b, b, b, c, c, c, c, c, c, c, c, c, c, c, c)
end

function weights(::D3Q27, ::Type{T}) where {T}
    a, b, c, d = T(8) / 27, T(2) / 27, T(1) / 54, T(1) / 216
    return (a, b, b, b, b, b, b, c, c, c, c, c, c, c, c, c, c, c, c, d, d, d, d, d, d, d, d)
end

function weights(::D2Q5, ::Type{T}) where {T}
    a, b = T(1) / 3, T(1) / 6
    return (a, b, b, b, b)
end

function weights(::D3Q7, ::Type{T}) where {T}
    a, b = T(1) / 4, T(1) / 8
    return (a, b, b, b, b, b, b)
end

# Inverse squared speed of sound `1/c_s²` (`Σ w_q c_qa c_qb = c_s² δ_ab`). 4 for D3Q7 only, 3 for the others.
# The equilibrium of the flow (collision.jl) writes 3 directly. Scalar advection-diffusion (scalar.jl) takes it from here.
@inline inv_cs2(::AbstractLattice, ::Type{T}) where {T} = T(3)
@inline inv_cs2(::D3Q7, ::Type{T}) where {T} = T(4)

# Dot product of static vectors. Defined here to avoid depending on LinearAlgebra.
@inline sdot(a::SVector{D}, b::SVector{D}) where {D} = sum(a .* b)
