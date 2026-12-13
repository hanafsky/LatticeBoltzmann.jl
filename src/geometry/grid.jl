# Mapping between the lattice and physical coordinates. Shapes (SDFs, meshes) are given in physical
# coordinates and mapped onto nodes through this.

"""
    Grid(dims; origin = (0, ...), spacing = 1)

A uniform grid of `dims` nodes. Node `I` lies at the cell center

    x = origin + (I - 1/2) * spacing

and the whole domain spans from `origin` to `origin + dims * spacing`.
The wall of halfway bounce-back lies halfway between a solid node and a fluid node, that is, on a cell face.
"""
struct Grid{D,T<:AbstractFloat}
    dims::NTuple{D,Int}
    origin::SVector{D,T}
    spacing::T
end

function Grid(dims; origin = ntuple(_ -> 0.0, length(dims)), spacing = 1.0)
    D = length(dims)
    length(origin) == D || throw(ArgumentError("origin must have the same length $D as dims"))
    T = float(promote_type(typeof(spacing), map(typeof, Tuple(origin))...))
    isfinite(spacing) && spacing > 0 || throw(ArgumentError("spacing must be a positive finite number: $spacing"))
    return Grid{D,T}(ntuple(d -> Int(dims[d]), D), SVector{D,T}(Tuple(origin)), T(spacing))
end

Base.size(g::Grid) = g.dims
Base.size(g::Grid, d::Integer) = g.dims[d]

"""
    position(grid, I)

Physical coordinates of node `I` (a `CartesianIndex` or a tuple of indices).
"""
@inline position(g::Grid{D,T}, I::CartesianIndex{D}) where {D,T} = position(g, Tuple(I))
@inline position(g::Grid{D,T}, I::NTuple{D,Integer}) where {D,T} =
    g.origin + (SVector{D,T}(I) .- T(1) / 2) .* g.spacing

export Grid
