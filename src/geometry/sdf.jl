# Shapes defined by signed distance functions (SDF). Shapes are given in physical coordinates and
# mapped onto nodes through `Grid`.
# Every shape is an isbits struct, and a composite has the types of its children as parameters. `sdf`
# is resolved statically by multiple dispatch, so it is type stable and does not allocate.

"""
    AbstractShape{D}

A shape in `D` dimensions. `sdf(shape, x)` returns the signed distance.
Shapes can be combined with `∪`, `∩`, `\\` and `!`.
"""
abstract type AbstractShape{D} end

const PointLike{D} = Union{SVector{D,<:Real},NTuple{D,Real}}

_floattype(xs...) = float(promote_type(map(typeof, xs)...))
_floattype(p::PointLike, xs...) = _floattype(Tuple(p)..., xs...)
_floattype(p::PointLike, q::PointLike, xs...) = _floattype(Tuple(p)..., Tuple(q)..., xs...)

# Norm. Defined here to avoid depending on LinearAlgebra.
@inline _norm(v::SVector) = sqrt(sdot(v, v))

# --- primitives ---

"""
    Sphere(center, radius)

A sphere with center `center` and radius `radius`. The dimension is the length of `center`; in 2D it
is a circle.
"""
struct Sphere{D,T<:AbstractFloat} <: AbstractShape{D}
    center::SVector{D,T}
    radius::T
    function Sphere{D,T}(center, radius) where {D,T<:AbstractFloat}
        radius > 0 || throw(ArgumentError("radius must be positive"))
        return new{D,T}(center, radius)
    end
end

function Sphere(center::PointLike{D}, radius::Real) where {D}
    T = _floattype(center, radius)
    return Sphere{D,T}(SVector{D,T}(Tuple(center)), T(radius))
end

"""
    Box(lo, hi)

An axis-aligned box, given by opposite corners `lo` and `hi` (`lo < hi` in every component).
"""
struct Box{D,T<:AbstractFloat} <: AbstractShape{D}
    lo::SVector{D,T}
    hi::SVector{D,T}
    function Box{D,T}(lo, hi) where {D,T<:AbstractFloat}
        all(lo .< hi) || throw(ArgumentError("lo < hi must hold in every component"))
        return new{D,T}(lo, hi)
    end
end

function Box(lo::PointLike{D}, hi::PointLike{D}) where {D}
    T = _floattype(lo, hi)
    return Box{D,T}(SVector{D,T}(Tuple(lo)), SVector{D,T}(Tuple(hi)))
end

"""
    HalfSpace(point, normal)

A half-space bounded by the plane through `point`. `normal` is the outward normal (pointing from the
inside to the outside) and need not have unit length. The inside is the side with `(x - point) ⋅ normal < 0`.
"""
struct HalfSpace{D,T<:AbstractFloat} <: AbstractShape{D}
    point::SVector{D,T}
    ## unit normal
    normal::SVector{D,T}
    function HalfSpace{D,T}(point, normal) where {D,T<:AbstractFloat}
        n = SVector{D,T}(normal)
        len = _norm(n)
        (len > 0 && isfinite(len)) || throw(ArgumentError("normal must be a nonzero finite vector"))
        return new{D,T}(point, n / len)
    end
end

function HalfSpace(point::PointLike{D}, normal::PointLike{D}) where {D}
    T = _floattype(point, normal)
    return HalfSpace{D,T}(SVector{D,T}(Tuple(point)), SVector{D,T}(Tuple(normal)))
end

"""
    Cylinder(center, radius; axis = 3)

An infinitely long cylinder (3D) parallel to the coordinate axis `axis` (1, 2 or 3). Its axis passes
through `center`; the `axis` component of `center` is not used. For a finite length, intersect it with
a `Box` or a `HalfSpace`.
"""
struct Cylinder{T<:AbstractFloat} <: AbstractShape{3}
    center::SVector{3,T}
    radius::T
    axis::Int
    function Cylinder{T}(center, radius, axis) where {T<:AbstractFloat}
        radius > 0 || throw(ArgumentError("radius must be positive"))
        axis in 1:3 || throw(ArgumentError("axis must be 1, 2 or 3"))
        return new{T}(center, radius, axis)
    end
end

function Cylinder(center::PointLike{3}, radius::Real; axis::Integer = 3)
    T = _floattype(center, radius)
    return Cylinder{T}(SVector{3,T}(Tuple(center)), T(radius), Int(axis))
end

# --- composition ---

"""Union of two shapes. Built with `a ∪ b`."""
struct ShapeUnion{D,A<:AbstractShape{D},B<:AbstractShape{D}} <: AbstractShape{D}
    a::A
    b::B
end

"""Intersection of two shapes. Built with `a ∩ b`."""
struct ShapeIntersection{D,A<:AbstractShape{D},B<:AbstractShape{D}} <: AbstractShape{D}
    a::A
    b::B
end

"""Difference of two shapes (`a` with `b` removed). Built with `a \\ b` or `setdiff(a, b)`."""
struct ShapeDifference{D,A<:AbstractShape{D},B<:AbstractShape{D}} <: AbstractShape{D}
    a::A
    b::B
end

"""Complement of a shape. Built with `!a`."""
struct ShapeComplement{D,A<:AbstractShape{D}} <: AbstractShape{D}
    a::A
end

# Shapes of different dimensions do not match the default constructor and give a MethodError.
Base.union(a::AbstractShape, b::AbstractShape) = ShapeUnion(a, b)
Base.union(a::AbstractShape, b::AbstractShape, rest::AbstractShape...) = union(union(a, b), rest...)
Base.intersect(a::AbstractShape, b::AbstractShape) = ShapeIntersection(a, b)
Base.intersect(a::AbstractShape, b::AbstractShape, rest::AbstractShape...) =
    intersect(intersect(a, b), rest...)
Base.setdiff(a::AbstractShape, b::AbstractShape) = ShapeDifference(a, b)
Base.:\(a::AbstractShape, b::AbstractShape) = ShapeDifference(a, b)
Base.:!(a::AbstractShape) = ShapeComplement(a)
Base.:!(s::ShapeComplement) = s.a

# --- evaluation ---

"""
    sdf(shape, x)

Signed distance from the point `x` (an `SVector{D}`) to the surface of the shape: negative inside,
positive outside.

Primitives return the exact distance. Composites (union, intersection, difference) are built with
`min`/`max`, so their values are not exact distances: the sign and the zero level (the position of the
surface) are correct, and the magnitude never exceeds the true distance, but it can be smaller (for
example inside a union, or outside a corner of an intersection).

The return type is the promotion of the element types of the shape and of `x`. To compute in `Float32`,
build the shape in `Float32` too.
"""
function sdf end

@inline sdf(s::Sphere{D}, x::SVector{D}) where {D} = _norm(x - s.center) - s.radius

@inline function sdf(s::Box{D}, x::SVector{D}) where {D}
    ## How far the point lies beyond the faces along each axis. Outside: the norm of the positive
    ## components; inside: the distance to the nearest face.
    q = abs.(x - (s.lo + s.hi) / 2) - (s.hi - s.lo) / 2
    return _norm(max.(q, 0)) + min(maximum(q), 0)
end

@inline sdf(s::HalfSpace{D}, x::SVector{D}) where {D} = sdot(x - s.point, s.normal)

@inline function sdf(s::Cylinder, x::SVector{3})
    r = x - s.center
    keep = SVector(s.axis != 1, s.axis != 2, s.axis != 3)
    return _norm(r .* keep) - s.radius
end

@inline sdf(s::ShapeUnion{D}, x::SVector{D}) where {D} = min(sdf(s.a, x), sdf(s.b, x))
@inline sdf(s::ShapeIntersection{D}, x::SVector{D}) where {D} = max(sdf(s.a, x), sdf(s.b, x))
@inline sdf(s::ShapeDifference{D}, x::SVector{D}) where {D} = max(sdf(s.a, x), -sdf(s.b, x))
@inline sdf(s::ShapeComplement{D}, x::SVector{D}) where {D} = -sdf(s.a, x)

"""
    solid_mask(shape, grid) -> Array{Bool,D}

Whether each node of the lattice is solid. A node is solid if `sdf < 0` at its position (the cell
center). The result can be passed directly to `Simulation(...; solid = mask)`.
"""
function solid_mask(shape::AbstractShape{D}, grid::Grid{D}) where {D}
    mask = Array{Bool,D}(undef, grid.dims)
    for I in CartesianIndices(grid.dims)
        mask[I] = sdf(shape, position(grid, I)) < 0
    end
    return mask
end

"""
    wall_distance(shape, x, c, spacing)

The fraction `q` of one link, going from the fluid-side point `x` in direction `c` (a lattice velocity,
an integer `SVector`), at which the link crosses the surface of the shape. The link runs from `x` to
`x + c * spacing`, and the crossing lies at `x + q * c * spacing`. Used by interpolated bounce-back.

# Conventions
- The link counts as crossing when its start is on the fluid side (`sdf ≥ 0`) and its end on the solid
  side (`sdf < 0`); then `0 < q ≤ 1` is returned. This agrees with the solid test of `solid_mask`.
- Otherwise (no crossing, start inside the solid, or `c` zero) `2` is returned. Test for a crossing with `q ≤ 1`.
- The return type is always the floating-point type `T` promoted from the element type of `x` and `spacing`.

The crossing is found by bisection, so `sdf` need not be an exact distance (as for composite shapes).
Only the signs at the two ends of the link are checked: if both ends are on the fluid side, the link
counts as not crossing even if it passes through a shape thinner than one link. When there are several
crossings, the result converges to one of them.
"""
function wall_distance(shape::AbstractShape{D}, x::SVector{D,<:Real}, c::SVector{D,<:Integer},
                       spacing::Real) where {D}
    T = float(promote_type(eltype(x), typeof(spacing)))
    x0 = SVector{D,T}(x)
    link = SVector{D,T}(c) * T(spacing)
    (sdf(shape, x0) >= 0 && sdf(shape, x0 + link) < 0) || return T(2)
    ## Invariant: lo is on the fluid side, hi on the solid side. Stop when the interval reaches the
    ## floating-point resolution.
    lo, hi = zero(T), one(T)
    for _ in 1:precision(T)
        mid = (lo + hi) / 2
        (lo < mid < hi) || break
        if sdf(shape, x0 + mid * link) < 0
            hi = mid
        else
            lo = mid
        end
    end
    return hi
end

export AbstractShape, Sphere, Box, HalfSpace, Cylinder
export sdf, solid_mask, wall_distance
