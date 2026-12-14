# Openings: inflow and outflow through links of the shape (`openings` of `Simulation`).
#
# An opening is a set of links, not a layer of nodes. With the fluid region of a CAD geometry, the outside
# of an inlet face is solid, so a link that crosses the inlet face goes from a fluid node to a solid node,
# like a wall link. On such a link, a velocity opening is the bounce-back of a wall moving at the inflow
# velocity, and a pressure opening is the anti-bounce-back with the given density, both with the linear
# interpolation of Bouzidi (`pull_openings` in kernels.jl). The orientation of the face does not matter,
# so inclined openings, openings that cover only part of a face, and openings whose rim touches a wall are
# all handled the same way (scripts/49_inclined_openings.jl).

"""
    AbstractOpening

An opening for the `openings` keyword of [`Simulation`](@ref). The only kind available is
[`VelocityOpening`](@ref).
"""
abstract type AbstractOpening end

"""
    VelocityOpening(u)

A velocity opening, for the `openings` keyword of [`Simulation`](@ref): the fluid crosses the opening with
the velocity `u` (lattice units). `u` is a tuple of length `D` (the same velocity everywhere on the
opening), or a function that takes the point of the opening (an `SVector` in the coordinates of the
shape, e.g. the units of the CAD file) and returns a tuple of length `D`. For inflow, `u` points into the
fluid.

```julia
geom = read_geometry("pipe")
grid = Grid(geom; spacing = 0.02)
U, R = 0.05, 0.5                       # mean velocity (lattice units) and radius (file units)
p0 = [0.0, 0.0, 0.0]                   # a point on the axis of the pipe
n = [0.6, 0.0, 0.8]                    # unit vector along the axis, into the fluid
function inflow(x)                     # Poiseuille profile, as a function of the point
    r = x - p0
    r2 = sum(abs2, r) - sum(r .* n)^2  # squared distance from the axis
    return Tuple(2U * (1 - r2 / R^2) * n)
end
outlet = region_nodes(geom, grid, "outlet")      # an outlet face normal to a coordinate axis
sim = Simulation(D3Q19(), size(grid); collision = TRT(ν = 0.05), shape = geom, grid,
                 openings = ("inlet" => VelocityOpening(inflow),),
                 density_bc = (I...) -> outlet[I...] ? 1.0 : nothing)
```

Each link from a fluid node to a solid node that crosses the opening gets the bounce-back of a wall moving
at `u`, evaluated at the point where the link crosses the opening: linear interpolated bounce-back with
the wall distance `d` (Bouzidi, Firdaouss & Lallemand, Phys. Fluids 13, 3452 (2001)) plus the momentum
term `6 w_q (c_q · u)` with `c_q` pointing into the fluid, divided by `2d` when `d ≥ 1/2` (as restated in
Ginzburg, Verhaeghe & d'Humières, Commun. Comput. Phys. 3, 427 (2008), eq. (5.2) and Table 3; Lallemand &
Luo, J. Comput. Phys. 184, 406 (2003)). The momentum term uses the reference density 1, as for moving
walls. The flow rate through the opening approaches the integral of `u · n` as the lattice is refined
(in scripts/49_inclined_openings.jl, an inclined inlet of 8 nodes across delivers the flow rate to about
1 %).

A velocity opening fixes the velocity, not the pressure. When all openings are velocity openings there is
no reference for the pressure, and since interpolated bounce-back does not conserve mass exactly, the
mean density may drift, so that no steady state is reached (in scripts/49_inclined_openings.jl it drifts
at a constant rate). Give the pressure with a density boundary (`density_bc`) on a face normal to a
coordinate axis.
"""
struct VelocityOpening{U} <: AbstractOpening
    u::U
end

"""
    PressureOpening(ρ)

Experimental and not exported: the anti-bounce-back below is not accurate enough for general use. In
pressure-driven Poiseuille flow its error near the openings does not decrease with refinement (about 5 %
of the flow speed even with an opening aligned with the lattice and halfway between nodes;
scripts/49_inclined_openings.jl), which is the known defect of plain anti-bounce-back (Ginzburg et al.
2008; Dubois, Lallemand & Tekitek, arXiv:1812.04305). Kept for the follow-up (issue #153).

A pressure opening, for the `openings` keyword of [`Simulation`](@ref): the density at the opening is `ρ`
(the pressure is `p = (ρ - 1) / 3` in lattice units). `ρ` is a number, or a function that takes the point
of the opening (an `SVector` in the coordinates of the shape) and returns a number. The velocity through
the opening is free, in any direction (outflow or inflow).

Each link from a fluid node to a solid node that crosses the opening gets the anti-bounce-back
(Ginzburg, Verhaeghe & d'Humières, Commun. Comput. Phys. 3, 427 (2008); Krüger et al., The Lattice
Boltzmann Method (2017), sec. 5.3.4) with the given density at the point where the link crosses the
opening, combined with the linear interpolation of Bouzidi for the wall distance (Dubois, Lallemand &
Tekitek, eq. (26)). The velocity in the
quadratic terms of the anti-bounce-back is that of the fluid node at the start of the link.
"""
struct PressureOpening{R} <: AbstractOpening
    ρ::R
end

# The value of an opening at the point `x` of the opening: the velocity of a velocity opening, as an
# `SVector{D,Float64}`, or the density of a pressure opening
function _opening_value(o::VelocityOpening, x::SVector{D}) where {D}
    v = o.u isa Union{Tuple,AbstractVector} ? o.u : o.u(x)
    (v isa Union{Tuple,AbstractVector} && length(v) == D) || throw(ArgumentError(
        "the velocity of a VelocityOpening must be a tuple of length $D (or a function returning one), " *
        "got $v at the point $(Tuple(x))"))
    vI = SVector{D,Float64}(Tuple(v))
    all(isfinite, vI) || throw(ArgumentError("the velocity of a VelocityOpening is not finite at $(Tuple(x))"))
    return vI
end

function _opening_value(o::PressureOpening, x::SVector)
    ρ = o.ρ isa Real ? o.ρ : o.ρ(x)
    (ρ isa Real && isfinite(ρ) && ρ > 0) || throw(ArgumentError(
        "the density of a PressureOpening must be a positive finite number (or a function returning one), " *
        "got $ρ at the point $(Tuple(x))"))
    return Float64(ρ)
end

# The kind and the value stored per link (`LinkOpenings`, kernels.jl)
_link_kind(::VelocityOpening) = VELOCITY_LINK
_link_kind(::PressureOpening) = PRESSURE_LINK
_link_value(o::VelocityOpening, x, cq, wq) = 6 * wq * sdot(SVector{length(cq),Float64}(cq), _opening_value(o, x))
_link_value(o::PressureOpening, x, cq, wq) = _opening_value(o, x) - 1

_opening_key(key::AbstractString) = String(key)
_opening_key(key::Function) = key
_opening_key(key) = throw(ArgumentError(
    "the key of an opening must be a region name (a string) or a function of the point, got $(typeof(key))"))
_opening_label(key::String) = "opening $(repr(key))"
_opening_label(key) = "opening (function) $key"

# The openings as a vector of `(key, opening)`, checked
function _opening_list(openings)
    pairs = openings isa Pair ? (openings,) : openings
    list = Tuple{Any,AbstractOpening}[]
    for p in pairs
        p isa Pair || throw(ArgumentError(
            "openings must be pairs `key => VelocityOpening(u)` or `key => PressureOpening(ρ)`, got $p"))
        p.second isa AbstractOpening || throw(ArgumentError(
            "the value of an opening must be a VelocityOpening or a PressureOpening, got $(typeof(p.second))"))
        push!(list, (_opening_key(p.first), p.second))
    end
    isempty(list) && throw(ArgumentError("openings is empty"))
    names = [lowercase(k) for (k, _) in list if k isa String]
    allunique(names) || throw(ArgumentError("an opening region is given twice"))
    return list
end

# The triangle that the link from `I` towards its upstream node in direction `q` crosses first (the rule of
# `wall_links`, including its fallback to the nearest triangle), or 0
function _link_triangle(links::MeshLinks, I, cq)
    ## the link from I towards its upstream node goes in direction -c[q]
    _, k = _link_hit(links, I, -cq)
    k == 0 && (k = _nearest_triangle(links, I, -cq))
    return k
end

# The mesh of a shape made of triangles, or `nothing`
_shape_mesh(g::CADGeometry) = g.mesh
_shape_mesh(m::TriangleMesh) = m
_shape_mesh(shape) = nothing

# The unit normal of the surface where a link crosses it, at the point `xw` (the sign is arbitrary). From the
# triangle crossed by the link for a mesh, from the gradient of the signed distance otherwise.
function _surface_normal(links::MeshLinks, I, cq, xw)
    k = _link_triangle(links, I, cq)
    k == 0 && return nothing
    a, b, c = links.triangles[k]
    n = _cross(b - a, c - a)
    return n / sqrt(sdot(n, n))
end

function _surface_normal(shape::AbstractShape{D}, h, xw::SVector{D,Float64}) where {D}
    ε = 1e-4 * h
    g = SVector{D,Float64}(ntuple(Val(D)) do a
        e = SVector{D,Float64}(ntuple(b -> Float64(a == b), Val(D)))
        (Float64(sdf(shape, xw + ε * e)) - Float64(sdf(shape, xw - ε * e))) / 2ε
    end)
    l = sqrt(sdot(g, g))
    return l > 0 && isfinite(l) ? g / l : nothing
end

# The region index of each opening given by name (`0` for openings given by a function)
function _opening_regions(list, shape)
    return map(list) do (key, _)
        key isa String || return 0
        shape isa CADGeometry || throw(ArgumentError(
            "the opening $(repr(key)) is given by name, which needs a CAD geometry (read_geometry) as shape; " *
            "for other shapes give the opening as a function of the point"))
        r = region(shape, key)
        r.kind in (:inlet, :outlet) || throw(ArgumentError(
            "region \"$(r.name)\" is of kind $(r.kind); an opening must be a region of kind inlet or outlet"))
        findfirst(x -> x === r, shape.regions)
    end
end

# The openings per link (`LinkOpenings`, on the host).
#
# A link from a fluid node `I` in the direction of its upstream solid node crosses the surface at
# `x_w = x_I - d c_q h`, with the distance `d` of `hits` (double precision, not rounded to `T`). It belongs
# to an opening given by name if the triangle it crosses first is in that region (the rule of `wall_links`,
# including its fallback to the nearest triangle for a link that crosses none), and to an opening given by
# a function if it crosses the surface and the function returns `true` at `x_w`. A link that belongs to two
# openings is an error. Links into walls added with `solid` belong to no opening. Links leaving
# open-boundary nodes (`velocity_bc`, `density_bc`) must not belong to an opening.
function _link_openings(::Type{T}, openings, shape, grid, flags::Array{UInt8,D}, usersolid, hits::Dict,
                        lattice::AbstractLattice{D,Q}) where {T,D,Q}
    list = _opening_list(openings)
    rids = _opening_regions(list, shape)
    sz = size(flags)
    mesh = _shape_mesh(shape)
    needlinks = any(!iszero, rids) || any(((_, o),) -> o isa PressureOpening, list)
    links = mesh === nothing || !needlinks ? nothing : MeshLinks(mesh, grid, flags .== SOLID)
    owner = any(!iszero, rids) ? _triangle_regions(shape) : nothing
    c, w = velocities(lattice), weights(lattice, Float64)
    normal = zeros(T, sz..., D)
    h = Float64(grid.spacing)
    value = zeros(T, sz..., Q)
    kind = fill(WALL_LINK, sz..., Q)
    counts = zeros(Int, length(list))
    for I in CartesianIndices(flags)
        flags[I] == SOLID && continue
        x = SVector{D,Float64}(position(grid, I))
        for q in 2:Q
            J = upstream(I, c[q], sz)
            flags[J] == SOLID || continue
            usersolid !== nothing && usersolid[J] && continue
            d = get(hits, (I, q), nothing)
            ## a link that crosses no surface (halfway bounce-back) is at the middle of the link
            xw = x - ((d === nothing ? 0.5 : d) * h) * SVector{D,Float64}(c[q])
            rid = 0
            if owner !== nothing
                kt = _link_triangle(links, I, c[q])
                rid = kt == 0 ? 0 : owner[kt]
            end
            k = 0
            for (n, (key, _)) in enumerate(list)
                hit = key isa String ? rid == rids[n] : d !== nothing && Bool(key(xw))
                hit || continue
                k == 0 || throw(ArgumentError(
                    "the link from node $(Tuple(I)) crossing the surface at $(Tuple(xw)) belongs to two openings, " *
                    "$(_opening_label(list[k][1])) and $(_opening_label(key))"))
                k = n
            end
            k == 0 && continue
            flags[I] == FLUID || throw(ArgumentError(
                "open-boundary node $(Tuple(I)) (velocity_bc, density_bc) has a link that crosses the " *
                "$(_opening_label(list[k][1])); an opening must not touch open-boundary nodes"))
            o = list[k][2]
            kind[I, q] = _link_kind(o)
            value[I, q] = T(_link_value(o, xw, c[q], w[q]))
            counts[k] += 1
            if o isa PressureOpening
                nl = links === nothing ? _surface_normal(shape, h, xw) : _surface_normal(links, I, c[q], xw)
                nl === nothing && throw(ArgumentError(
                    "the normal of the surface could not be found where the link from node $(Tuple(I)) crosses " *
                    "the $(_opening_label(list[k][1]))"))
                ## orient towards the fluid (along c_q, which points into the fluid) and accumulate per node
                nl = sdot(nl, SVector{D,Float64}(c[q])) < 0 ? -nl : nl
                for a in 1:D
                    normal[I, a] += T(nl[a])
                end
            end
        end
    end
    for (n, (key, _)) in enumerate(list)
        counts[n] > 0 || throw(ArgumentError(
            "no link of the lattice crosses the $(_opening_label(key)); the opening may be too small for the " *
            "lattice spacing, or the function never returns true on the surface"))
    end
    for I in CartesianIndices(flags)
        l = sqrt(sum(abs2, @view normal[I, :]))
        l > 0 && (normal[I, :] ./= l)
    end
    return LinkOpenings(value, kind, normal)
end

export VelocityOpening
