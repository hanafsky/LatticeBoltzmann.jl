# The force on a named region of a CAD geometry. Each wall link (a link from a fluid node to a solid
# node) is labelled with the region of the triangle it crosses first, and the momentum exchange of
# `wall_force` is summed over the links of one region.

"""
    WallLinks

The wall links of one region of a CAD geometry, built by [`wall_links`](@ref) and passed to
[`wall_force`](@ref). It holds the region name, the size of the lattice, and for each fluid node with a
link into the region, the node and the set of its link directions (as a bit mask). Building it is the
expensive part of a force evaluation by name, so build it once and reuse it.
"""
struct WallLinks{D}
    name::String
    dims::NTuple{D,Int}
    nq::Int
    nodes::Vector{CartesianIndex{D}}
    ## bit `q - 1` of `dirs[n]` is set when the link from `nodes[n]` to its upstream node in direction
    ## `q` (that is, towards `nodes[n] - c[q]`) belongs to the region
    dirs::Vector{UInt32}
end

Base.length(w::WallLinks) = sum(count_ones, w.dirs; init = 0)
Base.show(io::IO, w::WallLinks) =
    print(io, "WallLinks(", repr(w.name), ", ", length(w), " links from ", length(w.nodes), " fluid nodes)")

# The region (index into `g.regions`) of each triangle of `g.mesh`. `read_geometry` appends the triangles
# region by region, in the order of `g.regions`.
function _triangle_regions(g::CADGeometry)
    owner = reduce(vcat, (fill(k, length(r.mesh.faces)) for (k, r) in enumerate(g.regions)))
    length(owner) == length(g.mesh.faces) ||
        throw(ArgumentError("the regions of the geometry do not add up to its mesh"))
    return owner
end

# The triangle that the link from node `I` in direction `c` crosses first (as `MeshLinks(I, c)` finds it,
# with the same bins and tolerances), or `0` if it crosses none.
function _hit_triangle(m::MeshLinks, I::CartesianIndex{3}, c::SVector{3,<:Integer})
    dims = size(m.grid)
    h = Float64(m.grid.spacing)
    o = SVector{3,Float64}(position(m.grid, I))
    d = SVector{3,Float64}(c) .* h
    J = Tuple(I) .+ Tuple(c)
    Jw = mod1.(J, dims)
    shift = SVector{3,Float64}(Jw .- J) .* h
    t, k = Inf, 0
    for (K, oo) in ((I, o), (CartesianIndex(Jw), o + shift))
        list = get(m.bins, LinearIndices(dims)[K], nothing)
        list === nothing && continue
        for kk in list
            a, b, cc = m.triangles[kk]
            s = segment_triangle(oo, d, a, b, cc)
            if s < t
                t, k = s, Int(kk)
            end
        end
    end
    return k
end

# The triangle nearest to the midpoint of the link from node `I` in direction `c`, among the triangles
# binned in the cells of the two ends of the link, or `0` if there are none. Used for links that cross no
# triangle (a solid node that the voxelization and the link test classify differently by rounding).
function _nearest_triangle(m::MeshLinks, I::CartesianIndex{3}, c::SVector{3,<:Integer})
    dims = size(m.grid)
    h = Float64(m.grid.spacing)
    p = SVector{3,Float64}(position(m.grid, I)) + SVector{3,Float64}(c) .* (h / 2)
    J = Tuple(I) .+ Tuple(c)
    Jw = mod1.(J, dims)
    shift = SVector{3,Float64}(Jw .- J) .* h
    best, k = Inf, 0
    for (K, pp) in ((I, p), (CartesianIndex(Jw), p + shift))
        list = get(m.bins, LinearIndices(dims)[K], nothing)
        list === nothing && continue
        for kk in list
            a, b, cc = m.triangles[kk]
            s = _point_triangle_distance2(pp, a, b, cc)
            if s < best
                best, k = s, Int(kk)
            end
        end
    end
    return k
end

# Squared distance from point `p` to triangle `a b c` (Ericson, Real-Time Collision Detection, 5.1.5).
function _point_triangle_distance2(p, a, b, c)
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = sdot(ab, ap), sdot(ac, ap)
    (d1 <= 0 && d2 <= 0) && return sdot(ap, ap)
    bp = p - b
    d3, d4 = sdot(ab, bp), sdot(ac, bp)
    (d3 >= 0 && d4 <= d3) && return sdot(bp, bp)
    vc = d1 * d4 - d3 * d2
    if vc <= 0 && d1 >= 0 && d3 <= 0
        q = a + (d1 / (d1 - d3)) * ab
        return sdot(p - q, p - q)
    end
    cp = p - c
    d5, d6 = sdot(ab, cp), sdot(ac, cp)
    (d6 >= 0 && d5 <= d6) && return sdot(cp, cp)
    vb = d5 * d2 - d1 * d6
    if vb <= 0 && d2 >= 0 && d6 <= 0
        q = a + (d2 / (d2 - d6)) * ac
        return sdot(p - q, p - q)
    end
    va = d3 * d6 - d5 * d4
    if va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0
        q = b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (c - b)
        return sdot(p - q, p - q)
    end
    den = 1 / (va + vb + vc)
    q = a + ab * (vb * den) + ac * (vc * den)
    return sdot(p - q, p - q)
end

"""
    wall_links(sim, geometry, grid, name)

The wall links of the region `name` of a CAD geometry ([`read_geometry`](@ref)), for
[`wall_force`](@ref). `grid` is the lattice the simulation was built on (the `grid` passed to
[`Simulation`](@ref) with `shape = geometry`, or used for `solid_mask(geometry, grid)`).

A wall link goes from a fluid node to a solid node. It belongs to the region of the triangle of the mesh
that it crosses first, going from the fluid node, which is the triangle that sets its wall distance in
interpolated bounce-back. The same rule is used for halfway bounce-back (`interpolated = false`, or
solid nodes from `solid_mask`), so the links of a region do not depend on the wall treatment. A link that
crosses no triangle (a node classified differently by the voxelization and the link test, by rounding)
takes the region of the nearest triangle to its midpoint. Links into solid nodes away from the mesh
(walls added with the `solid` keyword) belong to no region.

The region must be of kind `wall`; open boundaries (`inlet`, `outlet`) carry no wall force. It is an
error if no link of the simulation belongs to the region (the region is too small for the lattice, or
`grid` is not the lattice of the simulation).

The links are found on the host from the solid nodes of `sim`, once; the result can be reused for every
force evaluation of the same simulation. 3D only, as are CAD geometries.
"""
function wall_links(sim::Simulation{D,Q}, g::CADGeometry, grid::Grid, name::AbstractString) where {D,Q}
    D == 3 || throw(ArgumentError("wall_links needs a 3D simulation (CAD geometries are 3D)"))
    grid isa Grid{3} || throw(ArgumentError("grid must be a 3D Grid"))
    flags = Array(sim.flags)
    size(grid) == size(flags) || throw(ArgumentError(
        "the size of grid $(size(grid)) does not match the simulation $(size(flags))"))
    target = findfirst(r -> lowercase(r.name) == lowercase(name), g.regions)
    r = region(g, name)                 # throws for an unknown name, listing the available ones
    r.kind === :wall || throw(ArgumentError(
        "region \"$(r.name)\" is of kind $(r.kind), not wall; forces are only evaluated on wall regions " *
        "(wall regions: " * join((x.name for x in g.regions if x.kind === :wall), ", ") * ")"))
    owner = _triangle_regions(g)
    links = MeshLinks(g.mesh, grid, flags .== SOLID)
    c = velocities(sim.lattice)
    sz = size(flags)
    nodes, dirs = CartesianIndex{3}[], UInt32[]
    for I in CartesianIndices(flags)
        flags[I] == FLUID || continue
        bits = zero(UInt32)
        for q in 2:Q
            J = upstream(I, c[q], sz)
            flags[J] == SOLID || continue
            ## the link from I towards J goes in direction -c[q]
            k = _hit_triangle(links, I, -c[q])
            k == 0 && (k = _nearest_triangle(links, I, -c[q]))
            (k != 0 && owner[k] == target) && (bits |= one(UInt32) << (q - 1))
        end
        if bits != 0
            push!(nodes, I)
            push!(dirs, bits)
        end
    end
    isempty(nodes) && throw(ArgumentError(
        "no wall link of the simulation belongs to region \"$(r.name)\"; the region may be too small " *
        "for the lattice spacing, or grid is not the lattice the simulation was built on"))
    return WallLinks{3}(r.name, sz, Q, nodes, dirs)
end

"""
    wall_force(sim, links::WallLinks)
    wall_force(sim, geometry, grid, name)

Force exerted by the fluid on the region `name` of a CAD geometry (lattice units, momentum per step).
The links of the region come from [`wall_links`](@ref); the second form builds them on every call, so
build them once with `wall_links` when the force is evaluated repeatedly.

The force is the momentum exchange of `wall_force(sim, body)`, summed over the links of the region only.
The links of a region are found by the surface they cross, not by the solid node they end on, so
regions that share solid nodes (a body touching a wall, two bodies closer than a lattice spacing) are
still separated. For a closed body surrounded by fluid, the result equals `wall_force(sim, body)` with
`body` the solid nodes of that body, and the forces on all wall regions add up to the force on all solid
nodes (as long as no link crosses an open boundary).

The same conditions as for `wall_force(sim, body)` apply: stationary walls, `streaming = TwoGrid()`, and
links leaving open-boundary nodes are not counted. The distributions are copied to the host.
"""
function wall_force(sim::Simulation{D,Q}, w::WallLinks) where {D,Q}
    sim.streaming isa TwoGrid ||
        throw(ArgumentError("wall_force is only available with streaming = TwoGrid()"))
    sim.moving_walls && throw(ArgumentError("wall_force is only available when the walls are stationary"))
    (w.dims == size(sim.flags) && w.nq == Q) || throw(ArgumentError(
        "the wall links of region \"$(w.name)\" were built for another lattice ($(w.dims), Q = $(w.nq))"))
    f, flags, qw = Array(sim.f), Array(sim.flags), Array(sim.qw)
    return _wall_force_links(f, flags, qw, sim.lattice, w)
end

wall_force(sim::Simulation, g::CADGeometry, grid::Grid, name::AbstractString) =
    wall_force(sim, wall_links(sim, g, grid, name))

# The momentum exchange of `_wall_force` (simulation.jl) over the links of `w`. The nodes are in the order
# of `CartesianIndices` and the directions ascending, as in `_wall_force`, so for the same set of links the
# sum is the same to the last bit.
function _wall_force_links(f::Array{T}, flags::Array{UInt8,D}, qw::Array{T}, lat::AbstractLattice{D,Q},
                           w::WallLinks{D}) where {T,D,Q}
    c = velocities(lat)
    sz = size(flags)
    F = zero(SVector{D,Float64})
    for (I, bits) in zip(w.nodes, w.dirs)
        flags[I] == FLUID || throw(ArgumentError(
            "the wall links of region \"$(w.name)\" do not match the solid nodes of the simulation"))
        fl = isempty(qw) ? pull(f, flags, lat, I) : pull_interpolated(f, flags, qw, lat, I)
        for q in 2:Q
            (bits >> (q - 1)) & one(UInt32) == one(UInt32) || continue
            flags[upstream(I, c[q], sz)] == SOLID || throw(ArgumentError(
                "the wall links of region \"$(w.name)\" do not match the solid nodes of the simulation"))
            o = opposite(q)
            F += (Float64(f[I, o]) + Float64(fl[q])) * SVector{D,Float64}(c[o])
        end
    end
    return F
end

export WallLinks, wall_links
