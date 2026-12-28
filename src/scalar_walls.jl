# The links of a `ScalarField` through the walls of a shape (SDF, triangle mesh or CAD geometry): distances and
# normals, found on the host. The scheme that uses them is in scalar.jl (`interpolated_wall_term`).
#
# The rules for the distances are those of the flow (`_wall_distances` in simulation.jl), on the lattice of the
# scalar: a link that finds no surface (a wall given by `solid`, a link of an SDF shape across the periodic edge)
# is a halfway link, and where a solid node belongs to the shape and to `solid` the nearer wall counts.

# The grid of `shape`, checked (as in `Simulation`)
function _scalar_shape_grid(shape, grid, sz::NTuple{D,Int}) where {D}
    if shape === nothing
        grid === nothing || throw(ArgumentError("grid must be given together with shape"))
        return nothing
    end
    shape isa Union{AbstractShape,TriangleMesh,CADGeometry} || throw(ArgumentError(
        "shape must be a shape (Sphere, Box, …), a triangle mesh or a CAD geometry, got $(typeof(shape))"))
    shape isa AbstractShape && !(shape isa AbstractShape{D}) &&
        throw(ArgumentError("the dimension of shape does not match the lattice dimension $D"))
    shape isa AbstractShape || D == 3 || throw(ArgumentError("mesh shapes can only be used with a 3D lattice"))
    grid = grid === nothing ? Grid(sz) : grid
    grid isa Grid{D} && size(grid) == sz ||
        throw(ArgumentError("grid must be a Grid of the size $sz of the lattice"))
    return grid
end

_spacing(grid::Grid) = grid.spacing

# How far two distances of the same link may differ (rounding, single precision of the flow or of a mesh)
const WALL_DISTANCE_TOLERANCE = 1e-3
# Whether a halfway wall of `solid` lies before the surface of the shape at the distance `d`. The margin is only for
# rounding: a surface at the middle of a link may come out just above 1/2
_beyond_halfway(d) = d > 0.5 + 1e-6

# The links, checked: some link has to cross the surface. (Without links but with crossings, the halfway walls of
# `solid` lie before the whole surface.)
function _crossing_links(links::ScalarWallLinks, crossed::Bool)
    crossed || throw(ArgumentError(
        "no link from a fluid node crosses the surface of shape (is it outside of the lattice, or inside other solid nodes?)"))
    return links
end

# For a field of the flow `sim`: the shape must fit its solid nodes, and its wall distances if it has any.
# Returns `(links, crossed)`, `crossed` telling whether any link crosses the surface.
# On the local window of a distributed run, `grid` is a `WindowGrid`, only the links of the nodes `owned` by the rank are
# found (the others are never used) and `label` gives the global indices for the messages.
function _scalar_wall_links(sim::Simulation{D,<:Any,T}, lattice::AbstractLattice{D}, shape, grid, flags::Array{UInt8,D},
                            spec, owned::CartesianIndices{D} = CartesianIndices(flags), label = Tuple) where {D,T}
    _check_wall_flow(sim)
    I = findfirst(_shape_mask(shape, grid) .& (flags .!= SOLID))
    I === nothing || throw(ArgumentError(
        "the node $(label(I)) lies inside shape but is not solid in the Simulation; give the shape (and grid) that " *
        "the Simulation was built with, or its solid_mask as solid"))
    isempty(sim.qw) && return _scalar_wall_links(T, lattice, shape, grid, flags, spec, (I, J, q, d) -> false, owned)
    ## The flow has distances of its own. Where it has 1/2 and the shape is farther (or not met at all), the solid node
    ## also belongs to `solid` of the Simulation, whose halfway wall is the nearer one
    qw = Array(sim.qw)
    cf, cs = velocities(sim.lattice), velocities(lattice)
    flowdir = [findfirst(==(c), cf) for c in cs]
    ## For links in directions the flow does not have (D3Q27 with a flow on D3Q19): a solid node belongs to `solid` if
    ## a link of the flow into it stops halfway, before the surface
    covered = falses(size(flags))
    if any(isnothing, flowdir)
        crossing = _wall_crossing(shape, grid, flags .== SOLID)
        inshape = _shape_mask(shape, grid)
        for I in CartesianIndices(flags), q in 2:length(cf)
            flags[I] == SOLID && continue
            J = upstream(I, cf[q], size(flags))
            flags[J] == SOLID && qw[I, q] == 0.5 && !covered[J] || continue
            hit = crossing(I, -cf[q], inshape[J])
            covered[J] = hit !== nothing && _beyond_halfway(first(hit))
        end
    end
    return _scalar_wall_links(T, lattice, shape, grid, flags, spec, function (I, J, q, d)
        qf = flowdir[q]
        qf === nothing && return covered[J] && _beyond_halfway(d)
        df = Float64(qw[I, qf])
        df == 0.5 && _beyond_halfway(d) && return true
        abs(df - d) < WALL_DISTANCE_TOLERANCE || throw(ArgumentError(
            "the wall distance of shape at the node $(label(I)) is not that of the Simulation " *
            "($(d > 1 ? "no crossing" : d) and $df); give the " *
            "shape and grid the Simulation was built with"))
        return false
    end, owned)
end

# The links on the host, as `(links, crossed)`. `ishalfway(I, J, q, d)` tells whether a wall of `solid` lies before the
# shape (`d = 2` for a link that does not meet the surface; the result is not used then)
function _scalar_wall_links(::Type{T}, lattice::AbstractLattice{D,Q}, shape, grid, flags::Array{UInt8,D},
                            spec, ishalfway::F, owned::CartesianIndices{D} = CartesianIndices(flags)) where {T,D,Q,F}
    c, w = velocities(lattice), weights(lattice, T)
    sz = size(flags)
    length(flags) <= typemax(Int32) || throw(ArgumentError("the lattice is too large for interpolated walls of a ScalarField"))
    L = LinearIndices(flags)
    crossing = _wall_crossing(shape, grid, flags .== SOLID)
    inshape = _shape_mask(shape, grid)
    ## (distance, |c·n|) of every link into a solid node of the shape
    found = Dict{Tuple{Int,Int},Tuple{T,T}}()
    order = Tuple{CartesianIndex{D},Int}[]
    crossed = false
    ## A link from outside of an open node follows the condition of that node, not that of the wall
    fromoutside(I, q) = spec.normal[I] != 0 && sum(c[q] .* c[spec.normal[I]]) > 0
    for I in owned
        flags[I] == SOLID && continue
        for q in 2:Q
            J = upstream(I, c[q], sz)
            flags[J] == SOLID && !fromoutside(I, q) || continue
            hit = crossing(I, -c[q], inshape[J])
            crossed |= hit !== nothing
            d, p = hit === nothing ? (2.0, 1.0) : hit
            (ishalfway(I, J, q, d) || hit === nothing) && continue
            found[(L[I], q)] = (T(d), T(p))
            push!(order, (I, q))
        end
    end
    n = length(order)
    node, solid, far, dir = (Vector{Int32}(undef, n) for _ in 1:4)
    W, d, p, dfar, pfar = (Vector{T}(undef, n) for _ in 1:5)
    for (k, (I, q)) in enumerate(order)
        qb = opposite(q)
        node[k], solid[k], dir[k] = L[I], L[upstream(I, c[q], sz)], q
        far[k] = fromoutside(I, qb) ? L[I] : L[upstream(I, c[qb], sz)]
        W[k] = 2 * w[q]
        d[k], p[k] = found[(L[I], q)]
        dfar[k], pfar[k] = get(found, (L[I], qb), (T(0.5), one(T)))
    end
    return ScalarWallLinks(node, solid, far, dir, W, d, p, dfar, pfar), crossed
end

# A function `(I, c, inshape) -> (d, |c·n|)` or `nothing`: the fraction `d` of the link from the fluid node `I` in
# direction `c` at which it meets the wall, and the projection on the unit normal `n` of the wall there. `inshape`
# tells whether the solid node at the end of the link belongs to the shape. `grid` can also be the `WindowGrid` of a
# distributed run.
function _wall_crossing(shape::AbstractShape{D}, grid, solid) where {D}
    spacing = _spacing(grid)
    h = Float64(spacing)
    return function (I, c, inshape)
        x = position(grid, I)
        d = Float64(wall_distance(shape, x, c, spacing))
        d <= 1 || return nothing
        ## The gradient of the signed distance (which need not have unit length), by central differences
        x0, ε = SVector{D,Float64}(x) + (d * h) * SVector{D,Float64}(c), 1e-5 * h
        ∇ = SVector{D,Float64}(ntuple(Val(D)) do a
            e = SVector{D,Float64}(ntuple(b -> ε * (a == b), Val(D)))
            Float64(sdf(shape, x0 + e)) - Float64(sdf(shape, x0 - e))
        end)
        return d, _projection(c, ∇)
    end
end

_wall_crossing(g::CADGeometry, grid::Grid{3}, solid) = _wall_crossing(g.mesh, grid, solid)
function _wall_crossing(mesh::TriangleMesh, grid::Grid{3}, solid)
    links = MeshLinks(mesh, grid, solid)
    return function (I, c, inshape)
        d, k = _link_hit(links, I, c)
        if k == 0
            ## No triangle on the link, but the solid node is one of the mesh (the voxelization and the link test
            ## differ by rounding): a halfway wall, as in the flow, with the normal of the nearest triangle
            inshape || return nothing
            d, k = 0.5, _nearest_triangle(links, I, c)
            k == 0 && return nothing
        end
        a, b, e = links.triangles[k]
        return d, _projection(c, _cross(b - a, e - a))
    end
end

# |c·n| for the normal along `v`. A normal that cannot be found (`v = 0`, on a crease of the shape) is taken along
# the link
function _projection(c::SVector{D}, v::SVector{D,Float64}) where {D}
    cf, len = SVector{D,Float64}(c), _norm(v)
    return len > 0 && isfinite(len) ? abs(sdot(cf, v)) / len : _norm(cf)
end
