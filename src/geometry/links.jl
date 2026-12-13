# Intersections of lattice links with a triangle mesh. Gives the wall distances of interpolated
# bounce-back from a mesh.
#
# To avoid brute force, triangles are binned into the lattice cells. The link (segment) from node I to
# its neighbour J passes only through the cells of I and J (cubes of side h centered on the nodes), so
# only the triangles touching those two cells need to be checked. Only cells facing a wall get bins.

"""
    segment_triangle(o, d, a, b, c)

The `t` of the intersection of the segment `o + t d` (`0 ≤ t ≤ 1`) with the triangle `a b c`, or `Inf`
if they do not intersect. The test is slightly widened so that segments grazing an edge or a vertex
are not missed (Möller-Trumbore algorithm).
The tolerance on `t` is chosen larger than the rounding error when a node lies exactly on a face with a
single-precision lattice or mesh (about 1e-7 of the link length).
"""
@inline function segment_triangle(o::SVector{3,Float64}, d::SVector{3,Float64},
                                  a::SVector{3,Float64}, b::SVector{3,Float64},
                                  c::SVector{3,Float64})
    tol, ttol = 1e-9, 1e-5
    e1, e2 = b - a, c - a
    p = _cross(d, e2)
    det = sdot(e1, p)
    ## the segment is parallel to the plane of the triangle (or the triangle is degenerate)
    abs(det) <= 1e-14 * sqrt(sdot(e1, e1) * sdot(e2, e2) * sdot(d, d)) && return Inf
    s = o - a
    u = sdot(s, p) / det
    (u < -tol || u > 1 + tol) && return Inf
    r = _cross(s, e1)
    v = sdot(d, r) / det
    (v < -tol || u + v > 1 + tol) && return Inf
    t = sdot(e2, r) / det
    (t < -ttol || t > 1 + ttol) && return Inf
    return clamp(t, 0.0, 1.0)
end

"""
    MeshLinks(mesh, grid, solid)

An index for finding intersections of links with a mesh. `solid` is an array marking the solid nodes;
triangles are binned only into cells where solid and fluid nodes are neighbours.

`links(I, c)` returns the fraction (`0`–`1`) of one link, going from node `I` in direction `c`, at
which the link first crosses a face of the mesh, or `2` if it does not. Links that leave the domain
wrap around periodically and cross faces of the mesh at the opposite end.
"""
struct MeshLinks{G<:Grid{3}}
    triangles::Vector{NTuple{3,SVector{3,Float64}}}
    bins::Dict{Int,Vector{Int32}}
    grid::G
end

function MeshLinks(mesh::TriangleMesh, grid::Grid{3}, solid::AbstractArray{Bool,3})
    dims = size(grid)
    size(solid) == dims ||
        throw(ArgumentError("the size of solid $(size(solid)) does not match the lattice $dims"))
    origin, h = SVector{3,Float64}(grid.origin), Float64(grid.spacing)
    triangles = [ntuple(k -> SVector{3,Float64}(mesh.vertices[f[k]]), 3) for f in mesh.faces]
    ## cells facing a wall: some node in the surrounding 3×3×3 differs from this one in being solid
    R = CartesianIndices(solid)
    near = falses(dims)
    one3 = CartesianIndex(1, 1, 1)
    for I in R
        s = solid[I]
        ## wrap around periodically at the ends of the domain (as for the links in simulation.jl)
        for O in -one3:one3
            if solid[CartesianIndex(mod1.(Tuple(I + O), dims))] != s
                near[I] = true
                break
            end
        end
    end
    bins = Dict{Int,Vector{Int32}}()
    L = LinearIndices(solid)
    pad = 1e-9
    for (k, (a, b, c)) in enumerate(triangles)
        lo = (min.(a, b, c) .- origin) ./ h
        hi = (max.(a, b, c) .- origin) ./ h
        ## cell i spans [i-1, i]. A triangle on a cell boundary goes into the cells on both sides
        r = ntuple(3) do d
            max(1, floor(Int, lo[d] - pad) + 1):min(dims[d], floor(Int, hi[d] + pad) + 1)
        end
        for I in CartesianIndices(r)
            near[I] && push!(get!(() -> Int32[], bins, L[I]), Int32(k))
        end
    end
    return MeshLinks(triangles, bins, grid)
end

function (m::MeshLinks)(I::CartesianIndex{3}, c::SVector{3,<:Integer})
    dims = size(m.grid)
    h = Float64(m.grid.spacing)
    ## node coordinates are computed in the precision of the lattice, as in voxelization (solid_mask)
    o = SVector{3,Float64}(position(m.grid, I))
    d = SVector{3,Float64}(c) .* h
    t = _first_hit(m, I, o, d, Inf)
    ## the neighbouring cell. If it lies outside the domain, wrap around periodically and shift the
    ## segment by the size of the domain instead
    J = Tuple(I) .+ Tuple(c)
    Jw = mod1.(J, dims)
    shift = SVector{3,Float64}(Jw .- J) .* h
    t = _first_hit(m, CartesianIndex(Jw), o + shift, d, t)
    return isfinite(t) ? t : 2.0
end

function _first_hit(m::MeshLinks, I::CartesianIndex{3}, o, d, t)
    list = get(m.bins, LinearIndices(size(m.grid))[I], nothing)
    list === nothing && return t
    for k in list
        a, b, c = m.triangles[k]
        t = min(t, segment_triangle(o, d, a, b, c))
    end
    return t
end

# Build a function that returns wall distances (used by `_wall_distances` in simulation.jl).
# The function takes `(I, x, c)` and returns the distance fraction for the link from node `I` (at
# position `x`) in direction `c`.
_link_caster(shape::AbstractShape, grid::Grid, solid) =
    (I, x, c) -> wall_distance(shape, x, c, grid.spacing)

function _link_caster(mesh::TriangleMesh, grid::Grid{3}, solid)
    links = MeshLinks(mesh, grid, solid)
    return (I, x, c) -> links(I, c)
end

_link_caster(g::CADGeometry, grid::Grid{3}, solid) = _link_caster(g.mesh, grid, solid)
