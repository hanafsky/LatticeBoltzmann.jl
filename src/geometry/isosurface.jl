# Closed triangle meshes of the level sets of node fields (issue #52). The way back from a topology or
# shape optimization to CAD: contour the design on the lattice, write the mesh with `write_stl`, and
# read it in build123d (python/examples/optimized_to_cad.py).
#
# The field is interpolated linearly on tetrahedra (marching tetrahedra), not trilinearly on cubes
# (marching cubes). Every cube of the node lattice is split into the same six tetrahedra along its main
# diagonal (the Kuhn split: one tetrahedron per order in which the three axes are stepped). Two
# neighbouring cubes then split their shared face along the same diagonal, so the piecewise linear field
# is continuous and its level set has no ambiguous cases. Each crossing vertex is identified by the
# lattice edge it lies on (a pair of node indices), not by its coordinates, so the triangles of
# neighbouring tetrahedra share vertices exactly and the mesh is closed by construction.
#
# The region is clipped by the box of the domain (`origin` to `origin + dims * spacing`): a layer of
# nodes on each face of the box repeats the values of the outermost nodes, and where the region reaches
# a face, the face itself is covered by "caps", the parts of the face triangles that lie inside. The
# face triangles are the faces of the outer tetrahedra, so the caps meet the level set without gaps.
# A 2D field is extruded the same way: two layers of the field at `zmin` and `zmax`, capped at both ends.

# A crossing vertex is kept at least this fraction of the edge away from either end, so that two
# vertices never coincide (a node lying exactly on the level would otherwise give zero-area triangles and
# vertices that merge when the STL is read back). It moves the surface by at most 1% of an edge.
const _ISO_MARGIN = 0.01

# the six tetrahedra of the Kuhn split, as corner offsets of the unit cube
const _KUHN_TETS = let tets = NTuple{4,NTuple{3,Int}}[]
    for p in ((1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1))
        c = [0, 0, 0]
        corners = NTuple{3,Int}[(0, 0, 0)]
        for a in p
            c[a] = 1
            push!(corners, (c[1], c[2], c[3]))
        end
        push!(tets, Tuple(corners))
    end
    Tuple(tets)
end

"""
    isosurface(field, grid; level = 0.5, inside = :above, extrude = nothing) -> TriangleMesh
    isosurface(shape::AbstractShape, grid; extrude = nothing) -> TriangleMesh
    isosurface(design::TopologyDesign, γ, sim; grid = Grid(size(sim)), phase = :fluid,
               filtered = true, extrude = nothing) -> TriangleMesh

A closed triangle mesh (a [`TriangleMesh`](@ref)) of the region where the node field `field` lies
above `level` (`inside = :above`) or below it (`inside = :below`). The node values sit at
`position(grid, I)` (the cell centers) and are interpolated linearly between nodes (on the six
tetrahedra of each cube of nodes, so the mesh is closed and consistently oriented with outward normals:
[`iswatertight`](@ref) holds by construction). Write it with [`write_stl`](@ref) to take it into CAD.

- Coordinates are physical: the mesh lies in the box of the domain, from `grid.origin` to
  `grid.origin + dims * grid.spacing`. Where the region reaches the edge of the domain, it is cut off
  by the faces of the box (the outermost node values are taken as constant up to the face), so the
  mesh is closed there too. Pad `field` with outside values to keep the region off the faces.
- A node is inside the mesh exactly when its value is strictly beyond `level`
  (`solid_mask(mesh, grid)` on the same 3D grid returns those nodes; a node exactly at `level` is
  outside). Between nodes, the surface passes where the linear interpolation equals `level`, except
  that each vertex is kept at least 1% of its lattice edge away from the nodes at the ends of the
  edge, so that no two vertices coincide. This holds in single precision too (binary STL) as long as
  the coordinates are resolved to well below 1% of the spacing in `Float32` (`|x|` up to about `10⁴`
  spacings); a warning is printed if rounding to `Float32` merges vertices.
- If no node is inside, the mesh is empty (no faces; [`iswatertight`](@ref) is `false` for it).
- A 2D field (with a `Grid{2}`) needs `extrude = (zmin, zmax)`: the region is extruded along `z` into a
  slab with flat caps at `zmin` and `zmax`.
- Thin parts and features smaller than the lattice spacing are lost, and a smooth surface comes out
  faceted at the scale of the lattice spacing. The mesh has a few triangles per lattice cell on the
  surface (marching tetrahedra makes about twice as many as marching cubes).

The second form contours a shape (an SDF, such as a [`FourierShape`](@ref) from a shape optimization)
sampled at the nodes of `grid`: the mesh encloses the solid (`sdf < 0`). Use a finer `grid` than the
flow simulation for a smoother mesh.

The third form contours the result `γ` of a topology optimization ([`topology_optimize!`](@ref)) on the
lattice of `sim`. `phase = :fluid` encloses the fluid (to subtract from a block in CAD, or to read
back with `interior = "fluid"`), `phase = :solid` the solid. Inside the design domain it uses the
filtered density (`filtered = true`, [`filtered_density`](@ref)) at the level `design.η`, which gives
the same nodes as the physical density at the threshold of the projection but a smoother surface,
since the filtered field changes more slowly; `filtered = false` contours
[`physical_density`](@ref) at `heaviside_projection(design.η, design.β, design.η)` instead.
Nodes exactly at the threshold count as solid, so the meshes of the two phases are complementary.
Nodes fixed by `fluid` or `solid` of the design count as fluid or solid, and so do the nodes outside
the design domain: solid nodes of `sim` (`issolid(sim)`) as solid, the others (open-boundary
nodes) as fluid. `grid` gives the physical coordinates of the lattice.

# Example

```julia
mesh = isosurface(design, γ, sim; extrude = (0.0, 10.0))   # a 2D design, 10 lattice units thick
iswatertight(mesh)                                        # true
write_stl("channel.stl", mesh)
```
"""
function isosurface(field::AbstractArray{<:Real,3}, grid::Grid{3,T}; level::Real = 0.5,
                    inside::Symbol = :above, extrude = nothing) where {T}
    extrude === nothing ||
        throw(ArgumentError("extrude is only for a 2D field; a 3D field is contoured as it is"))
    s = _signed_field(field, grid, level, inside)
    n1, n2, n3 = grid.dims
    padded = [s[clamp(i - 1, 1, n1), clamp(j - 1, 1, n2), clamp(k - 1, 1, n3)]
              for i in 1:n1+2, j in 1:n2+2, k in 1:n3+2]
    return _isosurface(padded, ntuple(d -> _face_coordinates(grid, d), 3))
end

function isosurface(field::AbstractMatrix{<:Real}, grid::Grid{2,T}; level::Real = 0.5,
                    inside::Symbol = :above, extrude = nothing) where {T}
    extrude === nothing && throw(ArgumentError(
        "a 2D field needs extrude = (zmin, zmax), the range in z of the extruded slab"))
    length(extrude) == 2 || throw(ArgumentError("extrude must be a pair (zmin, zmax): $extrude"))
    zmin, zmax = T(extrude[1]), T(extrude[2])
    isfinite(zmin) && isfinite(zmax) && zmin < zmax ||
        throw(ArgumentError("extrude = (zmin, zmax) needs finite zmin < zmax: $extrude"))
    s = _signed_field(field, grid, level, inside)
    n1, n2 = grid.dims
    padded = [s[clamp(i - 1, 1, n1), clamp(j - 1, 1, n2)] for i in 1:n1+2, j in 1:n2+2, k in 1:2]
    return _isosurface(padded, (_face_coordinates(grid, 1), _face_coordinates(grid, 2), T[zmin, zmax]))
end

function isosurface(shape::AbstractShape{D}, grid::Grid{D}; extrude = nothing) where {D}
    field = [sdf(shape, position(grid, I)) for I in CartesianIndices(grid.dims)]
    return isosurface(field, grid; level = 0, inside = :below, extrude)
end

function isosurface(design::TopologyDesign{D}, γ::AbstractArray{<:Real,D}, sim::Simulation{D};
                    grid::Grid{D} = Grid(size(sim)), phase::Symbol = :fluid, filtered::Bool = true,
                    extrude = nothing) where {D}
    phase in (:fluid, :solid) || throw(ArgumentError("phase must be :fluid or :solid: $phase"))
    size(sim) == size(design) || throw(ArgumentError(
        "the size of the design domain $(size(design)) does not match the domain $(size(sim))"))
    x = filtered ? filtered_density(design, γ) : physical_density(design, γ)
    level = filtered ? design.η : heaviside_projection(design.η, design.β, design.η)
    solid = issolid(sim)
    for I in CartesianIndices(x)
        if !design.filter.active[I]
            x[I] = solid[I] ? 0.0 : 1.0
        elseif design.fluid[I] || design.solid[I]
            x[I] = design.fluid[I] ? 1.0 : 0.0
        elseif x[I] == level
            ## a node exactly at the threshold is solid in both phases' meshes
            x[I] = prevfloat(Float64(level))
        end
    end
    return isosurface(x, grid; level, inside = phase === :fluid ? :above : :below, extrude)
end

# The field shifted and signed so that the region is where it is positive.
function _signed_field(field, grid::Grid, level, inside)
    size(field) == grid.dims || throw(ArgumentError(
        "the size of the field $(size(field)) does not match the grid $(grid.dims)"))
    inside in (:above, :below) || throw(ArgumentError("inside must be :above or :below: $inside"))
    isfinite(level) || throw(ArgumentError("level must be finite: $level"))
    all(isfinite, field) || throw(ArgumentError("the field contains NaN or Inf"))
    sign = inside === :above ? 1 : -1
    return map(field) do v
        ## subtract in the type of the field, so that the side of the level is exact
        d = sign * (v - level)
        s = Float64(d)
        isfinite(s) || throw(ArgumentError("the field minus the level overflows Float64"))
        iszero(s) && !iszero(d) ? copysign(floatmin(Float64), Float64(Base.sign(d))) : s
    end
end

# Coordinates along axis d of the nodes with a layer on each face of the box: the face, the cell
# centers, the other face.
function _face_coordinates(grid::Grid{D,T}, d::Int) where {D,T}
    o, h, n = grid.origin[d], grid.spacing, grid.dims[d]
    return T[o; [o + (T(i) - T(1) / 2) * h for i in 1:n]; o + n * h]
end

function _isosurface(s::Array{Float64,3}, coords::NTuple{3,Vector{T}}) where {T}
    n = size(s)
    lin = LinearIndices(s)
    pos(I::CartesianIndex{3}) = SVector{3,T}(coords[1][I[1]], coords[2][I[2]], coords[3][I[3]])
    vertices = SVector{3,T}[]
    faces = NTuple{3,Int}[]
    index = Dict{Tuple{Int,Int},Int}()
    ## the vertex at node `a` (if `b == a`) or on the edge from the inside node `a` to the outside node `b`
    function vertex(a::CartesianIndex{3}, b::CartesianIndex{3})
        ka, kb = lin[a], lin[b]
        return get!(index, minmax(ka, kb)) do
            x = if ka == kb
                pos(a)
            else
                t = clamp(s[a] / (s[a] - s[b]), _ISO_MARGIN, 1 - _ISO_MARGIN)
                pos(a) + T(t) * (pos(b) - pos(a))
            end
            push!(vertices, x)
            length(vertices)
        end
    end
    ## the sign of the orientation of the tetrahedron (a, b, c, d)
    orient(a, b, c, d) = _dot(pos(b) - pos(a), _cross(pos(c) - pos(a), pos(d) - pos(a))) > 0
    @inbounds for C in CartesianIndices((n[1] - 1, n[2] - 1, n[3] - 1))
        ## skip cubes that lie entirely on one side
        np = 0
        for o in CartesianIndices((0:1, 0:1, 0:1))
            np += s[C+o] > 0
        end
        (np == 0 || np == 8) && continue
        for tet in _KUHN_TETS
            v = map(o -> C + CartesianIndex(o), tet)
            ins = map(I -> s[I] > 0, v)
            m = count(ins)
            (m == 0 || m == 4) && continue
            ## the inside corners first; the orientation is taken on this order
            a, b, c, d = _inside_first(v, ins)
            positive = orient(a, b, c, d)
            if m == 1
                ## normal pointing away from the inside corner `a`
                p, q, r = vertex(a, b), vertex(a, c), vertex(a, d)
                push!(faces, positive ? (p, q, r) : (p, r, q))
            elseif m == 3
                ## normal pointing towards the outside corner `d`
                p, q, r = vertex(a, d), vertex(b, d), vertex(c, d)
                push!(faces, positive ? (p, q, r) : (p, r, q))
            else
                ## the quadrilateral separating the inside edge (a, b) from the outside edge (c, d)
                ac, ad, bd, bc = vertex(a, c), vertex(a, d), vertex(b, d), vertex(b, c)
                if positive
                    push!(faces, (ac, ad, bd), (ac, bd, bc))
                else
                    push!(faces, (ac, bd, ad), (ac, bc, bd))
                end
            end
        end
    end
    ## caps on the six faces of the box
    for w in 1:3, hi in (false, true)
        u, v = w == 1 ? (2, 3) : w == 2 ? (1, 3) : (1, 2)
        ## the triangles (00, 10, 11) and (00, 11, 01) of a face square have the normal e_u × e_v
        sgn = w == 2 ? -1 : 1
        reverse = sgn != (hi ? 1 : -1)
        kw = hi ? n[w] : 1
        node(i, j) = CartesianIndex(ntuple(d -> d == w ? kw : d == u ? i : j, 3))
        @inbounds for j in 1:n[v]-1, i in 1:n[u]-1
            c00, c10, c01, c11 = node(i, j), node(i + 1, j), node(i, j + 1), node(i + 1, j + 1)
            for tri in ((c00, c10, c11), (c00, c11, c01))
                _cap!(faces, vertex, s, tri, reverse)
            end
        end
    end
    _check_single_precision(vertices)
    return TriangleMesh{T}(vertices, faces)
end

# Binary STL stores Float32. Warn if rounding to it would merge vertices (coordinates far from the origin
# compared with the spacing), since the mesh read back would then no longer be closed.
function _check_single_precision(vertices::Vector{SVector{3,T}}) where {T}
    rounded = Set{SVector{3,Float32}}()
    sizehint!(rounded, length(vertices))
    for x in vertices
        push!(rounded, SVector{3,Float32}(x))
    end
    length(rounded) == length(vertices) || @warn(
        "rounding the vertices to Float32 (as in a binary STL) merges $(length(vertices) - length(rounded)) of them; " *
        "the STL would not be closed. Move the origin of the grid closer to the design, or use a larger spacing")
    return nothing
end

# The corners of a tetrahedron reordered with the inside ones first. The orientation is evaluated on the
# reordered corners, so the order within each group does not matter.
function _inside_first(v::NTuple{4,CartesianIndex{3}}, ins::NTuple{4,Bool})
    inside = [v[k] for k in 1:4 if ins[k]]
    outside = [v[k] for k in 1:4 if !ins[k]]
    w = vcat(inside, outside)
    return w[1], w[2], w[3], w[4]
end

# The part of a face triangle that lies inside (a triangle or a quadrilateral), split into triangles.
function _cap!(faces, vertex, s, tri, reverse::Bool)
    poly = Int[]
    for e in 1:3
        x, y = tri[e], tri[e == 3 ? 1 : e + 1]
        ix, iy = s[x] > 0, s[y] > 0
        ix && push!(poly, vertex(x, x))
        ix != iy && push!(poly, ix ? vertex(x, y) : vertex(y, x))
    end
    for k in 2:length(poly)-1
        push!(faces, reverse ? (poly[1], poly[k+1], poly[k]) : (poly[1], poly[k], poly[k+1]))
    end
    return faces
end

export isosurface
