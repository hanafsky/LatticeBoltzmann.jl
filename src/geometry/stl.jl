# Reading and writing triangle meshes (STL), and voxelizing them onto the lattice.
# Binary and ASCII STL are read here without external packages.

"""
    TriangleMesh(vertices, faces)
    TriangleMesh(triangles)

A triangle mesh. `vertices` are the vertex coordinates and `faces` are triples of vertex indices; a face
is front-facing when its vertices run counterclockwise as seen from outside.
When built from `triangles` (an array of 3-vertex tuples), vertices with exactly equal coordinates are
merged into one. Shared edges are detected by vertex index, so the watertightness check needs the
merged form.
"""
struct TriangleMesh{T<:AbstractFloat}
    vertices::Vector{SVector{3,T}}
    faces::Vector{NTuple{3,Int}}

    function TriangleMesh{T}(vertices, faces) where {T<:AbstractFloat}
        vs = convert(Vector{SVector{3,T}}, vertices)
        fs = convert(Vector{NTuple{3,Int}}, faces)
        all(x -> all(isfinite, x), vs) ||
            throw(ArgumentError("vertex coordinates contain NaN or Inf"))
        nv = length(vs)
        all(f -> all(i -> 1 <= i <= nv, f), fs) ||
            throw(ArgumentError("vertex indices of faces must be in the range 1 to $nv"))
        return new{T}(vs, fs)
    end
end

TriangleMesh(vertices::AbstractVector{SVector{3,T}}, faces) where {T<:AbstractFloat} =
    TriangleMesh{T}(vertices, faces)

function TriangleMesh(triangles::AbstractVector{NTuple{3,SVector{3,T}}}) where {T<:AbstractFloat}
    index = Dict{SVector{3,T},Int}()
    vertices = SVector{3,T}[]
    faces = NTuple{3,Int}[]
    sizehint!(faces, length(triangles))
    for tri in triangles
        push!(faces, map(tri) do x
            ## treat -0.0 and 0.0 as the same vertex
            key = x .+ zero(T)
            get!(index, key) do
                push!(vertices, key)
                length(vertices)
            end
        end)
    end
    return TriangleMesh{T}(vertices, faces)
end

Base.show(io::IO, m::TriangleMesh{T}) where {T} =
    print(io, "TriangleMesh{$T}($(length(m.vertices)) vertices, $(length(m.faces)) faces)")

@inline _triangle(m::TriangleMesh, f::NTuple{3,Int}) =
    (m.vertices[f[1]], m.vertices[f[2]], m.vertices[f[3]])

@inline _cross(a::SVector{3}, b::SVector{3}) =
    SVector(a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])
@inline _dot(a::SVector{3}, b::SVector{3}) = a[1] * b[1] + a[2] * b[2] + a[3] * b[3]

# ---------------------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------------------

"""
    read_stl(path; T = Float64)

Read an STL file and return a [`TriangleMesh`](@ref). Binary and ASCII are detected automatically.
The file is read as binary if its size equals `84 + 50n` (n is the triangle count in the header);
otherwise, as ASCII if it is text starting with `solid`. Binary files that start with `solid` are also
read correctly.
Vertices with exactly equal coordinates are merged into one. Normals are discarded; the orientation of
a face is given by the order of its vertices.
"""
function read_stl(path::AbstractString; T::Type{<:AbstractFloat} = Float64)
    isfile(path) || throw(ArgumentError("STL file not found: $path"))
    data = read(path)
    len = length(data)
    n = len >= 84 ? Int(_u32(data, 81)) : -1
    triangles = if n >= 0 && len == 84 + 50n
        _read_binary_stl(data, n, path, T)
    elseif _looks_ascii(data)
        _read_ascii_stl(String(data), path, T)
    elseif len < 84
        throw(ArgumentError("cannot read as STL: $path ($len bytes; a binary STL needs " *
                            "at least 84 bytes, and an ASCII STL starts with `solid`)"))
    else
        throw(ArgumentError("cannot read as STL: $path (as a binary STL, the triangle count $n in the header " *
                            "implies $(84 + 50n) bytes but the file has $len bytes, and it is not an ASCII STL either; " *
                            "the file may be truncated)"))
    end
    return TriangleMesh(triangles)
end

# read as little endian regardless of the host byte order
@inline _u32(data, o) = UInt32(data[o]) | UInt32(data[o+1]) << 8 | UInt32(data[o+2]) << 16 |
                        UInt32(data[o+3]) << 24
@inline _f32(data, o) = reinterpret(Float32, _u32(data, o))

function _looks_ascii(data)
    i = findfirst(b -> !(b in (0x20, 0x09, 0x0a, 0x0d)), data)
    i === nothing && return false
    length(data) >= i + 4 || return false
    lowercase(String(data[i:i+4])) == "solid" || return false
    return !any(iszero, data) && isvalid(String, data)
end

function _read_binary_stl(data, n, path, ::Type{T}) where {T}
    triangles = Vector{NTuple{3,SVector{3,T}}}(undef, n)
    for t in 1:n
        ## one triangle is 12 (normal) + 36 (vertices) + 2 (attribute) bytes
        o = 84 + 50 * (t - 1) + 13
        tri = ntuple(3) do p
            x = SVector(_f32(data, o + 12 * (p - 1)), _f32(data, o + 12 * (p - 1) + 4),
                        _f32(data, o + 12 * (p - 1) + 8))
            all(isfinite, x) ||
                throw(ArgumentError("$path: the coordinates of triangle $t contain NaN or Inf"))
            SVector{3,T}(x)
        end
        triangles[t] = tri
    end
    return triangles
end

function _read_ascii_stl(text, path, ::Type{T}) where {T}
    triangles = NTuple{3,SVector{3,T}}[]
    corners = SVector{3,T}[]
    xyz = zeros(Float64, 3)
    need = 0            # numbers still expected for the current vertex
    infacet = false
    closed = false      # whether closed by endsolid
    fail(lineno, msg) = throw(ArgumentError("$path: line $lineno: $msg"))
    lineno = 0
    for line in eachline(IOBuffer(text))
        lineno += 1
        first_token = true
        for tok in eachsplit(line)
            if need > 0
                x = tryparse(Float64, tok)
                (x === nothing || !isfinite(x)) && fail(lineno, "cannot read as a coordinate: \"$tok\"")
                xyz[4-need] = x
                need -= 1
                need == 0 && push!(corners, SVector{3,T}(xyz[1], xyz[2], xyz[3]))
                first_token = false
                continue
            end
            key = lowercase(tok)
            if first_token && (key == "solid" || key == "endsolid")
                infacet && fail(lineno, "facet is not closed by endfacet")
                closed = key == "endsolid"
                break   # the rest is a name; skip it
            elseif key == "facet"
                infacet && fail(lineno, "facet is not closed by endfacet")
                infacet = true
                empty!(corners)
            elseif key == "vertex"
                infacet || fail(lineno, "vertex outside a facet")
                need = 3
            elseif key == "endfacet"
                infacet || fail(lineno, "endfacet without a matching facet")
                length(corners) == 3 ||
                    fail(lineno, "facet has $(length(corners)) vertices (3 required)")
                push!(triangles, (corners[1], corners[2], corners[3]))
                infacet = false
            end
            first_token = false
        end
    end
    (need > 0 || infacet) && fail(lineno, "file ends in the middle of a facet")
    closed || fail(lineno, "endsolid is missing; the file may be truncated")
    isempty(triangles) && throw(ArgumentError("$path: no facets found"))
    return triangles
end

# ---------------------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------------------

"""
    write_stl(path, mesh; ascii = false, header = "LatticeBoltzmann.jl")

Write a mesh to STL. The default is binary, with coordinates rounded to `Float32`.
With `ascii = true` it writes ASCII, keeping the coordinates in their original precision.
"""
function write_stl(path::AbstractString, mesh::TriangleMesh; ascii::Bool = false,
                   header::AbstractString = "LatticeBoltzmann.jl")
    io = IOBuffer()
    ascii ? _write_ascii_stl(io, mesh, header) : _write_binary_stl(io, mesh, header)
    write(path, take!(io))
    return path
end

function _unit_normal(a, b, c)
    n = _cross(b - a, c - a)
    len = sqrt(_dot(n, n))
    return len > 0 && isfinite(len) ? n / len : zero(n)
end

function _write_binary_stl(io, mesh, header)
    n = length(mesh.faces)
    n <= typemax(UInt32) || throw(ArgumentError("too many triangles to write as binary STL"))
    bytes = zeros(UInt8, 80)
    src = codeunits(header)
    copyto!(bytes, 1, src, 1, min(80, length(src)))
    write(io, bytes)
    write(io, htol(UInt32(n)))
    for f in mesh.faces
        tri = map(SVector{3,Float32}, _triangle(mesh, f))
        all(x -> all(isfinite, x), tri) ||
            throw(ArgumentError("coordinates exceed the range of Float32"))
        for x in (_unit_normal(tri...), tri...), c in x
            write(io, htol(c))
        end
        write(io, htol(UInt16(0)))
    end
    return nothing
end

function _write_ascii_stl(io, mesh, header)
    name = replace(header, r"\s+" => "_")
    println(io, "solid ", name)
    for f in mesh.faces
        a, b, c = _triangle(mesh, f)
        n = _unit_normal(a, b, c)
        println(io, "  facet normal ", n[1], " ", n[2], " ", n[3])
        println(io, "    outer loop")
        for x in (a, b, c)
            println(io, "      vertex ", x[1], " ", x[2], " ", x[3])
        end
        println(io, "    endloop")
        println(io, "  endfacet")
    end
    println(io, "endsolid ", name)
    return nothing
end

# ---------------------------------------------------------------------------------------
# mesh checks
# ---------------------------------------------------------------------------------------

"""
    iswatertight(mesh)

Whether the mesh is closed and consistently oriented. `true` if every edge is shared by exactly two
triangles in opposite directions. `false` if there are holes, flipped faces, or edges shared by three
or more faces. Degenerate faces that use the same vertex index twice are ignored. Self-intersections
are not checked.
"""
function iswatertight(mesh::TriangleMesh)
    edges = Set{Tuple{Int,Int}}()
    sizehint!(edges, 3 * length(mesh.faces))
    for (a, b, c) in mesh.faces
        (a == b || b == c || c == a) && continue
        for e in ((a, b), (b, c), (c, a))
            ## the same directed edge appearing twice means inconsistent orientation or sharing by 3+ faces
            e in edges && return false
            push!(edges, e)
        end
    end
    isempty(edges) && return false
    return all(e -> (e[2], e[1]) in edges, edges)
end

"""
    volume(mesh)

The volume enclosed by the mesh: positive if the faces point outward, negative if inward. Meaningful
only for a closed mesh.
"""
function volume(mesh::TriangleMesh{T}) where {T}
    isempty(mesh.faces) && return zero(T)
    ## sum tetrahedra based at the first vertex to reduce cancellation
    o = mesh.vertices[mesh.faces[1][1]]
    s = zero(T)
    for f in mesh.faces
        a, b, c = _triangle(mesh, f)
        s += _dot(a - o, _cross(b - o, c - o))
    end
    return s / 6
end

"""
    bounding_box(mesh) -> (lo, hi)

The minimum and maximum corners of the axis-aligned box enclosing the mesh.
"""
function bounding_box(mesh::TriangleMesh)
    isempty(mesh.vertices) && throw(ArgumentError("the mesh has no vertices"))
    return reduce((a, b) -> min.(a, b), mesh.vertices), reduce((a, b) -> max.(a, b), mesh.vertices)
end

# ---------------------------------------------------------------------------------------
# voxelization
#
# Count the crossings of the mesh with the axis-aligned line (column) through each node; a node is
# inside if an odd number of crossings lie before it.
# When the line passes through a vertex or an edge, or a node lies on a face, the node is treated as
# if shifted to
#
#     (x + ε, y + ε², z + ε³)   (ε an infinitesimal positive number)
#
# This is not done by actually shifting; the same result comes from how ties are handled in the comparisons.
# The shift is fixed by the axes of physical coordinates, so counting along any axis gives the same result.
# For example, a box [lo, hi] with its corners on nodes has as inside the nodes with lo ≤ x < hi on every axis.
#
# Let (u, v) be the plane perpendicular to the column and w the column direction (u < v). The
# inside/outside test in the projection onto the plane uses the parity of crossings of the half-line in
# the +u direction with the edges.
#
#   - edge (a, b) crosses row v = p_v ⇔ (a_v ≤ p_v) ≠ (b_v ≤ p_v)
#   - order a crossing edge so that a_v < b_v; it is crossed if (b_u - a_u)(p_v - a_v) - (p_u - a_u)(b_v - a_v) > 0
#
# The test for each edge depends only on the coordinates of its end points, so it is always the same
# for the two triangles sharing that edge.
# Hence for a watertight mesh, even with rounding error, each column always has an even number of
# crossings, and a whole column never becomes solid by mistake.
# ---------------------------------------------------------------------------------------

function solid_mask end

"""
    solid_mask(mesh::TriangleMesh, grid::Grid{3}; axis = 3, allow_open = false) -> Array{Bool,3}

An array that is `true` at nodes inside the mesh. Nodes lie at `position(grid, I)` (the cell centers).
The test uses the parity of crossings of lines along `axis` with the mesh. For a watertight mesh the
result does not depend on `axis`. A node lying exactly on a face is tested as if shifted by an
infinitesimal amount in the positive direction of each axis.

A mesh that is not watertight is an error. `allow_open = true` skips the check, but in columns that
pass through a hole the result depends on `axis`, and the solid can extend to the end of the column.
"""
function solid_mask(mesh::TriangleMesh{Tm}, grid::Grid{3,Tg}; axis::Integer = 3,
                    allow_open::Bool = false) where {Tm,Tg}
    axis in 1:3 || throw(ArgumentError("axis must be 1, 2 or 3"))
    allow_open || iswatertight(mesh) ||
        throw(ArgumentError("the mesh is not watertight (it has holes or inconsistently oriented faces); " *
                            "pass allow_open = true to voxelize it anyway"))
    P = promote_type(Tm, Tg)
    w = Int(axis)
    u, v = w == 1 ? (2, 3) : w == 2 ? (1, 3) : (1, 2)
    mask = fill(false, grid.dims)
    _mark_crossings!(mask, mesh, SVector{3,P}(grid.origin), P(grid.spacing), u, v, w)
    ## accumulating the crossing marks along the column gives the parity of crossings before each node
    step = CartesianIndex(ntuple(d -> Int(d == w), 3))
    @inbounds for I in CartesianIndices(mask)
        I[w] > 1 && (mask[I] ⊻= mask[I-step])
    end
    return mask
end

# Node coordinate. The same formula as `position(grid, I)`
@inline _node(o::P, h::P, i::Int) where {P} = o + (P(i) - P(1) / 2) * h

# Round a real estimate to an integer in 0:n. NaN becomes 0
@inline _guess(x, n::Int) = x >= n ? n : x > 0 ? floor(Int, x) : 0

# Number of nodes in 1:n whose coordinate is less than x
function _count_below(x::P, o::P, h::P, n::Int) where {P}
    c = _guess((x - o) / h + P(1) / 2, n)
    while c < n && _node(o, h, c + 1) < x
        c += 1
    end
    while c > 0 && !(_node(o, h, c) < x)
        c -= 1
    end
    return c
end

# For an edge (a, b) crossing row p_v (a_v < b_v), the number of columns whose half-line in the +u
# direction crosses the edge. The crossing columns are 1:c; the test is monotonic in p_u
function _count_crossing(au::P, av::P, bu::P, bv::P, pv::P, o::P, h::P, n::Int) where {P}
    du, dv, t = bu - au, bv - av, pv - av
    crosses(i) = du * t - (_node(o, h, i) - au) * dv > 0
    c = _guess((au + du * t / dv - o) / h + P(1) / 2, n)
    while c < n && crosses(c + 1)
        c += 1
    end
    while c > 0 && !crosses(c)
        c -= 1
    end
    return c
end

# Number of nodes before the crossing of a triangle with a column (w equal to or less than the crossing).
# `g` is proportional to the signed distance of the node from the plane of the triangle; when it is 0,
# `tie` decides.
# Keep the crossing within the w range of the triangle, even for triangles whose projection is degenerate
function _count_before(base::P, nw::P, aw::P, wmin::P, wmax::P, tie::Bool, o::P, h::P,
                       n::Int) where {P}
    s = sign(nw)
    function after(k)
        wk = _node(o, h, k)
        wk > wmax && return true
        (wk < wmin || iszero(s)) && return false
        g = (base + nw * (wk - aw)) * s
        return g > 0 || (iszero(g) && tie)
    end
    c = _count_below(iszero(s) ? wmax : aw - base / nw, o, h, n)
    while c < n && !after(c + 1)
        c += 1
    end
    while c > 0 && after(c)
        c -= 1
    end
    return c
end

@inline _index(w::Int, i::Int, j::Int, k::Int) =
    w == 1 ? CartesianIndex(k, i, j) : w == 2 ? CartesianIndex(i, k, j) : CartesianIndex(i, j, k)

# For each triangle, visit only the columns its projection covers and mark the positions of the crossings.
function _mark_crossings!(mask::Array{Bool,3}, mesh::TriangleMesh, origin::SVector{3,P}, h::P,
                          u::Int, v::Int, w::Int) where {P}
    nu, nv, nw = size(mask, u), size(mask, v), size(mask, w)
    ou, ov, ow = origin[u], origin[v], origin[w]
    ## For each vertex, the number of rows below it. Row j crosses an edge when this value at the two
    ## ends falls on either side of j
    rows = [_count_below(P(x[v]), ov, h, nv) for x in mesh.vertices]
    @inbounds for f in mesh.faces
        r = (rows[f[1]], rows[f[2]], rows[f[3]])
        jlo, jhi = min(r...) + 1, max(r...)
        jlo > jhi && continue
        x = map(SVector{3,P}, _triangle(mesh, f))
        a = x[1]
        normal = _cross(x[2] - a, x[3] - a)
        ## a node on the plane counts as lying on the side shifted by (ε, ε², ε³)
        lead = !iszero(normal[1]) ? normal[1] : !iszero(normal[2]) ? normal[2] : normal[3]
        tie = lead * normal[w] > 0
        wmin, wmax = min(x[1][w], x[2][w], x[3][w]), max(x[1][w], x[2][w], x[3][w])
        for j in jlo:jhi
            pv = _node(ov, h, j)
            ## exactly two edges cross the row, and the columns between them are inside the triangle
            c1 = c2 = -1
            for e in 1:3
                p, q = e, e == 3 ? 1 : e + 1
                r[p] > r[q] && ((p, q) = (q, p))
                r[p] < j <= r[q] || continue
                c = _count_crossing(x[p][u], x[p][v], x[q][u], x[q][v], pv, ou, h, nu)
                c1 < 0 ? (c1 = c) : (c2 = c)
            end
            c2 < 0 && continue
            for i in min(c1, c2)+1:max(c1, c2)
                pu = _node(ou, h, i)
                base = normal[u] * (pu - a[u]) + normal[v] * (pv - a[v])
                k = _count_before(base, normal[w], a[w], wmin, wmax, tie, ow, h, nw) + 1
                k <= nw && (mask[_index(w, i, j, k)] ⊻= true)
            end
        end
    end
    return mask
end

export TriangleMesh, read_stl, write_stl, iswatertight, volume, bounding_box, solid_mask
