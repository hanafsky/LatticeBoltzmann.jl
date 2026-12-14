# Geometry handed over from CAD (one STL per region plus geom.json). The format is in docs/geom_json.md.
# The exporter is python/lbm_export.py (build123d).

import JSON

"""
    Region

A boundary region. It holds a `name`, a kind `kind` (`:wall`, `:inlet`, `:outlet`) and the triangles
of the region `mesh` (not closed on its own). If the whole region lies in one plane, `plane` holds a
point on the plane and the outward unit normal (otherwise `nothing`).
"""
struct Region{T<:AbstractFloat}
    name::String
    kind::Symbol
    mesh::TriangleMesh{T}
    plane::Union{Nothing,Tuple{SVector{3,T},SVector{3,T}}}
    lo::SVector{3,T}
    hi::SVector{3,T}
end

"""
    CADGeometry

The geometry returned by `read_geometry`. `regions` is the list of regions, and `mesh` is the closed
surface formed by all regions together. `interior` says whether the inside of the closed surface is
fluid (`:fluid`) or solid (`:solid`). Coordinates stay in the units of the file; multiply by
`unit_to_m` to get metres.
"""
struct CADGeometry{T<:AbstractFloat}
    name::String
    unit::String
    unit_to_m::Float64
    interior::Symbol
    regions::Vector{Region{T}}
    mesh::TriangleMesh{T}
    lo::SVector{3,T}
    hi::SVector{3,T}
end

function Base.show(io::IO, g::CADGeometry)
    print(io, "CADGeometry(", repr(g.name), ", ", length(g.mesh.faces), " triangles, interior = ",
          g.interior, ", regions = [", join((string(r.name, "::", r.kind) for r in g.regions), ", "), "])")
end

const _REGION_KINDS = ("wall", "inlet", "outlet")

_need(obj, key, where) = haskey(obj, key) ? obj[key] :
    throw(ArgumentError("geom.json: required key \"$key\" is missing in $where"))

"""
    read_geometry(dir; T = Float64)

Read `geom.json` and the per-region STL files in `dir`. It is an error if the mesh of all regions
together is not watertight. An unknown `format_version` or region kind is also an error (unknown keys
are ignored).

The directory is written by `python/lbm_export.py`: `export` from a build123d or STEP shape, or
`import` from STL files of another tool (one STL per patch, or a multi-solid ASCII STL whose solid
names become the region names), which welds vertices that nearly coincide and reports where the
surface is not closed.
"""
function read_geometry(dir::AbstractString; T::Type{<:AbstractFloat} = Float64)
    path = joinpath(dir, "geom.json")
    isfile(path) || throw(ArgumentError(
        "geom.json not found: $path. Write it with python/lbm_export.py: `export` for a build123d / " *
        "STEP shape, `import` for STL files of another tool (one file per patch, or a multi-solid " *
        "ASCII STL whose solid names are the region names)"))
    meta = JSON.parsefile(path)
    _need(meta, "format", "the top level") == "lbm-geom" ||
        throw(ArgumentError("geom.json: format is not \"lbm-geom\""))
    version = _need(meta, "format_version", "the top level")
    version == 1 || throw(ArgumentError("geom.json: cannot read format version $version (only 1 is supported)"))
    interior = _need(meta, "interior", "the top level")
    interior in ("fluid", "solid") ||
        throw(ArgumentError("geom.json: interior must be \"fluid\" or \"solid\": $interior"))

    regions = Region{T}[]
    triangles = NTuple{3,SVector{3,T}}[]
    for (k, r) in enumerate(_need(meta, "regions", "the top level"))
        where = "regions[$k]"
        name, kind = String(_need(r, "name", where)), String(_need(r, "kind", where))
        kind in _REGION_KINDS ||
            throw(ArgumentError("geom.json: region $name has unsupported kind \"$kind\""))
        file = String(_need(r, "file", where))
        (isabspath(file) || occursin("..", file)) &&
            throw(ArgumentError("geom.json: region $name has an invalid file name: $file"))
        mesh = read_stl(joinpath(dir, file); T)
        isempty(mesh.faces) && throw(ArgumentError("the STL of region $name has no triangles"))
        plane = if haskey(r, "plane")
            p, n = _need(r["plane"], "point", where), _need(r["plane"], "normal", where)
            (SVector{3,T}(p...), SVector{3,T}(n...))
        else
            nothing
        end
        lo, hi = bounding_box(mesh)
        push!(regions, Region{T}(name, Symbol(kind), mesh, plane, lo, hi))
        append!(triangles, (ntuple(v -> mesh.vertices[f[v]], 3) for f in mesh.faces))
    end
    isempty(regions) && throw(ArgumentError("geom.json: no regions"))
    allunique(lowercase(r.name) for r in regions) ||
        throw(ArgumentError("geom.json: duplicate region names"))
    whole = TriangleMesh(triangles)
    iswatertight(whole) ||
        throw(ArgumentError("the mesh of all regions together is not watertight: $dir. " *
                            "`uv run python/lbm_export.py check DIR` lists the holes with their position and " *
                            "size; for STL files of another tool, make the directory with " *
                            "`uv run python/lbm_export.py import`, which welds nearly coincident vertices"))
    lo, hi = bounding_box(whole)
    return CADGeometry{T}(String(get(meta, "name", "")), String(_need(meta, "unit", "the top level")),
                          Float64(_need(meta, "unit_to_m", "the top level")), Symbol(interior), regions,
                          whole, lo, hi)
end

"""
    Grid(geometry::CADGeometry; spacing, padding = 1)

A lattice covering the bounding box of the geometry. Its lower end is aligned with the lower end of
the bounding box, with a margin of `padding` nodes added outside. For a geometry whose inside is fluid,
the margin nodes become solid and close off the outside of the walls and open boundaries.
"""
function Grid(g::CADGeometry{T}; spacing::Real, padding::Integer = 1) where {T}
    spacing > 0 || throw(ArgumentError("spacing must be positive"))
    padding >= 0 || throw(ArgumentError("padding must be nonnegative"))
    h = T(spacing)
    ## STL coordinates are single precision, so a size that is an exact multiple of the spacing can
    ## appear slightly larger. An excess up to 1/10000 of the spacing counts as rounding error
    n = ntuple(d -> max(1, ceil(Int, (g.hi[d] - g.lo[d]) / h - 1e-4)) + 2padding, 3)
    return Grid(n; origin = Tuple(g.lo .- padding * h), spacing = h)
end

"""
    solid_mask(geometry::CADGeometry, grid)

The solid nodes. If the inside of the geometry is fluid, the outside of the closed surface is solid;
if the inside is solid, the inside is solid.
"""
function solid_mask(g::CADGeometry, grid::Grid{3}; kwargs...)
    inside = solid_mask(g.mesh, grid; kwargs...)
    return g.interior === :fluid ? .!inside : inside
end

"""
    region(geometry, name)

Look up a region by name (case-insensitive).
"""
function region(g::CADGeometry, name::AbstractString)
    k = findfirst(r -> lowercase(r.name) == lowercase(name), g.regions)
    k === nothing && throw(ArgumentError(
        "no region \"$name\"; available regions: " * join((r.name for r in g.regions), ", ")))
    return g.regions[k]
end

"""
    region_nodes(geometry, grid, name)

A `Bool` array of the fluid nodes next to a planar region (inlet or outlet). Use it to choose the open
boundary nodes for `velocity_bc` or `density_bc` of `Simulation`. For an inlet that is inclined, curved
or only part of a face, give it to the `openings` keyword of `Simulation` instead
([`VelocityOpening`](@ref)), which works on the links that cross the region and needs no axis-aligned plane.

It selects the non-solid nodes within one lattice spacing inward from the plane of the region (nodes
lie at cell centers, so the open boundary is at most one spacing inside the plane, or half a spacing
if the lattice is aligned with the plane).
The region must be planar, with its normal along a coordinate axis. Only available for a geometry
whose inside is fluid.
"""
function region_nodes(g::CADGeometry{T}, grid::Grid{3}, name::AbstractString;
                      solid = solid_mask(g, grid)) where {T}
    g.interior === :fluid ||
        throw(ArgumentError("region_nodes is only available for a geometry whose inside is fluid (interior = \"fluid\")"))
    r = region(g, name)
    r.plane === nothing && throw(ArgumentError(
        "region \"$name\" is not planar; for a velocity inlet use the openings keyword of Simulation " *
        "(\"$name\" => VelocityOpening(u)), which handles any shape of opening"))
    p, n = r.plane
    axis = findfirst(d -> abs(abs(n[d]) - 1) < 1e-6, 1:3)
    axis === nothing && throw(ArgumentError(
        "the normal $(Tuple(n)) of region \"$name\" is not along a coordinate axis; for a velocity inlet use " *
        "the openings keyword of Simulation (\"$name\" => VelocityOpening(u)), which handles inclined openings"))
    h = grid.spacing
    nodes = falses(size(grid))
    for I in CartesianIndices(size(grid))
        solid[I] && continue
        x = position(grid, I)
        depth = -sdot(x - p, n)               # distance measured inward from the plane
        (0 < depth <= h * (1 + 1e-6)) || continue
        ## only the part of the plane this region occupies
        all(d -> d == axis || r.lo[d] <= x[d] <= r.hi[d], 1:3) && (nodes[I] = true)
    end
    return nodes
end

export CADGeometry, Region, read_geometry, region, region_nodes
