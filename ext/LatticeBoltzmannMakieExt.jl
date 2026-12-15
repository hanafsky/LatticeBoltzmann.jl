# Plots with Makie.jl (issue #171).
#
# - `fieldplot(obj, name)`: a recipe drawing a field as a heatmap, with the solid nodes in a flat
#   colour, the outline of a shape on top, axes in physical coordinates, and a slice of a 3D object.
# - `heatmap(obj, name)`, `contour(obj, name)`, `contourf`, `surface` (2D), and `volume(obj, name)`,
#   `contour(obj, name; levels)` (3D, isosurfaces): conversions of the field to the arguments of
#   Makie's own plots.
# - `mesh(geometry)` / `wireframe(geometry)` for a `TriangleMesh`, a `CADGeometry` or a `Region`.
# - `animate!(obj, nsteps; every, path)`: live drawing or a video while the simulation runs.
#
# The fields come from `field_values` in the core (src/visualization.jl), which needs no plotting
# package; this file only draws.
module LatticeBoltzmannMakieExt

using LatticeBoltzmann
using LatticeBoltzmann: Simulation, TwoPhase, ScalarField, PhaseField, Grid, TriangleMesh, CADGeometry,
                        Region, AbstractShape, SVector, sdf, field_values, default_field, node_coordinates
import LatticeBoltzmann: fieldplot, fieldplot!, animate!
using Makie
using Makie: GeometryBasics, automatic

const PlotObject = Union{Simulation,TwoPhase,ScalarField,PhaseField}

_ndims(obj::PlotObject) = length(size(obj))
# The grid of a plot: `Grid(dims)` (lattice units) when none is given
_grid(dims::Tuple, ::Nothing) = Grid(dims)
function _grid(dims::Tuple, grid::Grid)
    size(grid) == dims ||
        throw(ArgumentError("the size of grid $(size(grid)) does not match the size $dims of the object"))
    return grid
end

# ---- conversions for Makie's own plots ----

# 2D fields as (x, y, values) with the node coordinates of `Grid(dims)` (cell centres at i - 1/2), the
# same coordinates as `fieldplot` without `grid`.
const Plot2D = Union{Heatmap,Image,Contour,Contourf,Surface}

function _convert_2d(P, obj::PlotObject, name::Symbol)
    _ndims(obj) == 2 || throw(ArgumentError(
        "$(lowercase(string(Makie.plotsym(P))))(obj, name) needs a 2D object; for a 3D one use fieldplot(obj, name; slice), " *
        "volume(obj, name) or contour(obj, name; levels)"))
    A = field_values(obj, name)
    ## an image takes the edges of the domain, (0, n), instead of the cell centres
    P <: Image && return Makie.convert_arguments(P, map(n -> (0.0, Float64(n)), size(obj))..., A)
    xs, ys = node_coordinates(Grid(size(obj)))
    return Makie.convert_arguments(P, xs, ys, A)
end

# 3D fields as (x, y, z, values), where x, y, z are the edges of the domain of `Grid(dims)`, `(0, n)`:
# Makie places the cells of a volume between them, so the cell centres land at i - 1/2. Solid nodes
# are 0 instead of NaN: the volume renderers of the GPU backends do not skip NaN.
function _convert_3d(P, obj::PlotObject, name::Symbol)
    _ndims(obj) == 3 || throw(ArgumentError(
        "$(lowercase(string(Makie.plotsym(P))))(obj, name) needs a 3D object; for a 2D one use heatmap(obj, name) or fieldplot(obj, name)"))
    edges = map(n -> (0.0, Float64(n)), size(obj))
    return Makie.convert_arguments(P, edges..., field_values(obj, name; solid = 0))
end

Makie.convert_arguments(P::Type{<:Plot2D}, obj::PlotObject, name::Symbol) = _convert_2d(P, obj, name)
Makie.convert_arguments(P::Type{<:Plot2D}, obj::PlotObject) = _convert_2d(P, obj, default_field(obj))
Makie.convert_arguments(P::Type{<:Volume}, obj::PlotObject, name::Symbol) = _convert_3d(P, obj, name)
Makie.convert_arguments(P::Type{<:Volume}, obj::PlotObject) = _convert_3d(P, obj, default_field(obj))

# `Contour` is both the 2D contour lines and the 3D isosurfaces; choose by the number of dimensions
function Makie.convert_arguments(P::Type{<:Contour}, obj::PlotObject, name::Symbol)
    return _ndims(obj) == 3 ? _convert_3d(P, obj, name) : _convert_2d(P, obj, name)
end
Makie.convert_arguments(P::Type{<:Contour}, obj::PlotObject) =
    Makie.convert_arguments(P, obj, default_field(obj))

# ---- triangle meshes ----

# Each triangle gets its own three vertices and its normal, so that the shading is flat and the
# edges of CAD parts stay sharp (shared vertices would average the normals across an edge). Every
# backend can draw this; CairoMakie cannot draw per-face normals given as a `FaceView`.
function _makie_mesh(m::TriangleMesh)
    n = length(m.faces)
    points = Vector{Point3f}(undef, 3n)
    normals = Vector{Vec3f}(undef, 3n)
    for (k, f) in enumerate(m.faces)
        a, b, c = m.vertices[f[1]], m.vertices[f[2]], m.vertices[f[3]]
        u, v = b - a, c - a
        w = Vec3f(u[2] * v[3] - u[3] * v[2], u[3] * v[1] - u[1] * v[3], u[1] * v[2] - u[2] * v[1])
        len = sqrt(sum(abs2, w))
        nrm = len > 0 ? w / len : w
        for (l, x) in enumerate((a, b, c))
            points[3k-3+l] = Point3f(x[1], x[2], x[3])
            normals[3k-3+l] = nrm
        end
    end
    faces = [GeometryBasics.GLTriangleFace(3k - 2, 3k - 1, 3k) for k in 1:n]
    return GeometryBasics.Mesh(points, faces; normal = normals)
end
_makie_mesh(g::Union{CADGeometry,Region}) = _makie_mesh(g.mesh)

const MeshLike = Union{TriangleMesh,CADGeometry,Region}
Makie.convert_arguments(::Type{<:Mesh}, m::MeshLike) = (_makie_mesh(m),)
Makie.convert_arguments(::Type{<:Wireframe}, m::MeshLike) = (_makie_mesh(m),)

# ---- fieldplot ----

"""
    fieldplot(obj, name = default_field(obj); grid, shape, slice, kwargs...)

Draws a field of a `Simulation`, `TwoPhase`, `ScalarField` or `PhaseField` as a heatmap, with the solid
nodes in `solidcolor` and the outline of `shape` on top. See the docstring of
`LatticeBoltzmann.fieldplot` for the arguments.
"""
@recipe FieldPlot (obj, name) begin
    "The `Grid` of the simulation, for axes in physical coordinates. `nothing`: `Grid(size(obj))`."
    grid = nothing
    "A shape (SDF, `TriangleMesh` or `CADGeometry`) to outline. `nothing`: no outline."
    shape = nothing
    "For a 3D object, `(axis, index)` of the plane to draw. `automatic`: the middle of the last axis."
    slice = automatic
    "Colour of the solid nodes."
    solidcolor = :gray70
    "Colour of the outline of `shape`."
    shapecolor = :black
    "Line width of the outline of `shape`."
    shapewidth = 1.5
    "Number of samples per node along each axis for the zero level of an SDF `shape`."
    shaperesolution = 4
    colormap = @inherit colormap :viridis
    colorrange = automatic
    colorscale = identity
    lowclip = automatic
    highclip = automatic
    interpolate = false
end

# Check the name here, so that a wrong one is a plain `ArgumentError` rather than an error inside
# the compute graph of the plot
function Makie.convert_arguments(::Type{<:FieldPlot}, obj::PlotObject, name::Symbol)
    LatticeBoltzmann._check_field_name(obj, name)
    return (obj, name)
end
Makie.convert_arguments(P::Type{<:FieldPlot}, obj::PlotObject) =
    Makie.convert_arguments(P, obj, default_field(obj))

_axis(a::Integer) = (1 <= a <= 3 || throw(ArgumentError("the slice axis must be 1, 2 or 3: $a")); Int(a))
function _axis(a::Symbol)
    a === :x && return 1
    a === :y && return 2
    a === :z && return 3
    throw(ArgumentError("the slice axis must be :x, :y or :z: :$a"))
end

# The plane of a 3D object to draw: (normal axis, node index)
function _slice(dims::NTuple{3,Int}, slice)
    slice === automatic && return (3, cld(dims[3], 2))
    slice isa Tuple{Any,Integer} && length(slice) == 2 ||
        throw(ArgumentError("slice must be (axis, index), such as (3, 16) or (:z, 16): $slice"))
    a = _axis(slice[1])
    k = Int(slice[2])
    1 <= k <= dims[a] || throw(ArgumentError("slice index $k is outside 1:$(dims[a]) along axis $a"))
    return (a, k)
end
_slice(::NTuple{2,Int}, slice) = nothing

# The axes shown in the plane normal to `a`
_inplane(a::Int) = a == 1 ? (2, 3) : a == 2 ? (1, 3) : (1, 2)

function _field_2d(obj, name::Symbol, grid, slice)
    A = field_values(obj, name)
    coords = node_coordinates(_grid(size(obj), grid))
    s = _slice(size(obj), slice)
    s === nothing && return coords[1], coords[2], A
    a, k = s
    i, j = _inplane(a)
    return coords[i], coords[j], collect(selectdim(A, a, k))
end

# The outline of `shape` in the plane drawn: the samples of the SDF for its zero level, or the
# segments where the triangles of a mesh cross the plane. Returns `(xs, ys, sdf values)` and the
# segments; the part that does not apply is empty.
const NO_SEGMENTS = Point2f[]
const NO_LEVELS = (Float32[], Float32[], zeros(Float32, 0, 0))

function _outline(shape::Nothing, dims, grid, slice, resolution)
    return NO_LEVELS, NO_SEGMENTS
end

function _outline(shape::AbstractShape, dims::NTuple{D,Int}, grid::Grid{D}, slice, resolution) where {D}
    r = max(1, Int(resolution))
    lo = grid.origin
    h = grid.spacing / r
    axes = D == 2 ? (1, 2) : _inplane(slice[1])
    us = [range(lo[a] + h / 2; step = h, length = r * dims[a]) for a in axes]
    ## a point of the plane drawn, from its two coordinates in the plane
    c = D == 2 ? zero(eltype(lo)) : lo[slice[1]] + (slice[2] - 0.5) * grid.spacing
    point(u, v) = SVector{D}(ntuple(d -> d == axes[1] ? u : d == axes[2] ? v : c, Val(D)))
    values = Float32[sdf(shape, point(u, v)) for u in us[1], v in us[2]]
    return (Float32.(us[1]), Float32.(us[2]), values), NO_SEGMENTS
end

_mesh_of(m::TriangleMesh) = m
_mesh_of(g::Union{CADGeometry,Region}) = g.mesh

function _outline(shape::MeshLike, dims::NTuple{3,Int}, grid::Grid{3}, slice, resolution)
    m = _mesh_of(shape)
    a, k = slice
    i, j = _inplane(a)
    c = grid.origin[a] + (k - 0.5) * grid.spacing
    segments = Point2f[]
    for f in m.faces
        v = (m.vertices[f[1]], m.vertices[f[2]], m.vertices[f[3]])
        s = map(p -> p[a] - c, v)
        crossing = Point2f[]
        for (p, q) in ((1, 2), (2, 3), (3, 1))
            if (s[p] < 0) != (s[q] < 0)
                t = s[p] / (s[p] - s[q])
                x = v[p] + t * (v[q] - v[p])
                push!(crossing, Point2f(x[i], x[j]))
            end
        end
        length(crossing) == 2 && append!(segments, crossing)
    end
    return NO_LEVELS, segments
end

_outline(shape::MeshLike, ::NTuple{2,Int}, grid, slice, resolution) =
    throw(ArgumentError("a triangle mesh can only outline a 3D object"))
_outline(shape, dims, grid, slice, resolution) =
    throw(ArgumentError("cannot outline a shape of type $(typeof(shape)); use an SDF, a TriangleMesh or a CADGeometry"))

function Makie.plot!(p::FieldPlot)
    map!(p, [:obj, :name, :grid, :slice], [:xs, :ys, :values]) do obj, name, grid, slice
        return _field_2d(obj, name, grid, slice)
    end
    heatmap!(p, p.xs, p.ys, p.values; colormap = p.colormap, colorrange = p.colorrange,
             colorscale = p.colorscale, lowclip = p.lowclip, highclip = p.highclip,
             interpolate = p.interpolate, nan_color = p.solidcolor)

    # The outline depends on the size of the object, not on its fields: it is computed again only
    # when the shape, the grid, the slice or the size changes, not at every frame of an animation.
    map!(size, p, :obj, :dims)
    map!(p, [:shape, :dims, :grid, :slice, :shaperesolution], [:levelset, :segments]) do shape, dims, grid, slice, r
        return _outline(shape, dims, _grid(dims, grid), _slice(dims, slice), r)
    end
    map!(l -> l[1], p, :levelset, :level_x)
    map!(l -> l[2], p, :levelset, :level_y)
    map!(l -> l[3], p, :levelset, :level_values)
    contour!(p, p.level_x, p.level_y, p.level_values; levels = [0.0], color = p.shapecolor,
             linewidth = p.shapewidth)
    linesegments!(p, p.segments; color = p.shapecolor, linewidth = p.shapewidth)
    return p
end

# The colour bar follows the heatmap (the first child), not the outline
Makie.extract_colormap(p::FieldPlot) = Makie.extract_colormap(p.plots[1])

# ---- animation ----

function animate!(advance, obj::PlotObject, nsteps::Integer; every::Integer = 10,
                  field::Symbol = default_field(obj), path = nothing, framerate::Integer = 30,
                  figure = (;), axis = (;), colorbar::Bool = true, kwargs...)
    nsteps >= 0 || throw(ArgumentError("nsteps must be non-negative: $nsteps"))
    every >= 1 || throw(ArgumentError("every must be positive: $every"))
    source = Observable(obj)
    done = Ref(0)
    title = Observable(_title(field, 0))
    fig = Figure(; figure...)
    ax = Axis(fig[1, 1]; aspect = DataAspect(), title, axis...)
    plt = fieldplot!(ax, source, field; kwargs...)
    colorbar && Colorbar(fig[1, 2], plt)
    nframes = cld(nsteps, every)
    function frame!(_)
        n = min(every, nsteps - done[])
        n > 0 || return nothing
        advance(n)
        done[] += n
        notify(source)
        title[] = _title(field, done[])
        return nothing
    end
    if path === nothing
        display(fig)
        for i in 1:nframes
            frame!(i)
            yield()
        end
    else
        ## the first frame shows the initial state
        record(fig, path, 0:nframes; framerate) do i
            i == 0 || frame!(i)
        end
    end
    return fig
end

animate!(obj::PlotObject, nsteps::Integer; kwargs...) = animate!(n -> step!(obj, n), obj, nsteps; kwargs...)

_title(field::Symbol, n::Integer) = "$field, step $n"

end
