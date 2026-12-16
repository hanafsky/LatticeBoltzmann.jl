# Plots with Makie.jl (issue #171).
#
# - `fieldplot(source, name; coordinates, outline, slice)`: a recipe drawing what `field2d` returns (the
#   quantities, axes and outlines are defined there, without drawing, and shared with the Plots.jl
#   extension): a heatmap with the solid nodes in a flat colour and the outline of the bodies on top.
#   Here `outline` can also be a triangle mesh, cut by the plane of a 3D slice.
# - `heatmap(source, name)`, `image`, `contour`, `contourf`, `surface`: conversions of `field2d` for
#   Makie's own plots; `volume(source, name)` and `contour(source, name; levels)` (isosurfaces) for 3D
#   sources, with the whole field.
# - `mesh(geometry)` / `wireframe(geometry)` for a `TriangleMesh`, a `CADGeometry` or a `Region`.
# - `animate!(source, name; frames, every, path)`: live drawing or a video while the simulation runs,
#   with the arguments of `gif` of the Plots.jl extension.
module LatticeBoltzmannMakieExt

using LatticeBoltzmann
using LatticeBoltzmann: _FieldSource, _default_field, _check_field, _spacedim, _field3d, _plane, Grid,
                        TriangleMesh, CADGeometry, Region
import LatticeBoltzmann: fieldplot, fieldplot!, animate!
using Makie
using Makie: GeometryBasics, automatic

# ---- conversions for Makie's own plots ----

# A plane as (x, y, values) from `field2d` (node i at x = i, or physical coordinates are not available
# here: give `coordinates` to `fieldplot`). An image takes the edges of the domain instead.
const Plot2D = Union{Heatmap,Image,Contour,Contourf,Surface}

function _convert_2d(P, src::_FieldSource, name::Symbol)
    d = field2d(src, name; outline = false)
    P <: Image && return Makie.convert_arguments(P, d.xlims, d.ylims, d.values)
    return Makie.convert_arguments(P, d.x, d.y, d.values)
end

# A whole 3D field as (x, y, z, values), where x, y, z are the edges of the domain, `(1/2, n + 1/2)`:
# Makie places the cells of a volume between them, so node i lands at i, as in `field2d`. Solid nodes
# are 0 instead of NaN: the volume renderers do not skip NaN.
function _convert_3d(P, src::_FieldSource, name::Symbol)
    values = _field3d(src, name)
    edges = map(n -> (0.5, n + 0.5), size(values))
    return Makie.convert_arguments(P, edges..., values)
end

Makie.convert_arguments(P::Type{<:Plot2D}, src::_FieldSource, name::Symbol) = _convert_2d(P, src, name)
Makie.convert_arguments(P::Type{<:Plot2D}, src::_FieldSource) = _convert_2d(P, src, _default_field(src))
Makie.convert_arguments(P::Type{<:Volume}, src::_FieldSource, name::Symbol) = _convert_3d(P, src, name)
Makie.convert_arguments(P::Type{<:Volume}, src::_FieldSource) = _convert_3d(P, src, _default_field(src))

# `Contour` is both the contour lines of a plane and the isosurfaces of a 3D field
Makie.convert_arguments(P::Type{<:Contour}, src::_FieldSource, name::Symbol) =
    _spacedim(src) == 3 ? _convert_3d(P, src, name) : _convert_2d(P, src, name)
Makie.convert_arguments(P::Type{<:Contour}, src::_FieldSource) =
    Makie.convert_arguments(P, src, _default_field(src))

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

const MeshLike = Union{TriangleMesh,CADGeometry,Region}
_mesh_of(m::TriangleMesh) = m
_mesh_of(g::Union{CADGeometry,Region}) = g.mesh

Makie.convert_arguments(::Type{<:Mesh}, m::MeshLike) = (_makie_mesh(_mesh_of(m)),)
Makie.convert_arguments(::Type{<:Wireframe}, m::MeshLike) = (_makie_mesh(_mesh_of(m)),)

# ---- fieldplot ----

"""
    fieldplot(source, name = :speed; coordinates, outline = true, slice, kwargs...)

Draws a field of a `Simulation`, `TwoPhase`, `ScalarField` or `PhaseField` as a heatmap (from
`field2d`), with the solid nodes in `solidcolor` and the outline of the bodies on top. See the
docstring of `LatticeBoltzmann.fieldplot` for the arguments.
"""
@recipe FieldPlot (source, name) begin
    "A `Grid` for axes in physical coordinates, as in `field2d`. `nothing`: node indices."
    coordinates = nothing
    "`true` (solid nodes), `false`, a shape (SDF), or a `TriangleMesh`/`CADGeometry`/`Region` (3D slices)."
    outline = true
    "For a 3D source, the plane `axis => index`, as in `field2d`. `nothing`: the middle plane normal to z."
    slice = nothing
    "Colour of the solid nodes."
    solidcolor = :gray70
    "Colour of the outline."
    outlinecolor = :black
    "Line width of the outline."
    outlinewidth = 1.5
    "Colour map. `automatic`: `:balance` for the vorticity, `:viridis` otherwise."
    colormap = automatic
    "Colour range. `automatic`: symmetric about zero for the vorticity, the range of the values otherwise."
    colorrange = automatic
    colorscale = identity
    lowclip = automatic
    highclip = automatic
    interpolate = false
end

# Check the name here, so that a wrong one is a plain `ArgumentError` rather than an error inside
# the compute graph of the plot
function Makie.convert_arguments(::Type{<:FieldPlot}, src::_FieldSource, name::Symbol)
    _check_field(src, name)
    return (src, name)
end
Makie.convert_arguments(P::Type{<:FieldPlot}, src::_FieldSource) =
    Makie.convert_arguments(P, src, _default_field(src))

const NO_LEVELS = (Float64[], Float64[], zeros(Float64, 0, 0))

# The heatmap and the zero level set of the outline, from `field2d`. The heatmap gets the edges of the
# cells, from the edges of the domain in `field2d` (Makie would guess them from the centres, wrongly
# for an axis of one node). A triangle mesh is not a shape of `field2d`; it is drawn as segments
# instead (`_segments`).
function _field(src, name, coordinates, slice, outline)
    d = field2d(src, name; coordinates, slice, outline = outline isa MeshLike ? false : outline)
    xs = range(d.xlims...; length = length(d.x) + 1)
    ys = range(d.ylims...; length = length(d.y) + 1)
    o = d.outline
    return xs, ys, d.values, o === nothing ? NO_LEVELS : (o.x, o.y, o.level)
end

# The segments where the triangles of a mesh cross the plane drawn, in the coordinates of `field2d`:
# physical with `coordinates`, otherwise node units with the mesh placed by `Grid(dims)` (node i at
# x = i - 1/2), as `field2d` places a shape
_segments(outline, dims, coordinates, slice) = Point2f[]

function _segments(outline::MeshLike, dims, coordinates, slice)
    length(dims) == 3 || throw(ArgumentError("a triangle mesh can only outline a slice of a 3D source"))
    grid = coordinates === nothing ? Grid(dims) : coordinates
    shift = coordinates === nothing ? 0.5 : 0.0
    m = _mesh_of(outline)
    a, index = _plane(dims, slice)
    i, j = filter(!=(a), (1, 2, 3))
    c = grid.origin[a] + (index - 0.5) * grid.spacing
    segments = Point2f[]
    for f in m.faces
        v = (m.vertices[f[1]], m.vertices[f[2]], m.vertices[f[3]])
        s = map(p -> p[a] - c, v)
        crossing = Point2f[]
        for (p, q) in ((1, 2), (2, 3), (3, 1))
            if (s[p] < 0) != (s[q] < 0)
                x = v[p] + s[p] / (s[p] - s[q]) * (v[q] - v[p])
                push!(crossing, Point2f(x[i] + shift, x[j] + shift))
            end
        end
        length(crossing) == 2 && append!(segments, crossing)
    end
    return segments
end

# The colour range of the vorticity is symmetric about zero. Always a tuple for it, also for a flow at
# rest: the compute graph keeps the type of the first value.
function _colorrange(name, values, colorrange)
    colorrange === automatic || return colorrange
    name === :vorticity || return automatic
    m = maximum(v -> isfinite(v) ? abs(v) : 0.0, values; init = 0.0)
    m = m > 0 ? m : 1.0
    return (-m, m)
end

function Makie.plot!(p::FieldPlot)
    map!(_field, p, [:source, :name, :coordinates, :slice, :outline], [:xs, :ys, :values, :levelset])
    map!(p, [:name, :colormap], :heatmap_colormap) do name, colormap
        return colormap === automatic ? (name === :vorticity ? :balance : :viridis) : colormap
    end
    map!(_colorrange, p, [:name, :values, :colorrange], :heatmap_colorrange)
    heatmap!(p, p.xs, p.ys, p.values; colormap = p.heatmap_colormap, colorrange = p.heatmap_colorrange,
             colorscale = p.colorscale, lowclip = p.lowclip, highclip = p.highclip,
             interpolate = p.interpolate, nan_color = p.solidcolor)
    map!(l -> l[1], p, :levelset, :level_x)
    map!(l -> l[2], p, :levelset, :level_y)
    map!(l -> l[3], p, :levelset, :level_values)
    contour!(p, p.level_x, p.level_y, p.level_values; levels = [0.0], color = p.outlinecolor,
             linewidth = p.outlinewidth)
    # The cut of a mesh depends on the size of the source, not on its fields: it is computed again
    # only when the outline, the coordinates, the slice or the size changes, not at every frame
    map!(src -> size(src), p, :source, :dims)
    map!(_segments, p, [:outline, :dims, :coordinates, :slice], :segments)
    linesegments!(p, p.segments; color = p.outlinecolor, linewidth = p.outlinewidth)
    return p
end

# The colour bar follows the heatmap (the first child), not the outline
Makie.extract_colormap(p::FieldPlot) = Makie.extract_colormap(p.plots[1])

# ---- animation ----

function animate!(advance!, src::_FieldSource, name::Symbol = _default_field(src); frames::Integer = 50,
                  path = nothing, fps::Real = 15, loop::Integer = 0, figure = (;), axis = (;),
                  colorbar::Bool = true, kwargs...)
    frames >= 1 || throw(ArgumentError("frames must be at least 1: $frames"))
    ## the labels of the quantity and of the axes, as field2d gives them
    d = field2d(src, name; coordinates = get(kwargs, :coordinates, nothing), slice = get(kwargs, :slice, nothing),
                outline = false)
    label = d.label
    title = Observable("$label, step $(src.nsteps)")
    source = Observable(src)
    fig = Figure(; figure...)
    ax = Axis(fig[1, 1]; aspect = DataAspect(), title, xlabel = d.xlabel, ylabel = d.ylabel, axis...)
    plt = fieldplot!(ax, source, name; kwargs...)
    colorbar && Colorbar(fig[1, 2], plt)
    ## the first frame is the current state
    function frame!(k)
        k == 1 && return nothing
        advance!(src)
        notify(source)
        title[] = "$label, step $(src.nsteps)"
        return nothing
    end
    if path === nothing
        display(fig)
        for k in 1:frames
            frame!(k)
            sleep(1 / fps)
        end
    else
        ## `loop` (0: forever, -1: once) exists for GIFs only
        options = endswith(lowercase(string(path)), ".gif") ? (; loop) : (;)
        record(frame!, fig, path, 1:frames; framerate = round(Int, fps), options...)
    end
    return fig
end

function animate!(src::_FieldSource, name::Symbol = _default_field(src); every::Integer = 10, kwargs...)
    every >= 1 || throw(ArgumentError("every must be at least 1: $every"))
    return animate!(s -> step!(s, every), src, name; kwargs...)
end

# The positional `path` of `gif` in the Plots extension
animate!(src::_FieldSource, name::Symbol, path::AbstractString; kwargs...) = animate!(src, name; path, kwargs...)
animate!(advance!, src::_FieldSource, name::Symbol, path::AbstractString; kwargs...) =
    animate!(advance!, src, name; path, kwargs...)

end
