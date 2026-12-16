# Two-dimensional fields ready to be drawn (issue #172). Nothing here draws: the plotting extensions
# (LatticeBoltzmannPlotsExt for Plots.jl, LatticeBoltzmannMakieExt for Makie) call `field2d` and only
# turn its result into series, so every backend shows the same quantities on the same axes.

# Sources that `field2d` accepts, and the quantity drawn when no name is given
const _FieldSource = Union{Simulation,ScalarField,PhaseField,TwoPhase}
_default_field(::Simulation) = :speed
_default_field(::Union{ScalarField,PhaseField,TwoPhase}) = :scalar

_field_names(::Simulation) = (:speed, :ux, :uy, :uz, :vorticity, :density, :pressure)
_field_names(::Union{ScalarField,PhaseField}) = (:scalar,)
_field_names(::TwoPhase) = (:scalar, :speed, :ux, :uy, :uz, :vorticity, :density, :pressure)

"""
    field2d(source, name = :speed; coordinates = nothing, slice = nothing, outline = true)

A two-dimensional field of `source` as plain arrays, ready to be drawn with any plotting package.
The plotting extensions (Plots.jl: `heatmap(sim, :vorticity)`, see the manual page
"Visualization with Plots.jl"; Makie: [`fieldplot`](@ref)) draw exactly what this returns.

`source` is a `Simulation`, a `ScalarField`, a `PhaseField` or a `TwoPhase`. `name` is one of

- `:speed` (the default for `Simulation`): the magnitude of the velocity `|u|`
- `:ux`, `:uy`, `:uz`: a component of the velocity
- `:vorticity`: `∂u_y/∂x - ∂u_x/∂y` by central differences (grid spacing 1). The differences wrap
  around the periodic edges of the domain, as in [`vorticity`](@ref), except along an axis with
  open-boundary nodes (`velocity_bc`, `density_bc`) on its end faces, which cut the periodic
  connection: there they are one-sided at the ends. On a slice of a 3D field, the component of the
  vorticity normal to the slice
- `:density`: the density `ρ`
- `:pressure`: the pressure, `(ρ - 1)/3` for a `Simulation` (as [`pressure`](@ref) for a `TwoPhase`)
- `:scalar` (the default for `ScalarField`, `PhaseField` and `TwoPhase`): the scalar or the phase
  field

The velocity quantities and `:density`/`:pressure` need a `Simulation` or a `TwoPhase`. All values are
in lattice units.

Returns a named tuple `(; x, y, xlims, ylims, values, solid, outline, label, xlabel, ylabel)`:

- `x`, `y`: the coordinates of the node centres along the two axes of the plane. Node indices
  (`1:n`) by default, or physical coordinates `origin + (i - 1/2) spacing` with
  `coordinates = grid` (a [`Grid`](@ref), usually the one given to `Simulation(...; shape, grid)`)
- `xlims`, `ylims`: the edges of the domain, half a node spacing beyond the outermost centres
- `values`: a `Matrix{Float64}` of size `(length(x), length(y))` (first index along `x`), with
  `NaN` at solid nodes so that they are left blank
- `solid`: a `Matrix{Bool}` of the solid nodes of the plane
- `outline`: `nothing` or a named tuple `(; x, y, level)`; the outline of the bodies is the zero
  contour of `level` (positive in the fluid). With `outline = true` (the default) it is the outline
  of the solid nodes, halfway between solid and fluid nodes, where the walls of halfway bounce-back
  lie; `nothing` if the plane has no solid node. With `outline = shape` (an `AbstractShape`, for
  example the `shape` given to `Simulation`) it is the surface of the shape, sampled at up to four
  points per node spacing (fewer above 256 nodes along an axis). `outline = false` gives `nothing`
- `label`, `xlabel`, `ylabel`: names of the quantity and of the axes (Plots shows `label` as the
  title)

For a 3D source, `slice = axis => index` selects the plane through node `index` normal to the axis
`axis` (1, 2 or 3); the default is the middle plane normal to the third axis. The two remaining axes
become `x` and `y` in increasing order. 2D sources take no `slice`.
"""
function field2d(src::_FieldSource, name::Symbol = _default_field(src);
                 coordinates = nothing, slice = nothing, outline = true)
    _check_field(src, name)
    solid3 = issolid(src)
    dims = size(solid3)
    D = length(dims)
    coordinates === nothing || (coordinates isa Grid{D} && size(coordinates) == dims) ||
        throw(ArgumentError("coordinates must be a Grid with the same dims $dims as the source"))
    axis, index = _plane(dims, slice)
    ## the two axes of the plane, in increasing order
    a, b = D == 2 ? (1, 2) : filter(!=(axis), (1, 2, 3))
    cut(A) = D == 2 ? A : selectdim(A, axis, index)
    solid = Matrix{Bool}(cut(solid3))

    values = Matrix{Float64}(_quantity(src, name, cut, D, a, b, axis))
    values[solid] .= NaN

    x, y = _axis_coordinates(coordinates, dims, a), _axis_coordinates(coordinates, dims, b)
    xlims, ylims = _axis_edges(coordinates, dims, a), _axis_edges(coordinates, dims, b)
    xlabel, ylabel = _axis_label(coordinates, a), _axis_label(coordinates, b)
    contour = _outline(outline, solid, x, y, coordinates, dims, a, b, axis, index)
    return (; x, y, xlims, ylims, values, solid, outline = contour, label = _field_label(name, D, axis),
            xlabel, ylabel)
end

# Also used by the Makie extension, to check the name before the plot is built
function _check_field(src::_FieldSource, name::Symbol)
    name in _field_names(src) || throw(ArgumentError(
        "unknown field $(repr(name)) for $(nameof(typeof(src))); use one of $(join(repr.(_field_names(src)), ", "))"))
    name === :uz && _spacedim(src) == 2 && throw(ArgumentError(":uz needs a 3D source"))
    return nothing
end

field2d(src, name::Symbol = :speed; kwargs...) = throw(ArgumentError(
    "field2d takes a Simulation, a ScalarField, a PhaseField or a TwoPhase, not a $(typeof(src))"))

function _plane(dims, slice)
    D = length(dims)
    if D == 2
        slice === nothing || throw(ArgumentError("slice is only for 3D sources"))
        return 0, 0
    end
    slice === nothing && return 3, cld(dims[3], 2)
    slice isa Pair{<:Integer,<:Integer} ||
        throw(ArgumentError("slice must be a pair axis => index, for example 3 => 16: $(repr(slice))"))
    axis, index = slice
    1 <= axis <= 3 || throw(ArgumentError("the axis of slice must be 1, 2 or 3: $axis"))
    1 <= index <= dims[axis] ||
        throw(ArgumentError("the index of slice must lie in 1:$(dims[axis]) along axis $axis: $index"))
    return Int(axis), Int(index)
end

_velocity_source(src::Union{Simulation,TwoPhase}) = src
_velocity_source(src) = throw(ArgumentError(
    "velocity, density and pressure are only available for a Simulation or a TwoPhase, not a $(nameof(typeof(src)))"))

_pressure(sim::Simulation) = (density(sim) .- 1) ./ 3
_pressure(tp::TwoPhase) = pressure(tp)

function _quantity(src, name, cut, D, a, b, axis)
    name === :scalar && return cut(scalar(src))
    name === :density && return cut(density(_velocity_source(src)))
    name === :pressure && return cut(_pressure(_velocity_source(src)))
    u = velocity(_velocity_source(src))
    component(d) = cut(selectdim(u, D + 1, d))
    if name === :speed
        return cut(sqrt.(dropdims(sum(abs2, u; dims = D + 1); dims = D + 1)))
    elseif name === :vorticity
        ## the curl of the in-plane components is the component of the vorticity normal to the plane;
        ## (a, b, axis) is a left-handed triple only for axis = 2
        periodic = _periodic_axes(_flags(src))
        ω = _curl(component(a), component(b), periodic[a], periodic[b])
        return axis == 2 ? -ω : ω
    end
    d = name === :ux ? 1 : name === :uy ? 2 : 3
    d <= D || throw(ArgumentError("$(repr(name)) needs a 3D source"))
    return component(d)
end

# Vorticity: an axis is periodic unless open-boundary nodes lie on one of its end faces (they cut the
# periodic connection). Central differences inside, wrapped across periodic edges, one-sided otherwise.
_flags(sim::Simulation) = Array(sim.flags)
_flags(tp::TwoPhase) = Array(tp.phase.flags)

function _periodic_axes(flags::AbstractArray{UInt8,D}) where {D}
    isopen(f) = (f & 0x03) == VELOCITY_BC || (f & 0x03) == DENSITY_BC
    return ntuple(d -> !any(isopen, selectdim(flags, d, 1)) && !any(isopen, selectdim(flags, d, size(flags, d))), D)
end

# ∂u_b/∂a - ∂u_a/∂b on a plane, `ua` and `ub` indexed [along a, along b]
function _curl(ua::AbstractMatrix, ub::AbstractMatrix, periodic_a::Bool, periodic_b::Bool)
    n1, n2 = size(ua)
    ω = zeros(Float64, n1, n2)
    for j in 1:n2, i in 1:n1
        ω[i, j] = _difference(k -> ub[k, j], i, n1, periodic_a) - _difference(k -> ua[i, k], j, n2, periodic_b)
    end
    return ω
end

function _difference(f, i, n, periodic)
    n == 1 && return 0.0
    if periodic || 1 < i < n
        return (Float64(f(mod1(i + 1, n))) - Float64(f(mod1(i - 1, n)))) / 2
    end
    return i == 1 ? Float64(f(2)) - Float64(f(1)) : Float64(f(n)) - Float64(f(n - 1))
end

_axis_coordinates(::Nothing, dims, a) = collect(1.0:dims[a])
_axis_coordinates(g::Grid, dims, a) = [Float64(g.origin[a] + (i - 1 / 2) * g.spacing) for i in 1:dims[a]]

_axis_edges(::Nothing, dims, a) = (0.5, dims[a] + 0.5)
_axis_edges(g::Grid, dims, a) = (Float64(g.origin[a]), Float64(g.origin[a] + dims[a] * g.spacing))

_axis_label(::Nothing, a) = ("i", "j", "k")[a]
_axis_label(::Grid, a) = ("x", "y", "z")[a]

# The label of a field without computing it (the title of the frames of a GIF)
_spacedim(::Union{Simulation{D},ScalarField{D},PhaseField{D},TwoPhase{D}}) where {D} = D
_field_label(src::_FieldSource, name, slice) =
    _field_label(name, _spacedim(src), slice isa Pair{<:Integer} && 1 <= first(slice) <= 3 ? Int(first(slice)) : 3)

function _field_label(name, D, axis)
    name === :vorticity && D == 3 && return "vorticity, " * ("x", "y", "z")[axis] * " component"
    labels = Dict(:speed => "speed |u|", :ux => "u_x", :uy => "u_y", :uz => "u_z", :vorticity => "vorticity ω",
                :density => "density ρ", :pressure => "pressure p", :scalar => "scalar φ")
    return get(labels, name, string(name))
end

# The zero contour of `level` is the outline of the bodies (`level > 0` in the fluid)
_outline(outline::Bool, solid, x, y, coordinates, dims, a, b, axis, index) =
    outline && any(solid) ? (; x, y, level = 0.5 .- solid) : nothing

function _outline(shape::AbstractShape, solid, x, y, coordinates, dims, a, b, axis, index)
    D = length(dims)
    shape isa AbstractShape{D} ||
        throw(ArgumentError("the dimension of the outline shape does not match the $(D)D source"))
    grid = coordinates === nothing ? Grid(dims) : coordinates
    ## positions in node units: node i is at s = i, so s from 1/2 to n + 1/2 covers the domain
    r = clamp(1024 ÷ max(dims[a], dims[b]), 1, 4)
    sa, sb = range(0.5, dims[a] + 0.5; length = r * dims[a] + 1), range(0.5, dims[b] + 0.5; length = r * dims[b] + 1)
    level = Matrix{Float64}(undef, length(sa), length(sb))
    for (j, t) in enumerate(sb), (i, s) in enumerate(sa)
        p = ntuple(d -> d == a ? s : d == b ? t : Float64(index), D)
        x_phys = grid.origin .+ (SVector{D,Float64}(p) .- 0.5) .* grid.spacing
        level[i, j] = sdf(shape, x_phys)
    end
    tocoord(s, d) = coordinates === nothing ? collect(Float64, s) : Float64.(grid.origin[d] .+ (s .- 0.5) .* grid.spacing)
    return (; x = tocoord(sa, a), y = tocoord(sb, b), level)
end

_outline(outline, args...) =
    throw(ArgumentError("outline must be true, false or an AbstractShape: $(repr(outline))"))
