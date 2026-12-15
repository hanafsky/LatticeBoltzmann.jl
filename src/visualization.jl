# What the Makie extension (ext/LatticeBoltzmannMakieExt.jl) needs beyond `field2d` (src/fields2d.jl),
# without any plotting: the Q-criterion, whole 3D fields for volume plots and isosurfaces, and the
# names and docstrings of the plotting functions, whose methods are in the extension.

# ---- velocity gradient, with the differences of `field2d` ----

# `J[I, a, b] = ∂u_a/∂x_b` (lattice units) of a host velocity `u` of size `(dims..., D)`. Central
# differences, wrapped across the periodic edges, one-sided at the ends of an axis with open-boundary
# nodes on its end faces: the rule of `field2d(src, :vorticity)` (`_difference`, `_periodic_axes`).
function _velocity_gradient(u::AbstractArray, periodic::NTuple{D,Bool}) where {D}
    dims = size(u)[1:D]
    J = zeros(Float64, dims..., D, D)
    for b in 1:D, a in 1:D, I in CartesianIndices(dims)
        line(k) = u[CartesianIndex(ntuple(d -> d == b ? k : I[d], D)), a]
        J[I, a, b] = _difference(line, I[b], dims[b], periodic[b])
    end
    return J
end

_velocity_gradient(src::Union{Simulation,TwoPhase}) =
    _velocity_gradient(velocity(src), _periodic_axes(_flags(src)))

# Q = (‖Ω‖² - ‖S‖²)/2 = -(1/2) Σ_ab J_ab J_ba
function _q_criterion(J::AbstractArray{Float64}, D::Int)
    dims = size(J)[1:D]
    return [-sum(J[I, a, b] * J[I, b, a] for a in 1:D, b in 1:D) / 2 for I in CartesianIndices(dims)]
end

# |∇ × u|, 3D
_vorticity_magnitude(J::AbstractArray{Float64}) =
    [hypot(J[I, 3, 2] - J[I, 2, 3], J[I, 1, 3] - J[I, 3, 1], J[I, 2, 1] - J[I, 1, 2])
     for I in CartesianIndices(size(J)[1:3])]

"""
    q_criterion(sim)

The Q-criterion `Q = (‖Ω‖² - ‖S‖²) / 2` of the current velocity of a [`Simulation`](@ref) or a
[`TwoPhase`](@ref), as a host `Array{Float64}` of size `dims`, in lattice units (per time step
squared). `Ω` and `S` are the antisymmetric and symmetric parts of the velocity gradient. Vortex
cores are the regions with `Q > 0`, where rotation dominates strain; an isosurface of a small
positive `Q` shows them in 3D (with Makie, or as a mesh with [`isosurface`](@ref)).

The derivatives are those of `field2d(sim, :vorticity)`: central differences (grid spacing 1),
wrapped around the periodic edges, one-sided at the ends of an axis with open-boundary nodes on its
end faces. Solid nodes are not masked: set them yourself, for example `Q[issolid(sim)] .= 0`.
"""
q_criterion(src::Union{Simulation{D},TwoPhase{D}}) where {D} = _q_criterion(_velocity_gradient(src), D)

# ---- whole 3D fields (volume plots and isosurfaces of the Makie extension) ----

const _FlowSource = Union{Simulation,TwoPhase}

# The field `name` of a 3D source on all nodes, an `Array{Float64,3}` with `solid` at the solid nodes.
# The names and quantities are those of `field2d`, except that `:vorticity` is the magnitude
# `|∇ × u|`, and `:q_criterion` is added for a flow.
function _field3d(src::_FieldSource, name::Symbol; solid::Real = 0.0)
    _spacedim(src) == 3 || throw(ArgumentError(
        "a volume or an isosurface needs a 3D source; draw a 2D source with heatmap or fieldplot"))
    names = src isa _FlowSource ? (_field_names(src)..., :q_criterion) : _field_names(src)
    name in names || throw(ArgumentError(
        "unknown field $(repr(name)) for $(nameof(typeof(src))); use one of $(join(repr.(names), ", "))"))
    values = if name === :vorticity
        _vorticity_magnitude(_velocity_gradient(_velocity_source(src)))
    elseif name === :q_criterion
        q_criterion(_velocity_source(src))
    else
        Array{Float64,3}(_quantity(src, name, identity, 3, 1, 2, 3))
    end
    values[issolid(src)] .= solid
    return values
end

# ---- plotting functions (methods in the Makie extension) ----

"""
    fieldplot(source, name = :speed; coordinates, outline = true, slice, kwargs...)

Draw a field of a [`Simulation`](@ref), [`TwoPhase`](@ref), [`ScalarField`](@ref) or
[`PhaseField`](@ref) as a heatmap, with the solid nodes in a flat colour and the outline of the
bodies on top. Requires Makie (`using CairoMakie`, or `using GLMakie` for a window); the methods are
defined by the package extension `LatticeBoltzmannMakieExt`. The quantity, the axes and the outline
are those of [`field2d`](@ref), so the plot shows what the Plots.jl recipe `heatmap(source, name)`
shows. The default `name` is `:speed` for a `Simulation` and `:scalar` for a `ScalarField`,
`PhaseField` or `TwoPhase`.

`source` can also be an `Observable` holding the object: after advancing the simulation, `notify` it
to redraw (see [`animate!`](@ref)).

# Keyword arguments
- `coordinates`, `outline`, `slice`: as in [`field2d`](@ref): a [`Grid`](@ref) for axes in physical
  coordinates; `true` (the outline of the solid nodes), `false`, or a shape (the zero level of its
  SDF); `axis => index` for a plane of a 3D source. With Makie, `outline` can also be a
  [`TriangleMesh`](@ref), a [`CADGeometry`](@ref) or a region of one, drawn as the cut of its
  triangles by the plane of a 3D slice
- `solidcolor = :gray70`, `outlinecolor = :black`, `outlinewidth = 1.5`: the colours of the solid
  nodes and of the outline
- `colormap`, `colorrange`, `colorscale`, `lowclip`, `highclip`, `interpolate`: passed to the
  heatmap. The vorticity is drawn with the diverging colour map `:balance`, centred on zero, unless
  `colormap` or `colorrange` is given
"""
function fieldplot end

"""
    fieldplot!(ax, source, name = :speed; kwargs...)

[`fieldplot`](@ref) into an existing axis `ax` (or the current one, without `ax`).
"""
function fieldplot! end

"""
    animate!(source, name = :speed[, path]; frames = 50, every = 10, path = nothing, fps = 15, kwargs...)
    animate!(advance!, source, name[, path]; frames = 50, path = nothing, fps = 15, kwargs...)

Run `source` (a `Simulation`, `ScalarField`, `PhaseField` or `TwoPhase`) and draw the field `name`
with [`fieldplot`](@ref) at each of `frames` frames, live in the window of an interactive Makie
backend (GLMakie) or into the video file `path` (`.mp4`, `.gif`, `.webm` or `.mkv`; this works with
any backend, including CairoMakie). Requires Makie; the methods are defined by the package extension
`LatticeBoltzmannMakieExt`. Returns the figure. The arguments follow `gif` of the Plots.jl
extension (`frames`, `every`, `fps`, `loop` for a GIF, `path` also as the third argument), except
that `path` may be left out for live drawing.

The first frame is the current state; between frames the simulation advances by
`step!(source, every)`, or by `advance!(source)` in the second form, for example to carry a
[`ScalarField`](@ref) with a flow:

    animate!(dye, :scalar; frames = 100, path = "dye.mp4") do dye
        for _ in 1:20
            step!(sim)
            step!(dye, sim)
        end
    end

The fields are copied to the host only at the drawn frames, so a simulation on a GPU runs at full
speed in between. The other keyword arguments go to [`fieldplot`](@ref) (`coordinates`, `outline`,
`slice`, `colormap`, `colorrange`, ...); give `colorrange` to keep the colours fixed between
frames. `figure` and `axis` (named tuples) go to `Figure` and `Axis`, and `colorbar = false` leaves
out the colour bar. The title shows the field and the step count.
"""
function animate! end

# Without the extension, calling one of the plotting functions is a `MethodError` (they have no
# methods). Say what to load instead.
const _MAKIE_FUNCTIONS = (fieldplot, fieldplot!, animate!)

function _makie_hint(io::IO, exc::MethodError, _argtypes, _kwargs)
    ## `===`, not `in`: `exc.f` can be any callable object, and `==` with it may not return a Bool
    any(f -> f === exc.f, _MAKIE_FUNCTIONS) || return nothing
    Base.get_extension(@__MODULE__, :LatticeBoltzmannMakieExt) === nothing || return nothing
    print(io, "\n$(nameof(exc.f)) is defined by the Makie extension of LatticeBoltzmann: load a Makie ",
          "backend first (using CairoMakie, or using GLMakie for a live window).")
    return nothing
end

function __init__()
    Base.Experimental.register_error_hint(_makie_hint, MethodError)
    return nothing
end
