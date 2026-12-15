# Fields for plotting, without any plotting package: the derived quantities (vorticity, Q-criterion),
# the field selected by name with the solid nodes masked out, and the node coordinates of a grid.
# The plotting functions themselves (`fieldplot`, `animate!`) are defined by the Makie extension
# (ext/LatticeBoltzmannMakieExt.jl); only their names and docstrings are here.

# ---- velocity gradient ----

# `∂u_a/∂x_b` at the fluid node `I`, in lattice units. Central differences where both neighbours along
# `b` are fluid nodes inside the domain; a one-sided difference where only one of them is; 0 where
# neither is. Solid nodes and the edges of the domain are skipped instead of read, so the gradient
# next to a wall does not use the wall velocity at the solid node (which sits half a cell behind the
# wall), and open boundaries at the edges are not joined periodically.
@inline function _gradient(u::AbstractArray{T}, solid::AbstractArray{Bool,D}, I::CartesianIndex{D},
                           a::Int, b::Int) where {T,D}
    e = CartesianIndex(ntuple(d -> Int(d == b), Val(D)))
    n = size(solid, b)
    hasp = I[b] < n && !solid[I+e]
    hasm = I[b] > 1 && !solid[I-e]
    if hasp && hasm
        return (u[I+e, a] - u[I-e, a]) / 2
    elseif hasp
        return u[I+e, a] - u[I, a]
    elseif hasm
        return u[I, a] - u[I-e, a]
    else
        return zero(T)
    end
end

function _check_field_shape(u::AbstractArray, solid::AbstractArray{Bool,D}) where {D}
    size(u) == (size(solid)..., D) ||
        throw(ArgumentError("the velocity of size $(size(u)) does not match the solid mask of size $(size(solid))"))
    return nothing
end

# Vorticity from a host velocity array `u` (`(dims..., D)`) and solid mask: `(dims...)` in 2D,
# `(dims..., 3)` in 3D. Zero at solid nodes.
function _vorticity(u::AbstractArray{T}, solid::AbstractArray{Bool,2}) where {T}
    _check_field_shape(u, solid)
    ω = zeros(T, size(solid))
    for I in CartesianIndices(solid)
        solid[I] && continue
        ω[I] = _gradient(u, solid, I, 2, 1) - _gradient(u, solid, I, 1, 2)
    end
    return ω
end

function _vorticity(u::AbstractArray{T}, solid::AbstractArray{Bool,3}) where {T}
    _check_field_shape(u, solid)
    ω = zeros(T, size(solid)..., 3)
    for I in CartesianIndices(solid)
        solid[I] && continue
        ω[I, 1] = _gradient(u, solid, I, 3, 2) - _gradient(u, solid, I, 2, 3)
        ω[I, 2] = _gradient(u, solid, I, 1, 3) - _gradient(u, solid, I, 3, 1)
        ω[I, 3] = _gradient(u, solid, I, 2, 1) - _gradient(u, solid, I, 1, 2)
    end
    return ω
end

# Q = (‖Ω‖² - ‖S‖²)/2 = -(1/2) Σ_ab J_ab J_ba with J_ab = ∂u_a/∂x_b. Zero at solid nodes.
function _q_criterion(u::AbstractArray{T}, solid::AbstractArray{Bool,D}) where {T,D}
    _check_field_shape(u, solid)
    Q = zeros(T, size(solid))
    for I in CartesianIndices(solid)
        solid[I] && continue
        J = ntuple(k -> _gradient(u, solid, I, (k - 1) % D + 1, (k - 1) ÷ D + 1), Val(D * D))
        s = zero(T)
        for a in 1:D, b in 1:D
            s += J[(b-1)*D+a] * J[(a-1)*D+b]
        end
        Q[I] = -s / 2
    end
    return Q
end

# Objects with a velocity field
const FlowObject = Union{Simulation,TwoPhase}

"""
    vorticity(sim)

Vorticity of the current velocity of a [`Simulation`](@ref) or [`TwoPhase`](@ref), in lattice units
(per time step), as a host `Array`: `∂u_y/∂x - ∂u_x/∂y` of shape `dims` in 2D, the three components
of `∇ × u` (shape `(dims..., 3)`) in 3D. Zero at solid nodes.

Derivatives are central differences between neighbouring fluid nodes. Next to a solid node or at the
edge of the domain they become one-sided (the edges are not treated as periodic, since open
boundaries there cut the periodic connection), so the vorticity at a wall does not use the velocity
of the solid node, which lies half a cell behind the wall.
"""
vorticity(sim::FlowObject) = _vorticity(velocity(sim), issolid(sim))

"""
    q_criterion(sim)

The Q-criterion `Q = (‖Ω‖² - ‖S‖²) / 2` of the current velocity of a [`Simulation`](@ref) or
[`TwoPhase`](@ref), as a host `Array` of shape `dims`, in lattice units (per time step squared).
`Ω` and `S` are the antisymmetric and symmetric parts of the velocity gradient. Vortex cores are
the regions with `Q > 0`, where rotation dominates strain; an isosurface of a small positive `Q`
shows them in 3D. Zero at solid nodes. The derivatives are those of [`vorticity`](@ref).
"""
q_criterion(sim::FlowObject) = _q_criterion(velocity(sim), issolid(sim))

# ---- fields by name ----

_velocity_fields(D::Int) =
    D == 2 ? (:speed, :ux, :uy, :vorticity, :q_criterion) : (:speed, :ux, :uy, :uz, :vorticity, :q_criterion)

_field_names(::Simulation{D}) where {D} = (_velocity_fields(D)..., :density, :pressure)
_field_names(::TwoPhase{D}) where {D} = (:phase, _velocity_fields(D)..., :density, :pressure)
_field_names(::ScalarField) = (:scalar,)
_field_names(::PhaseField) = (:phase,)

"""
    default_field(obj)

The field drawn when no name is given: `:speed` for a [`Simulation`](@ref), `:scalar` for a
[`ScalarField`](@ref), `:phase` for a [`PhaseField`](@ref) or [`TwoPhase`](@ref).
"""
default_field(::Simulation) = :speed
default_field(::ScalarField) = :scalar
default_field(::Union{PhaseField,TwoPhase}) = :phase

function _check_field_name(obj, name::Symbol)
    names = _field_names(obj)
    name in names || throw(ArgumentError(
        "unknown field :$name for a $(nameof(typeof(obj))); use one of " * join(map(n -> ":$n", names), ", ")))
    return nothing
end

_component(name::Symbol) = name === :ux ? 1 : name === :uy ? 2 : 3

function _velocity_field(obj, name::Symbol, D::Int, solid)
    u = velocity(obj)
    T = float(eltype(u))
    if name === :speed
        return T[sqrt(sum(abs2, view(u, I, :))) for I in CartesianIndices(size(u)[1:D])]
    elseif name === :vorticity
        ω = _vorticity(u, solid)
        D == 2 && return ω
        return T[sqrt(ω[I, 1]^2 + ω[I, 2]^2 + ω[I, 3]^2) for I in CartesianIndices(size(u)[1:3])]
    elseif name === :q_criterion
        return _q_criterion(u, solid)
    else
        return T.(selectdim(u, D + 1, _component(name)))
    end
end

# The field `name` of `obj` on the host; `solid` is `issolid(obj)`, copied from the device once
_raw_field(sim::Simulation{D}, name::Symbol, solid) where {D} =
    name === :density ? density(sim) :
    name === :pressure ? (density(sim) .- 1) ./ 3 :
    _velocity_field(sim, name, D, solid)

_raw_field(tp::TwoPhase{D}, name::Symbol, solid) where {D} =
    name === :phase ? scalar(tp) :
    name === :density ? density(tp) :
    name === :pressure ? pressure(tp) :
    _velocity_field(tp, name, D, solid)

_raw_field(field::Union{ScalarField,PhaseField}, ::Symbol, solid) = scalar(field)

"""
    field_values(obj, name = default_field(obj); solid = NaN)

The field `name` of `obj` as a host `Array` of shape `dims`, ready for a plotting package. Solid
nodes are set to `solid` (`NaN` by default, which plotting packages draw as missing; pass `nothing`
to keep the values as they are). `obj` and the names it accepts:

- [`Simulation`](@ref): `:speed` (the magnitude of the velocity), `:ux`, `:uy`, `:uz` (velocity
  components; `:uz` in 3D only), `:vorticity` (`∂u_y/∂x - ∂u_x/∂y` in 2D, the magnitude
  `|∇ × u|` in 3D; see [`vorticity`](@ref)), `:q_criterion` ([`q_criterion`](@ref)), `:density`,
  and `:pressure` (`(ρ - 1)/3`)
- [`TwoPhase`](@ref): `:phase` (the phase field `φ`) and the names of a `Simulation`, with the
  density and pressure of [`density(::TwoPhase)`](@ref) and [`pressure`](@ref)
- [`ScalarField`](@ref): `:scalar` (the concentration or temperature)
- [`PhaseField`](@ref): `:phase`

All values are in lattice units. Every call copies the fields to the host, so for a simulation on a
GPU call it only at the steps that are drawn. This is the function behind the Makie extension
(`fieldplot`, `heatmap(sim, :speed)`); other plotting packages can use it the same way.
"""
function field_values(obj, name::Symbol = default_field(obj); solid = NaN)
    _check_field_name(obj, name)
    mask = issolid(obj)
    A = _raw_field(obj, name, mask)
    solid === nothing && return A
    T = float(eltype(A))
    out = T.(A)
    out[mask] .= T(solid)
    return out
end

"""
    node_coordinates(grid)

The coordinates of the nodes along each axis, as a tuple of ranges: node `i` of axis `d` lies at
`origin[d] + (i - 1/2) * spacing` (the cell centre, see [`Grid`](@ref)). For a simulation built
without `grid`, use `Grid(size(sim))`: the node `i` lies at `i - 1/2` and the domain spans `0` to
`n` in lattice units, which is what the plots of the Makie extension show without `grid`.
"""
node_coordinates(g::Grid{D}) where {D} =
    ntuple(d -> range(g.origin[d] + g.spacing / 2; step = g.spacing, length = g.dims[d]), Val(D))

# ---- plotting functions (methods in the Makie extension) ----

"""
    fieldplot(obj, name = default_field(obj); grid, shape, slice, kwargs...)
    fieldplot!(ax, obj, name; kwargs...)

Draw a field of a [`Simulation`](@ref), [`TwoPhase`](@ref), [`ScalarField`](@ref) or
[`PhaseField`](@ref) as a heatmap, with the solid nodes in a flat colour and the outline of `shape`
on top. Requires Makie (`using CairoMakie` or `using GLMakie`); the methods are defined by the package
extension `LatticeBoltzmannMakieExt`. `name` is one of the names of [`field_values`](@ref).

`obj` can also be an `Observable` holding the object: after advancing the simulation, `notify` it to
redraw (see [`animate!`](@ref)).

# Keyword arguments
- `grid`: the [`Grid`](@ref) of the simulation. The axes are then in physical coordinates
  (otherwise in lattice units, with node `i` at `i - 1/2`)
- `shape`: a shape given to `Simulation` (an SDF, a `TriangleMesh` or a `CADGeometry`), drawn as
  an outline: the zero level of the SDF, or the cut of the triangles by the plane of the slice
- `slice = (3, k)`: for a 3D object, the plane to draw: the axis normal to it (1, 2, 3 or `:x`,
  `:y`, `:z`) and the node index along that axis. Defaults to the middle of the last axis
- `solidcolor = :gray70`, `shapecolor = :black`, `shapewidth = 1.5`: colours of the solid nodes and
  of the outline
- `colormap`, `colorrange`, `colorscale`, `interpolate`: passed to the heatmap

All the plotting work is in the extension; the field itself comes from [`field_values`](@ref).
"""
function fieldplot end

"""
    fieldplot!(ax, obj, name = default_field(obj); kwargs...)

[`fieldplot`](@ref) into an existing axis `ax` (or the current one, without `ax`).
"""
function fieldplot! end

"""
    animate!([advance,] obj, nsteps; every = 10, field = default_field(obj), path = nothing,
             framerate = 30, kwargs...)

Run `obj` for `nsteps` time steps and draw the field `field` every `every` steps, live in the
window of an interactive Makie backend (GLMakie), or into the video or GIF file `path` (`.mp4`,
`.gif`, `.webm`, `.mkv`; this works with any backend, including CairoMakie). Requires Makie; the
methods are defined by the package extension `LatticeBoltzmannMakieExt`. Returns the figure.

`advance(n)` advances the computation by `n` steps; the default is `step!(obj, n)`. Pass a function
when one step involves more than `obj`, such as a [`ScalarField`](@ref) carried by a flow:

    animate!(field, 2000; every = 20) do n
        for _ in 1:n
            step!(sim)
            step!(field, sim)
        end
    end

The fields are copied to the host only at the drawn steps, so a simulation on a GPU runs at full
speed in between. The other keyword arguments go to [`fieldplot`](@ref) (`grid`, `shape`, `slice`,
`colormap`, `colorrange`, …); give `colorrange` to keep the colours fixed between frames.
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
