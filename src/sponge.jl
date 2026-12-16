# Sponge layer: the viscosity varies from node to node.
#
# The collision operator is wrapped together with an array of per-node viscosity factors (`LocalViscosity`).
# Right before the collision, the kernel takes out "the operator of that node" with `local_collision(op, I)`.
# Plain operators are returned unchanged, so the code of simulations without a sponge does not change. Nor
# does the call to `collide`.
#
# All a collision operator needs is `scale_viscosity(op, s)` (returning the operator with the viscosity
# multiplied by `s`).

"""
    scale_viscosity(op, s)

Return the collision operator with the kinematic viscosity multiplied by `s`. With `s = 1` it is the same
as the original. It is called per node in a sponge layer (`sponge` of `Simulation`), so it must be a
branch-free function returning an isbits value.

When adding a collision operator, define this to support sponge layers (without it, giving `sponge` with
that operator is an error).
"""
function scale_viscosity end

# Multiply τ - 1/2 of the relaxation time τ = 1/ω by s: ω' = 2ω / (ω + s (2 - ω))
@inline scaled_rate(ω::T, s::T) where {T} = 2 * ω / (ω + s * (2 - ω))

@inline scale_viscosity(op::BGK{T}, s::T) where {T} = BGK{T}(scaled_rate(op.ω, s))
# Keep the magic parameter Λ = (τ⁺ - 1/2)(τ⁻ - 1/2): τ⁻ - 1/2 is multiplied by 1/s
@inline scale_viscosity(op::TRT{T}, s::T) where {T} =
    TRT{T}(scaled_rate(op.ωp, s), scaled_rate(op.ωm, 1 / s))
@inline scale_viscosity(op::Regularized{T}, s::T) where {T} = Regularized{T}(scaled_rate(op.ω, s))
@inline scale_viscosity(op::RecursiveRegularized{T}, s::T) where {T} =
    RecursiveRegularized{T}(scaled_rate(op.ω, s))
# Change only the shear relaxation rate; keep the relaxation rates of the bulk viscosity (`ωb`) and of the
# higher-order moments (`ωh`).
# The open-boundary stability limits were not measured for these two operators, so `open_boundary_limits`
# is not defined for them (no warning at construction).
@inline scale_viscosity(op::CentralMoment{T}, s::T) where {T} =
    CentralMoment{T}(scaled_rate(op.ω, s), op.ωb, op.ωh)
@inline scale_viscosity(op::Cumulant{T}, s::T) where {T} = Cumulant{T}(scaled_rate(op.ω, s), op.ωb, op.ωh)

"""
    LocalViscosity(op, scale)

A collision operator `op` paired with per-node viscosity factors `scale` (an array with the same dims as
the lattice). When `sponge` is given to `Simulation`, `sim.collision` has this type.
"""
struct LocalViscosity{C<:AbstractCollision,A} <: AbstractCollision
    op::C
    scale::A
end

# When passed to a kernel, convert the inner array to its device-side form
Adapt.adapt_structure(to, lv::LocalViscosity) = LocalViscosity(lv.op, Adapt.adapt(to, lv.scale))

viscosity(lv::LocalViscosity) = viscosity(lv.op)
shear_relaxation(lv::LocalViscosity) = shear_relaxation(lv.op)
base_collision(op::AbstractCollision) = op
base_collision(lv::LocalViscosity) = lv.op

"""
    local_collision(op, I)

The collision operator used at node `I`. Without a sponge layer, `op` itself.
"""
@inline local_collision(op::AbstractCollision, I) = op
@inline local_collision(lv::LocalViscosity, I) = scale_viscosity(lv.op, @inbounds(lv.scale[I]))

"""
    sponge_layer(n, width, factor; axis = 1, power = 2)

Build a function to pass as `sponge` to `Simulation`. Over the `width` nodes before the upper end of axis
`axis` (index `n`), the viscosity factor rises from 1 to `factor` along a curve of power `power` (1 at
indices up to `n - width`, `factor` at `n`).

```julia
Simulation(D2Q9(), (nx, ny); collision = TRT(ν = ν), sponge = sponge_layer(nx, 20, 5), ...)
```

The layer damps disturbances by viscosity only; it does not change how the boundary reflects. Vortices
spend a long time in it, as they travel at the flow speed, and short waves decay fast, as viscous damping
grows with the square of the wavenumber; long pressure waves pass almost unchanged. It is not an
acoustic absorbing layer. Measurements (`scripts/59_sponge_reflection.jl`, TRT,
`ν = 0.008`, inflow speed 0.04, density outlet):

- A plane pressure pulse is reflected almost fully by the density outlet. With `width = 80`,
  `factor = 50` the reflected amplitude drops from 0.74 to 0.31 for a pulse of half width 3 nodes, from
  0.96 to 0.67 for 10 nodes and from 0.98 to 0.93 for 30 nodes. With `width = 80`, `factor = 20` the
  decay rate of the quarter-wave resonance of a channel without walls (wavelength 4 times its length)
  barely changes. For layers 10 nodes wide or more, the added damping is described (within 0.07 in the
  reflected amplitude) by the area `(factor - 1) * width / (power + 1)` of the profile, as for BGK and
  TRT the sound attenuation is proportional to the viscosity; the shape matters mainly through this
  area. A very thin layer (`width` 2 with `factor` 50) does nothing.
- Vortex shedding behind a cylinder (Schäfer–Turek 2D-2, diameter 20 nodes): with or without a layer,
  the maximum drag coefficient changes by less than 0.1% and the maximum lift coefficient by less than
  0.3%. A layer of `width` 4 diameters and `factor` 20 cuts the upstream pressure amplitude at twice
  the shedding frequency to less than half (most of it likely comes from vortices crossing the outlet:
  with the outlet twice as far it is 9 times smaller), and brings the coefficients close to those of
  that longer channel.

Recommended: `width` of 2 to 4 times the size of the body whose wake leaves through the outlet,
`factor` 5 to 20 and the default `power = 2`. Raising the viscosity in the layer, `factor * ν`, above
about 0.16 (relaxation time about 1) adds little damping of short waves: for a wavelength of 10 nodes the
attenuation was proportional to `ν` up to 0.16, but only `0.29 ν` at `ν = 0.4`. To run past the
stability limit of an open boundary, choose `factor` so that `U / (factor * ν)` at the boundary is below
the limit (see [`Simulation`](@ref)). For
[`Cumulant`](@ref) and [`CentralMoment`](@ref) only the shear viscosity is scaled (the bulk rate `ωb` is
kept); with `Cumulant` the layer was measured to add less sound damping than with BGK or TRT. Keep the
region you measure outside the layer.
"""
function sponge_layer(n::Integer, width::Integer, factor::Real; axis::Integer = 1, power::Real = 2)
    width >= 1 || throw(ArgumentError("width must be at least 1: $width"))
    factor > 0 || throw(ArgumentError("factor must be positive: $factor"))
    isfinite(power) && power > 0 || throw(ArgumentError("power must be positive and finite: $power"))
    return (I...) -> 1 + (factor - 1) * clamp((I[axis] - (n - width)) / width, 0, 1)^power
end

# Build the array of per-node factors from `sponge` (a function, an array or a number). `nothing` if all are 1.
function _viscosity_scale(::Type{T}, sponge, sz::NTuple{D,Int}) where {T,D}
    sponge === nothing && return nothing
    sponge isa AbstractArray && size(sponge) != sz &&
        throw(ArgumentError("the size of sponge $(size(sponge)) does not match dims $sz"))
    scale = Array{T}(undef, sz)
    for I in CartesianIndices(sz)
        s = _at(sponge, I)
        s = s === nothing ? one(T) : T(s)
        isfinite(s) && s > 0 ||
            throw(ArgumentError("sponge (the viscosity factor) must be positive and finite: $s at node $(Tuple(I))"))
        scale[I] = s
    end
    return all(isone, scale) && !_keep_unit_scale(sponge) ? nothing : scale
end

# Whether to keep the array even if all factors are 1. Only the marker of the distributed run
# (distributed.jl) returns `true`.
_keep_unit_scale(sponge) = false
