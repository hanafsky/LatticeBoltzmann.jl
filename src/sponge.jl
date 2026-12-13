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
