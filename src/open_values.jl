# Open boundaries that change in time (issue #152): replacing the values of `velocity_bc`, `density_bc`
# and of the velocity openings between steps.
#
# The given values live in the arrays the kernels already read: the velocity of a velocity-boundary node in
# `sim.u[I, :]`, the density of a density-boundary node in `sim.ρ[I]` (`open_boundary` in kernels.jl), and
# `write_macroscopic!` never overwrites them. So the step kernels are unchanged, and replacing the values is
# a write into those entries. The nodes and a base copy of the values are kept on the backend, so that
# - a new function costs one evaluation on the host, one copy of the values of the boundary nodes only
#   (not of the whole field) and one small kernel, and
# - a new scale (`scale`, e.g. a profile times `sin(ωt)`, or a ramp) costs one small kernel and no transfer.

"""
    OpenValues

The open-boundary nodes of a [`Simulation`](@ref) and the base values given there, kept so that
[`set_velocity_bc!`](@ref) and [`set_density_bc!`](@ref) can replace the values between steps. The node
lists are linear indices into the arrays of the domain; `vbase` holds the velocities of the velocity
boundary (node `k`, component `d` at `k + (d - 1) nv`) and `dbase` the densities of the density boundary.
"""
struct OpenValues{D,T,I<:AbstractVector{Int},A<:AbstractVector{T}}
    ## Host copy of the node flags, for the checks of a new function
    flags::Array{UInt8,D}
    vnodes::I
    vbase::A
    dnodes::I
    dbase::A
    ## Host buffers for the values evaluated from a function, copied to `vbase` and `dbase` in one copy each
    vbuf::Vector{T}
    dbuf::Vector{T}
    ## The smallest and largest base density (on the host), to check that a scale keeps the density positive
    drange::Vector{T}
end

function OpenValues(backend, flags::Array{UInt8,D}, ρ::Array{T,D}, u::Array{T}) where {D,T}
    L = LinearIndices(flags)
    vn = [L[I] for I in CartesianIndices(flags) if _isopen(flags[I]) && node_kind(flags[I]) == VELOCITY_BC]
    dn = [L[I] for I in CartesianIndices(flags) if _isopen(flags[I]) && node_kind(flags[I]) == DENSITY_BC]
    N = length(flags)
    vbuf = T[u[n + (d - 1) * N] for d in 1:D for n in vn]
    dbuf = T[ρ[n] for n in dn]
    dev(A) = (B = KA.allocate(backend, eltype(A), size(A)); isempty(A) || copyto!(B, A); B)
    vnodes, vbase = dev(vn), dev(vbuf)
    return OpenValues{D,T,typeof(vnodes),typeof(vbase)}(copy(flags), vnodes, vbase, dev(dn), dev(dbuf), vbuf,
                                                        dbuf, _extrema(dbuf))
end

_extrema(x::Vector{T}) where {T} = isempty(x) ? T[1, 1] : collect(T, extrema(x))

@inline _isopen(t::UInt8) = t != FLUID && t != SOLID

# Write `u[n, d] = s * base[k + (d - 1) nv]` at the `k`-th velocity-boundary node `n`
@inline function _set_open_velocity!(u::AbstractArray{T,M}, nodes, base, s::T, k) where {T,M}
    N = length(u) ÷ size(u, M)
    nv = length(nodes)
    n = @inbounds nodes[k]
    ntuple(@inline(d -> (@inbounds u[n + (d - 1) * N] = s * base[k + (d - 1) * nv]; nothing)), Val(M - 1))
    return nothing
end

# Write `ρ[n] = 1 + s (base[k] - 1)` at the `k`-th density-boundary node `n`. With `s = 1` this is `base[k]`
# exactly (the subtraction and the addition are exact for a density between 1/2 and 2).
@inline function _set_open_density!(ρ::AbstractArray{T}, nodes, base, s::T, k) where {T}
    @inbounds ρ[nodes[k]] = 1 + s * (base[k] - 1)
    return nothing
end

@kernel inbounds = true function open_velocity_kernel!(u, @Const(nodes), @Const(base), s)
    k = @index(Global, Linear)
    _set_open_velocity!(u, nodes, base, s, k)
end

@kernel inbounds = true function open_density_kernel!(ρ, @Const(nodes), @Const(base), s)
    k = @index(Global, Linear)
    _set_open_density!(ρ, nodes, base, s, k)
end

# The scale in the precision of the simulation, checked after the conversion
function _open_scale(::Type{T}, scale::Real) where {T}
    s = T(scale)
    isfinite(s) || throw(ArgumentError("scale must be finite (in the precision $T of the Simulation), got $scale"))
    return s
end

# A scale `s` gives densities `1 + s (ρ_b - 1)` from base densities between `lo` and `hi`; they must stay
# positive and finite
function _check_density_scale(lo::T, hi::T, s::T) where {T}
    a, b = 1 + s * (lo - 1), 1 + s * (hi - 1)
    (min(a, b) > 0 && isfinite(max(a, b))) || throw(ArgumentError(
        "scale = $s makes the density of the density boundary $(min(a, b)) (from base densities between $lo " *
        "and $hi); it must stay positive"))
    return nothing
end

_nvelocity(::Nothing) = 0
_nvelocity(ov::OpenValues) = length(ov.vnodes)
_ndensity(::Nothing) = 0
_ndensity(ov::OpenValues) = length(ov.dnodes)

# Evaluate `velocity_bc` on the host at every non-solid node, as at construction, and write the values of
# the velocity-boundary nodes into the host buffer (nothing is written to the simulation). `label` turns a
# node into the indices shown in the messages (global indices for the distributed run).
function _velocity_values!(flags::Array{UInt8,D}, buf::Vector{T}, velocity_bc, label = Tuple) where {D,T}
    nv = length(buf) ÷ D
    k = 0
    for I in CartesianIndices(flags)
        t = flags[I]
        t == SOLID && continue
        v = velocity_bc(Tuple(I)...)
        if _isopen(t) && node_kind(t) == VELOCITY_BC
            v === nothing && throw(ArgumentError(
                "velocity_bc returned nothing at the velocity-boundary node $(label(I)); the boundary nodes are " *
                "fixed when the Simulation is built, and every one of them needs a value"))
            (v isa Union{Tuple,AbstractVector} && length(v) == D) || throw(ArgumentError(
                "velocity_bc must return a tuple of length $D or nothing: got $v at node $(label(I))"))
            vI = SVector{D,T}(Tuple(v))
            all(isfinite, vI) || throw(ArgumentError("the velocity of velocity_bc is not finite at node $(label(I))"))
            k += 1
            for d in 1:D
                buf[k+(d-1)*nv] = vI[d]
            end
        elseif v !== nothing
            throw(ArgumentError(
                "velocity_bc returned a value at node $(label(I)), which is not a velocity-boundary node; " *
                "the boundary nodes are fixed when the Simulation is built, so return nothing there"))
        end
    end
    return nothing
end

function _density_values!(flags::Array{UInt8,D}, buf::Vector{T}, density_bc, label = Tuple) where {D,T}
    k = 0
    for I in CartesianIndices(flags)
        t = flags[I]
        t == SOLID && continue
        ρ = density_bc(Tuple(I)...)
        if _isopen(t) && node_kind(t) == DENSITY_BC
            ρ === nothing && throw(ArgumentError(
                "density_bc returned nothing at the density-boundary node $(label(I)); the boundary nodes are " *
                "fixed when the Simulation is built, and every one of them needs a value"))
            (ρ isa Real && isfinite(T(ρ)) && T(ρ) > 0) || throw(ArgumentError(
                "density_bc must return a positive finite number or nothing: got $ρ at node $(label(I))"))
            k += 1
            buf[k] = T(ρ)
        elseif ρ !== nothing
            throw(ArgumentError(
                "density_bc returned a value at node $(label(I)), which is not a density-boundary node; " *
                "the boundary nodes are fixed when the Simulation is built, so return nothing there"))
        end
    end
    return nothing
end

# The steps of a replacement: `_prepare_*` evaluates the function (if any) into the host buffer and checks
# everything, writing nothing to the simulation; `_commit_*` copies a new base (one copy) and writes the
# values times `s` into `u` or `ρ`. A distributed run prepares on every rank inside `collectively` before
# any rank commits. `label` gives the indices shown in the messages (global indices for the distributed run).
function _prepare_velocity!(sim::Simulation, velocity_bc, label = Tuple)
    velocity_bc === nothing && return nothing
    _velocity_values!(_open_check_target(sim, :velocity)..., velocity_bc, label)
    return nothing
end

# Returns the range of the base densities after the replacement
function _prepare_density!(sim::Simulation{D,Q,T}, density_bc, s::T, label = Tuple) where {D,Q,T}
    flags, buf = _open_check_target(sim, :density)
    density_bc === nothing || _density_values!(flags, buf, density_bc, label)
    ov = sim.open_values
    lo, hi = density_bc === nothing ? (ov === nothing ? (one(T), one(T)) : Tuple(ov.drange)) : Tuple(_extrema(buf))
    _check_density_scale(lo, hi, s)
    return (lo, hi)
end

# The flags and the host buffer to evaluate a new function into. A rank of a distributed run without
# open-boundary nodes of its own has no `OpenValues`: its flags are fetched to check that the function gives
# `nothing` everywhere, into an empty buffer.
function _open_check_target(sim::Simulation, kind::Symbol)
    ov = sim.open_values
    ov === nothing && return Array(sim.flags), eltype(sim)[]
    return ov.flags, kind === :velocity ? ov.vbuf : ov.dbuf
end

function _commit_velocity!(sim::Simulation, s, newbase::Bool)
    ov = sim.open_values
    _nvelocity(ov) == 0 && return nothing
    newbase && copyto!(ov.vbase, ov.vbuf)
    open_velocity_kernel!(sim.backend)(sim.u, ov.vnodes, ov.vbase, s; ndrange = length(ov.vnodes))
    ## Kernels on the backend run in the order of launch, so the next step sees the new values. Only a new
    ## base (copied from the host buffer, which the next call overwrites) waits here: a scale costs no round
    ## trip to the host. Host code that reads `sim.u` directly synchronizes first (`velocity` does)
    newbase && KA.synchronize(sim.backend)
    return nothing
end

function _commit_density!(sim::Simulation, s, newbase::Bool, range)
    ov = sim.open_values
    _ndensity(ov) == 0 && return nothing
    newbase && copyto!(ov.dbase, ov.dbuf)
    ov.drange .= range
    open_density_kernel!(sim.backend)(sim.ρ, ov.dnodes, ov.dbase, s; ndrange = length(ov.dnodes))
    newbase && KA.synchronize(sim.backend)
    return nothing
end

_no_velocity_nodes() = throw(ArgumentError(
    "this Simulation has no velocity-boundary node (velocity_bc); the open boundaries are fixed when it is built"))
_no_density_nodes() = throw(ArgumentError(
    "this Simulation has no density-boundary node (density_bc); the open boundaries are fixed when it is built"))

"""
    set_velocity_bc!(sim, velocity_bc; scale = 1)
    set_velocity_bc!(sim; scale)

Replace the velocities of the velocity boundary (`velocity_bc` of [`Simulation`](@ref)) between steps:
a pulsating inflow, a ramp at the start, and so on.

- With a function: `velocity_bc` is given as at construction (it takes the indices and returns a tuple of
  length `D` at the velocity-boundary nodes and `nothing` elsewhere). Its values become the *base*
  velocities, and the boundary gets `scale` times them.
- With `scale` alone: the boundary gets `scale` times the base velocities, the values of the last function
  (the one given at construction, or the last `set_velocity_bc!` with a function). No function is called
  and nothing is copied from the host: on a GPU this is one small kernel over the boundary nodes, cheap
  enough for every step.

The set of boundary nodes is fixed when the `Simulation` is built. The function is called at every
non-solid node, as at construction; it must return a value at every velocity-boundary node and
`nothing` at every other node (an `ArgumentError` otherwise, and nothing is changed). On a large 3D
lattice that loop takes time on the host, so for a value that only changes by a factor use `scale`. With
a function, the values of the boundary nodes (not the whole field) are copied to the backend in one copy.

The value given before a step is the velocity at the end of that step: before the step from time `n` to
`n + 1` (`sim.nsteps == n`), give the velocity at time `n + 1` (the boundary node is rebuilt from it at
the new time; compare [`set_wall_velocity!`](@ref), whose walls take the midpoint). This is the
convention checked against the Womersley solution in scripts/51_time_dependent_open_bc.jl.

```julia
## A pulsating inflow: a fixed profile times a factor that changes in time (no transfer per step)
inflow(i, j) = i == 1 && !wall(i, j) ? (4U * (j - 1.5) * (ny - 0.5 - j) / (ny - 2)^2, 0.0) : nothing
sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.05), solid = wall,
                 velocity_bc = inflow, density_bc = outflow)
for n in 0:nsteps-1
    set_velocity_bc!(sim; scale = 1 + 0.5 * sin(ω * (n + 1)))   ## the value at time n + 1
    step!(sim)
end

## A smooth start from rest (ramp) over the first Tr steps. Build with zero velocities on the inlet, so that
## the distributions of time 0 are at rest there too, then make the profile the base with scale 0
rest(i, j) = inflow(i, j) === nothing ? nothing : (0.0, 0.0)
sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.05), solid = wall,
                 velocity_bc = rest, density_bc = outflow)
set_velocity_bc!(sim, inflow; scale = 0)
for n in 0:nsteps-1
    t = n + 1
    set_velocity_bc!(sim; scale = t < Tr ? (1 - cos(π * t / Tr)) / 2 : 1)
    step!(sim)
end
```

Only the given values change: the distributions of the boundary nodes at the current time (set at
construction from the values of `velocity_bc`) are read by the next step as they are.

`velocity(sim)` shows the new values at the boundary nodes right away. The values are written by a kernel
that is not waited for; the next kernel on the backend runs after it. The stability warning of
construction (lattice Reynolds number `U/ν` at the boundary) is not repeated: keep the largest velocity
of the run within the limit (see [`Simulation`](@ref)). Flow that leaves through a velocity boundary (a
pulsation with reversal) has not been checked for stability. With `WALE`, the velocity gradient next to
the boundary uses the given value of the next time.

The adjoint ([`steady_adjoint`](@ref), [`adjoint_gradient`](@ref), also with `checkpoints`) uses the
values held by `sim` while it runs, constant in time: the history of the values is not recorded or
replayed. For a [`DistributedSimulation`](@ref), call it on every rank with a function of the global
indices.
"""
function set_velocity_bc!(sim::Simulation{D,Q,T}, velocity_bc; scale::Real = 1) where {D,Q,T}
    _nvelocity(sim.open_values) == 0 && _no_velocity_nodes()
    s = _open_scale(T, scale)
    _prepare_velocity!(sim, velocity_bc)
    _commit_velocity!(sim, s, true)
    return sim
end

function set_velocity_bc!(sim::Simulation{D,Q,T}; scale::Real) where {D,Q,T}
    _nvelocity(sim.open_values) == 0 && _no_velocity_nodes()
    _commit_velocity!(sim, _open_scale(T, scale), false)
    return sim
end

"""
    set_density_bc!(sim, density_bc; scale = 1)
    set_density_bc!(sim; scale)

Replace the densities of the density boundary (`density_bc` of [`Simulation`](@ref)) between steps, as
[`set_velocity_bc!`](@ref) does for the velocity boundary. `density_bc` takes the indices and returns a
positive number at the density-boundary nodes and `nothing` elsewhere; its values become the *base*
densities `ρ_b`. `scale` multiplies the deviation from the reference density 1, that is the pressure
`p = (ρ - 1) / 3`: the boundary gets `ρ = 1 + scale (ρ_b - 1)`, which must stay positive (an
`ArgumentError` otherwise). With `scale` alone the base densities of the last function are used, and on a
GPU no transfer takes place.

As for the velocity, the value given before the step from time `n` to `n + 1` is the density at time
`n + 1`.

```julia
## A channel driven by an oscillating pressure difference (Womersley flow)
inlet(i, j) = i == 1 && !wall(i, j) ? 1 + Δρ / 2 : nothing
outlet(i, j) = i == nx && !wall(i, j) ? 1 - Δρ / 2 : nothing
sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = 0.05), solid = wall,
                 density_bc = (i, j) -> something(inlet(i, j), outlet(i, j), Some(nothing)))
for n in 0:nsteps-1
    set_density_bc!(sim; scale = cos(ω * (n + 1)))
    step!(sim)
end
```

The checks, the cost and the relation to the adjoint and to [`DistributedSimulation`](@ref) are as for
[`set_velocity_bc!`](@ref).

With `outflow = AbsorbingOutflow()` the density at the boundary approaches the new value over about its averaging time
instead of taking it in the next step.
"""
function set_density_bc!(sim::Simulation{D,Q,T}, density_bc; scale::Real = 1) where {D,Q,T}
    _ndensity(sim.open_values) == 0 && _no_density_nodes()
    s = _open_scale(T, scale)
    range = _prepare_density!(sim, density_bc, s)
    _commit_density!(sim, s, true, range)
    return sim
end

function set_density_bc!(sim::Simulation{D,Q,T}; scale::Real) where {D,Q,T}
    _ndensity(sim.open_values) == 0 && _no_density_nodes()
    s = _open_scale(T, scale)
    range = _prepare_density!(sim, nothing, s)
    _commit_density!(sim, s, false, range)
    return sim
end

"""
    set_openings!(sim; scale)

Multiply the velocities of all velocity openings ([`VelocityOpening`](@ref), the `openings` of
[`Simulation`](@ref)) by `scale`, relative to the velocities given at construction. Call it between steps
for a pulsating or ramped inflow through openings. The factor is passed to the step kernel by value, so it
costs nothing on the device and no transfer.

The bounce-back of an opening acts during the streaming of a step, as for a moving wall, so for the step
from time `n` to `n + 1` give the factor at the midpoint `n + 1/2` (as for [`set_wall_velocity!`](@ref);
by analogy with moving walls, not yet checked against an analytic solution).
The same factor applies to every velocity opening; the openings cannot yet be given new functions after
construction.
"""
function set_openings!(sim::Simulation{D,Q,T}; scale::Real) where {D,Q,T}
    o = sim.openings
    o === nothing && throw(ArgumentError("this Simulation has no openings (openings)"))
    sim.openings = typeof(o)(o.value, o.kind, _open_scale(T, scale))
    return sim
end

# ---- DistributedSimulation ----
#
# Every rank checks the scale, evaluates the function and checks the values inside `collectively` (an error
# on one rank throws on every rank), then writes. The scale path has one collective call more than on a
# single domain (the check that some rank has boundary nodes of that kind).

"""
    set_velocity_bc!(dsim::DistributedSimulation, velocity_bc; scale = 1)
    set_velocity_bc!(dsim::DistributedSimulation; scale)

Replace the velocities of the velocity boundary, as [`set_velocity_bc!`](@ref) for a `Simulation`.
`velocity_bc` is called with global indices. Call it on every rank (with the same `scale`).
"""
set_velocity_bc!(dsim::DistributedSimulation, velocity_bc; scale::Real = 1) =
    _set_velocity_bc!(dsim, velocity_bc, scale)
set_velocity_bc!(dsim::DistributedSimulation; scale::Real) = _set_velocity_bc!(dsim, nothing, scale)

function _set_velocity_bc!(dsim::DistributedSimulation, velocity_bc, scale)
    sim, dec = dsim.sim, dsim.decomposition
    global_any(dsim.comm, _nvelocity(sim.open_values) > 0) || _no_velocity_nodes()
    g = velocity_bc === nothing ? nothing : _localize(velocity_bc, dec)
    s = collectively(dsim.comm) do
        s = _open_scale(eltype(sim), scale)
        _prepare_velocity!(sim, g, I -> global_index(dec, Tuple(I)))
        s
    end
    _commit_velocity!(sim, s, velocity_bc !== nothing)
    return dsim
end

"""
    set_density_bc!(dsim::DistributedSimulation, density_bc; scale = 1)
    set_density_bc!(dsim::DistributedSimulation; scale)

Replace the densities of the density boundary, as [`set_density_bc!`](@ref) for a `Simulation`.
`density_bc` is called with global indices. Call it on every rank (with the same `scale`).
"""
set_density_bc!(dsim::DistributedSimulation, density_bc; scale::Real = 1) =
    _set_density_bc!(dsim, density_bc, scale)
set_density_bc!(dsim::DistributedSimulation; scale::Real) = _set_density_bc!(dsim, nothing, scale)

function _set_density_bc!(dsim::DistributedSimulation, density_bc, scale)
    sim, dec = dsim.sim, dsim.decomposition
    global_any(dsim.comm, _ndensity(sim.open_values) > 0) || _no_density_nodes()
    g = density_bc === nothing ? nothing : _localize(density_bc, dec)
    s, range = collectively(dsim.comm) do
        s = _open_scale(eltype(sim), scale)
        s, _prepare_density!(sim, g, s, I -> global_index(dec, Tuple(I)))
    end
    _commit_density!(sim, s, density_bc !== nothing, range)
    return dsim
end

export set_velocity_bc!, set_density_bc!, set_openings!
