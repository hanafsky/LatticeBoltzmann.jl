# Phase field by the conservative Allen-Cahn equation (transport of an interface).
#
# The order parameter `φ` (0 and 1 are the two phases, the interface lies in between) is carried by a given
# velocity field `u`:
#
#     ∂φ/∂t + ∇·(φ u) = ∇·[ M (∇φ - (4/W) φ(1 - φ) n) ],   n = ∇φ / |∇φ|
#
# The second term on the right is the sharpening flux. Balanced against diffusion, it keeps the interface
# in the tanh profile of width `W`, `φ = (1 + tanh(2d/W)) / 2` (`d` is the signed distance from the
# interface). The balance holds regardless of curvature, so unlike the Cahn-Hilliard equation an
# interface without flow does not move (even a circle).
#
# The formulation follows Geier, Fakhari & Lee, Phys. Rev. E 91, 063309 (2015) and
# Fakhari, Mitchell, Leonardi & Bolster, Phys. Rev. E 96, 053301 (2017):
# the sharpening flux is added to the first moment (the flux) of the advection-diffusion equilibrium.
#
#     g_q^eq = w_q [ φ (1 + e_q(u)) + c_q·(φ u + M (4/W) φ(1 - φ) n) / c_s² ],   M = c_s² (τ - 1/2)
#
# `e_q(u) = (c_q·u)²/(2c_s⁴) - u²/(2c_s²)` is the second-order velocity term, the same as in the
# equilibrium of the flow.
#
# The distributions, the streaming and the halfway bounce-back at solid nodes are those of `ScalarField`
# (scalar.jl). The differences are the term added to the antisymmetric part of the equilibrium and,
# for it, computing `∇φ` from the neighbouring nodes.
#
# One step consists of two kernels:
#
# 1. Write the new `φ` at every node as the sum of the distributions gathered from upstream (`phase_pull_sum!`)
# 2. Gather again, find the normal from the gradient of `φ`, collide and write (`phase_stream_collide!`)
#
# The normal is computed from `φ` at the same time as the collision (as in the paper). Using `φ` of the
# previous time would need only one kernel, but increases the shape error of moving interfaces
# (compared in scripts/16_phase_field.jl).

"""
    PhaseField(lattice, dims; mobility, width, kwargs...)
    PhaseField(sim::Simulation; mobility, width, kwargs...)

A phase field `φ` obeying the conservative Allen-Cahn equation. `φ = 0` and `φ = 1` are the two phases,
and the interface is kept in a tanh profile of width `width`:

    ∂φ/∂t + ∇·(φ u) = ∇·[ M (∇φ - (4/W) φ(1 - φ) n) ],   n = ∇φ / |∇φ|

It only carries the interface in a given velocity field; there is no feedback on the flow (surface
tension, density difference).

The first form owns a domain of size `dims` and its velocity field. The second form is built to match
the flow simulation `sim` (size, precision, backend, solid nodes) and takes the velocity from `sim` at
every advance (`step!(phase, sim)`).

# Keyword arguments
- `mobility`: mobility `M` (lattice units, required). `M = c_s² (τ - 1/2)`
- `width`: interface width `W` (lattice units, required). `W` is the distance over which `φ` changes from 0.12 to 0.88
- `initial = 0`: initial value. A number, an array, or a function of the node indices `(i, j[, k])`. Give
  the interface the tanh profile with [`interface_profile`](@ref) (a step also becomes a tanh profile
  within a few thousand steps)
- `stencil`: lattice used for the gradient `∇φ ≈ (1/c_s²) Σ w_q c_q φ(x + c_q)`. The default is `D2Q9()`
  in 2D and `D3Q19()` in 3D (isotropic differences). With the axis-only `D2Q5()` / `D3Q7()` (central
  differences), the error in the direction of the normal depends on the direction, and the shape error
  is several times larger even for a circle at rest
- `lattice` (second form only): lattice of the distributions. The default is `D2Q9()` in 2D and `D3Q19()`
  in 3D. `D2Q5()` / `D3Q7()` also work and are cheaper per node, but cannot fully represent the
  second-order velocity term, and the shape error of moving interfaces is 1–2 orders of magnitude larger
- `Λ = nothing`: collision type. `nothing` is BGK; a number gives TRT with that number as the magic
  parameter (as in [`ScalarField`](@ref)). BGK was best in the validated range (see the guidelines below)

First form only: `T = Float32`, `backend = CPU()`, `solid`, `velocity` (as in [`ScalarField`](@ref)),
and `contact_angle = 90`: the contact angle of the walls in degrees, measured inside the `φ = 1` phase
(see [`TwoPhase`](@ref), which passes it here). It only changes the gradient used for the normal of the
sharpening flux next to walls; the angle is reached through the flow driven by the surface tension of
`TwoPhase`.

The edges of the domain are periodic. Solid nodes are bounded by halfway bounce-back, with zero flux
through the wall, so the total of `φ` is conserved to rounding error (also with a contact angle). By
default the walls have neutral wetting (contact angle 90°): in directions where the gradient stencil
reaches a solid node, the value at the position mirrored at the wall face (halfway between nodes) is
used (zero normal gradient at the wall face). The velocity field must have zero normal component at walls (with velocity towards a wall, the
conservative advection piles `φ` up next to the wall beyond 1).

When combined with a flow simulation, the flow's boundaries are treated as in [`ScalarField`](@ref):
open boundary nodes are treated as plain fluid nodes (there are no inflow/outflow conditions for `φ`,
and the edges of the domain are periodic), the wall distances of interpolated bounce-back are not used,
and moving walls are treated as stationary walls.

`φ` does not stay strictly between 0 and 1 (within the guidelines below, the overshoot is at most 1e-3).
Far from the interface, `φ` fluctuates at about 1e-8 (the gradient is at the level of rounding error,
so the direction of the normal is undefined).

# Choosing `width` and `mobility`

Guidelines from the validation (scripts/16_phase_field.jl, notebooks/16_phase_field.md). `U` is the
speed at which the interface moves (lattice units).

- `width`: use 4 as the standard. 5 reduces the overshoot of `φ` to at most 1e-5 but thin shapes vanish more
  easily. 3 keeps thin shapes better but the overshoot grows to about 1e-3. 2 is not usable (shape
  error one order of magnitude larger, overshoot of a few %). Make the smallest width to be resolved
  (a notch, a film, a droplet diameter) at least `2.5 W`. Shapes about `W` wide diffuse away, and
  their `φ` moves to nearby interfaces (the total is conserved)
- `mobility`: `0.005` to `0.02`, i.e. an interface Péclet number `Pe = U W / M` of 10 to 40 (for
  `U = 0.05`, `W = 4`). Large values (`M ≥ 0.05`) round off corners, break stretched thin bands early,
  and accumulate shape error even under pure advection by a uniform flow (about 10 times for 5 times
  `M`). Small values (`M ≤ 0.002`) let the sharpening flux fall behind interfaces stretched by the
  flow, so the interface width varies from place to place and the overshoot grows. `M = 0.0005`
  (`τ = 0.5015`) diverged
- Use BGK collision (default). TRT with a fixed `Λ` makes the relaxation time of the symmetric part,
  `1/2 + Λ c_s² / M`, large when `M` is small, which increased the error and the overshoot of moving
  interfaces
- Keep the velocity at `|u| ≲ 0.1`. When the flow starts suddenly from rest, the interface lags behind
  by `τ |u|` in the direction of the flow

# Examples
```julia
sim = Simulation(D2Q9(), (128, 128); collision = TRT(ν = 0.1))
phase = PhaseField(sim; mobility = 0.01, width = 4,
                   initial = (i, j) -> interface_profile(20 - hypot(i - 64, j - 64), 4))
for _ in 1:1000
    step!(sim)           ## one step of the flow
    step!(phase, sim)    ## one step of the interface in that velocity field
end
φ = scalar(phase)
```
"""
mutable struct PhaseField{D,Q,T<:AbstractFloat,L<:AbstractLattice{D,Q},S<:AbstractLattice{D},B,WL,
                          AF<:AbstractArray{T},AG<:AbstractArray{UInt8,D},AR<:AbstractArray{T,D}}
    const lattice::L
    ## Lattice used for the gradient differences
    const stencil::S
    ## Whether there are solid nodes (`Val(true)` or `Val(false)`; `WettingWalls` for walls with a contact
    ## angle other than 90°). If not, the gradient differences skip the solid test
    const walls::WL
    ## Relaxation rates of the symmetric and antisymmetric parts. `ωa` sets the mobility. BGK has `ωs == ωa`
    const ωs::T
    const ωa::T
    const width::T
    ## Coefficient of the sharpening flux `4M / W`
    const sharpening::T
    const backend::B
    ## Post-collision distributions, of shape (dims..., Q)
    g::AF
    gtmp::AF
    const flags::AG
    ## `φ` at the current time, rewritten every step (used for the gradient)
    const φ::AR
    ## Own velocity field; length 0 when built from a `Simulation`
    const u::AF
    nsteps::Int
end

"""
    interface_profile(d, width)

The value `(1 + tanh(2d / width)) / 2` of an equilibrium interface at signed distance `d` from it.
The side `d > 0` is `φ = 1`. Used to build initial values for [`PhaseField`](@ref).
"""
interface_profile(d::Real, width::Real) = (1 + tanh(2 * float(d) / width)) / 2

_default_phase_lattice(::Val{2}) = D2Q9()
_default_phase_lattice(::Val{3}) = D3Q19()

# The relaxation rates, the interface width and the sharpening coefficient in the precision `T` of the simulation.
function _phase_parameters(::Type{T}, lattice::AbstractLattice{D}, stencil, mobility, width, Λ) where {T,D}
    mobility isa Real && isfinite(mobility) && mobility > 0 ||
        throw(ArgumentError("the mobility must be a positive finite number: $mobility"))
    width isa Real && isfinite(width) && width > 0 ||
        throw(ArgumentError("the interface width must be a positive finite number: $width"))
    stencil isa AbstractLattice{D} ||
        throw(ArgumentError("stencil must be a $D-dimensional lattice: $stencil"))
    ωs, ωa = _scalar_relaxation(T, lattice, mobility, Λ)
    W, a = T(width), T(4 * float(mobility) / float(width))
    isfinite(W) && W > 0 && isfinite(a) && a > 0 || throw(ArgumentError(
        "mobility = $(mobility), width = $(width) cannot be represented in precision $T"))
    return ωs, ωa, W, a
end

function PhaseField(lattice::AbstractLattice{D,Q}, dims; mobility, width, Λ = nothing,
                    stencil = _default_phase_lattice(Val(D)),
                    T::Type{<:AbstractFloat} = Float32, backend = CPU(), solid = nothing,
                    velocity = nothing, initial = 0, contact_angle = 90) where {D,Q}
    length(dims) == D || throw(ArgumentError("dims must have length $D (the lattice dimension)"))
    sz = ntuple(d -> Int(dims[d]), Val(D))
    solid isa AbstractArray && size(solid) != sz &&
        throw(ArgumentError("the size of solid $(size(solid)) does not match dims $sz"))
    velocity isa AbstractArray && !(velocity isa SVector) && size(velocity) != (sz..., D) &&
        throw(ArgumentError("the size of velocity $(size(velocity)) does not match $((sz..., D))"))
    velocity isa Union{Tuple,SVector} && length(velocity) != D &&
        throw(ArgumentError("velocity must have length $D (the lattice dimension)"))
    all(>(0), sz) || throw(ArgumentError("dims must be positive integers: $sz"))
    params = _phase_parameters(T, lattice, stencil, mobility, width, Λ)

    flags = fill(FLUID, sz)
    u = zeros(T, sz..., D)
    for I in CartesianIndices(sz)
        if solid !== nothing && _at(solid, I)
            flags[I] = SOLID
        else
            v = SVector{D,T}(_scalar_velocity(velocity, I))
            all(isfinite, v) || throw(ArgumentError("the velocity is not finite at node $(Tuple(I))"))
            u[I, :] .= v
        end
    end
    walls = _phase_walls(T, contact_angle, width, any(==(SOLID), flags))
    g, φ = _phase_distribution(T, lattice, stencil, flags, u, initial, params[4], walls)
    return _phasefield(lattice, stencil, params..., backend, g, φ, flags, u, nothing, walls)
end

function PhaseField(sim::Simulation{D,Q,T}; mobility, width, Λ = nothing,
                    lattice::AbstractLattice = _default_phase_lattice(Val(D)),
                    stencil = _default_phase_lattice(Val(D)), initial = 0) where {D,Q,T}
    spacedim(lattice) == D ||
        throw(ArgumentError("the dimension $(spacedim(lattice)) of lattice does not match the dimension $D of the Simulation"))
    params = _phase_parameters(T, lattice, stencil, mobility, width, Λ)
    flags = Array(sim.flags)
    walls = Val(any(==(SOLID), flags))
    g, φ = _phase_distribution(T, lattice, stencil, flags, velocity(sim), initial, params[4], walls)
    uempty = Array{T}(undef, ntuple(_ -> 0, Val(D + 1)))
    return _phasefield(lattice, stencil, params..., sim.backend, g, φ, flags, uempty, sim.flags, walls)
end

# Initial distributions (post-collision distributions at time 0) and `φ`. Starts from the equilibrium.
# At an equilibrium interface the diffusive flux and the sharpening flux cancel, so the non-equilibrium
# part is small (for a tanh initial profile).
function _phase_distribution(::Type{T}, lattice::AbstractLattice{D,Q}, stencil, flags::Array{UInt8,D},
                             u::Array{T}, initial, sharpening::T, walls) where {T,D,Q}
    initial isa AbstractArray && size(initial) != size(flags) &&
        throw(ArgumentError("the size of initial $(size(initial)) does not match $(size(flags))"))
    φ = T[flags[I] == SOLID ? 0 : _at(initial, I) for I in CartesianIndices(flags)]
    all(isfinite, φ) || throw(ArgumentError("the initial value is not finite in precision $T"))
    g = zeros(T, size(flags)..., Q)
    for I in CartesianIndices(flags)
        flags[I] == SOLID && continue
        s = phase_sharpening_flux(φ[I], phase_gradient(φ, flags, stencil, I, walls), sharpening)
        geq = phase_equilibrium(φ[I], node_velocity(u, I, T), s, lattice)
        for q in 1:Q
            g[I, q] = geq[q]
        end
    end
    return g, φ
end

# Function barrier: types are concrete from here on. With `shared_flags`, the solid flags of the flow
# simulation are used as they are (the same array on the backend).
function _phasefield(lattice::L, stencil::S, ωs::T, ωa::T, width::T, sharpening::T, backend::B,
                     gh::Array{T}, φh::Array{T,D}, flagsh::Array{UInt8,D}, uh::Array{T},
                     shared_flags, walls) where {D,Q,T,L<:AbstractLattice{D,Q},S<:AbstractLattice{D},B}
    g = KA.allocate(backend, T, size(gh))
    gtmp = KA.allocate(backend, T, size(gh))
    copyto!(g, gh)
    copyto!(gtmp, gh)
    flags = if shared_flags === nothing
        fl = KA.allocate(backend, UInt8, size(flagsh))
        copyto!(fl, flagsh)
        fl
    else
        shared_flags
    end
    φ = KA.allocate(backend, T, size(φh))
    copyto!(φ, φh)
    u = KA.allocate(backend, T, size(uh))
    isempty(uh) || copyto!(u, uh)
    return PhaseField{D,Q,T,L,S,B,typeof(walls),typeof(g),typeof(flags),typeof(φ)}(
        lattice, stencil, walls, ωs, ωa, width, sharpening, backend, g, gtmp, flags, φ, u, 0)
end

Base.size(field::PhaseField) = size(field.flags)
Base.eltype(::PhaseField{D,Q,T}) where {D,Q,T} = T

function Base.show(io::IO, field::PhaseField{D,Q,T}) where {D,Q,T}
    print(io, "PhaseField(", nameof(typeof(field.lattice)), ", ", join(size(field), "×"), ", ", T,
          ", M = ", mobility(field), ", W = ", field.width, ", ",
          field.ωs == field.ωa ? "BGK" : "TRT", ", ", nameof(typeof(field.backend)), ", ",
          field.nsteps, " steps)")
end

"""
    mobility(phase)

The mobility `M = c_s² (τ - 1/2)` in lattice units.
"""
mobility(field::PhaseField{D,Q,T}) where {D,Q,T} =
    (1 / field.ωa - T(1) / 2) / inv_cs2(field.lattice, T)

"""
    interface_width(phase)

The interface width `W` in lattice units.
"""
interface_width(field::PhaseField) = field.width

"""
    issolid(phase::PhaseField)

The solid nodes as a `Bool` array on the host.
"""
issolid(field::PhaseField) = Array(field.flags) .== SOLID

# ---- per-node operations ----

# ---- wetting of the walls ----
#
# Walls with a contact angle θ ≠ 90°. The boundary condition on `φ` at the wall is (Benioug, Appl.
# Comput. Mech. 19 (2025) 21, eq. 3)
#
#     ∂φ/∂n = (4/W) φ (1 - φ) cos θ          (n: unit normal pointing out of the fluid, into the wall)
#
# with θ measured inside the `φ = 1` phase. The tanh profile `interface_profile(d, W)` has
# `∇φ = (4/W) φ(1 - φ) ∇d`, and where the interface meets the wall at angle θ (inside `φ = 1`) the
# signed distance `d` (positive in `φ = 1`) satisfies `n·∇d = cos θ`, so the profile satisfies the
# condition exactly. In the free energy of the surface tension (`β = 12σ/W`, `κ = 3σW/2`) the factor is
# `√(2β/κ) = 4/W`.
#
# The value at a solid neighbour (ghost node) comes from the same mirror as for neutral walls: the
# ghost `x_g` and its mirror `x_m` (a fluid node) lie at distances 1/2 on either side of the halfway wall
# face, 1 apart along the wall normal. Along that normal the condition is the logistic equation
# `dφ/dn = (4 cos θ/W) φ(1 - φ)`, whose exact solution over the distance 1 is
#
#     logit(φ_g) = logit(φ_m) + 4 cos θ / W,   i.e.   φ_g = φ_m + k φ_m (1 - φ_m) / (1 + k φ_m),
#     k = exp(4 cos θ / W) - 1
#
# (exact for a straight interface with the tanh profile; its first order in `cos θ` is the
# condition itself). Benioug instead takes the central difference with the right-hand side at the wall
# value `(φ_g + φ_m)/2` (eqs. 37-38), which makes `φ_g - φ_m` larger by `(4 cos θ/W)³/192` at `φ_m = 1/2`
# (1.6% for θ = 30°, W = 4); with it the measured `cos θ` came out 2-4% too large
# (scripts/57_contact_angle.jl). `1 + k φ_m > 0` for any angle since `k > -1`.
"""
    WettingWalls(k)

Solid walls with a contact angle other than 90° (see [`TwoPhase`](@ref)), passed to the kernels in place
of `Val(true)`. `k = exp(4 cos θ / W) - 1`.
"""
struct WettingWalls{T}
    k::T
end

# The walls argument of the kernels: `Val(false)` without solid nodes, `Val(true)` for neutral walls
# (θ = 90°, also when given explicitly, so that the result is unchanged), `WettingWalls` otherwise.
function _phase_walls(::Type{T}, contact_angle, width, has_solid::Bool) where {T}
    contact_angle isa Real && isfinite(contact_angle) && 0 < contact_angle < 180 ||
        throw(ArgumentError("the contact angle must be a number of degrees in (0, 180): $contact_angle"))
    (has_solid && contact_angle != 90) || return Val(has_solid)
    k = T(expm1(4 * cosd(Float64(contact_angle)) / Float64(width)))
    isfinite(k) && k > -1 || throw(ArgumentError(
        "contact angle $(contact_angle)° with interface width $(width) cannot be represented in precision $T (widen the interface)"))
    return WettingWalls{T}(k)
end

# The ghost value for the mirror value `φm`. `φm` is clamped to [0, 1] for the correction, which is
# added to `φm` itself, so that the bulk phases (`φ(1 - φ) = 0`) and the overshoot are left as they are.
@inline function wetting_ghost(φm::T, k::T) where {T}
    φc = clamp(φm, zero(T), one(T))
    return φm + k * φc * (1 - φc) / (1 + k * φc)
end

# The value used for the neighbour `I + c_q` in the gradient differences (`φ` of the neighbour if it is
# fluid). For neutral walls it is the value at the mirrored position (see `mirror_node`), or `φI` if that
# is solid too.
@inline function wall_neighbour(φ::AbstractArray{T}, flags, I::CartesianIndex{D}, cq::SVector{D,Int},
                                sz::NTuple{D,Int}, φI::T, ::Val{true}) where {T,D}
    J = upstream(I, -cq, sz)
    ## The mirror is only needed at nodes facing a wall, so use a branch (reading it unconditionally
    ## takes at least twice as long on lattices with many diagonal directions)
    return @inbounds if flags[J] != SOLID
        φ[J]
    else
        Jm = mirror_node(I, cq, flags, sz)
        flags[Jm] != SOLID ? φ[Jm] : φI
    end
end

# With wetting: the mirrored value is replaced by the ghost value of `wetting_ghost` when exactly one
# component of `c_q` faces a wall (a flat wall along an axis: the ghost and its mirror are 1 apart along
# the wall normal). The decision is per direction: directions with two or more components facing walls
# (towards a concave edge or corner) and directions whose mirrored position is solid too (a convex
# corner) keep the neutral value.
@inline function wall_neighbour(φ::AbstractArray{T}, flags, I::CartesianIndex{D}, cq::SVector{D,Int},
                                sz::NTuple{D,Int}, φI::T, w::WettingWalls{T}) where {T,D}
    J = upstream(I, -cq, sz)
    return @inbounds if flags[J] != SOLID
        φ[J]
    else
        Jm = mirror_node(I, cq, flags, sz)
        if flags[Jm] != SOLID
            nw = sum(ntuple(Val(D)) do a
                @inline
                Ja = upstream(I, SVector{D,Int}(ntuple(@inline(d -> ifelse(d == a, -cq[a], 0)), Val(D))), sz)
                ifelse(cq[a] != 0 && flags[Ja] == SOLID, 1, 0)
            end)
            nw == 1 ? wetting_ghost(φ[Jm], w.k) : φ[Jm]
        else
            φI
        end
    end
end

# The node read instead of the neighbour `I + c` in the gradient differences when that neighbour is
# solid. It is the position mirrored at the wall face (halfway between nodes): the components of `c`
# whose axial neighbour is solid are set to zero. For diagonal directions facing a flat wall this is the
# node shifted by one along the wall (not `I` itself; otherwise the variation of `φ` along the wall would
# show up as a gradient normal to the wall). For axial directions it is `I` itself.
@inline function mirror_node(I::CartesianIndex{D}, cq::SVector{D,Int}, flags, sz::NTuple{D,Int}) where {D}
    cm = SVector{D,Int}(ntuple(Val(D)) do a
        @inline
        Ja = upstream(I, SVector{D,Int}(ntuple(@inline(d -> ifelse(d == a, -cq[a], 0)), Val(D))), sz)
        ifelse(@inbounds(flags[Ja]) != SOLID, cq[a], 0)
    end)
    return upstream(I, -cm, sz)
end

"""
    phase_gradient(φ, flags, stencil, I, walls = Val(true))

`∇φ` at node `I`, by the difference `(1/c_s²) Σ w_q c_q (φ(x + c_q) - φ(x))` with the weights of the
lattice `stencil` (subtracting `φ(x)` changes nothing since `Σ w_q c_q = 0`, and makes it exactly zero
in a uniform field). The edges of the domain are periodic.

In directions where the neighbour is a solid node, the value at the position mirrored at the wall face
(halfway between nodes) is used (neutral wetting: zero gradient normal to the wall). If the mirrored
position is solid too (a corner), `φ(x)` is used. `φ` of solid nodes is never read. With
`walls = WettingWalls(a)` the mirrored value at flat walls is replaced by the ghost value of the contact
angle (see [`TwoPhase`](@ref)).

`walls = Val(false)` is for domains without solid nodes and skips the solid test (no branches, so the
node loop vectorizes on the CPU).
"""
@inline function phase_gradient(φ::AbstractArray{T}, flags, st::AbstractLattice{D,Q},
                                I::CartesianIndex{D},
                                walls::Union{Val{true},WettingWalls} = Val(true)) where {T,D,Q}
    c = velocities(st)
    w = weights(st, T)
    sz = size(flags)
    φI = @inbounds φ[I]
    terms = ntuple(Val(Q)) do q
        @inline
        φn = wall_neighbour(φ, flags, I, c[q], sz, φI, walls)
        (w[q] * (φn - φI)) * SVector{D,T}(c[q])
    end
    return inv_cs2(st, T) * tuplesum(terms)
end

@inline function phase_gradient(φ::AbstractArray{T}, flags, st::AbstractLattice{D,Q},
                                I::CartesianIndex{D}, ::Val{false}) where {T,D,Q}
    c = velocities(st)
    w = weights(st, T)
    sz = size(flags)
    φI = @inbounds φ[I]
    terms = ntuple(Val(Q)) do q
        @inline
        (w[q] * (@inbounds(φ[upstream(I, -c[q], sz)]) - φI)) * SVector{D,T}(c[q])
    end
    return inv_cs2(st, T) * tuplesum(terms)
end

"""
    phase_sharpening_flux(φ, ∇φ, a)

The sharpening flux `a φ(1 - φ) n`, `n = ∇φ / |∇φ|`, `a = 4M / W`. Zero where the gradient is zero.
"""
@inline function phase_sharpening_flux(φ::T, ∇φ::SVector{D,T}, a::T) where {D,T}
    ## The small number in the denominator avoids 0/0 at zero gradient (large enough that its square is
    ## representable in single precision)
    return (a * φ * (1 - φ) / sqrt(sdot(∇φ, ∇φ) + T(1e-24))) * ∇φ
end

# The second-order velocity term `e_q` of the symmetric part of the equilibrium (the symmetric part is
# `w_q φ (1 + e_q)`). It makes the second moment of the equilibrium `φ (c_s² δ_ab + u_a u_b)`, removing the
# error that reduces the diffusivity along the flow to `M (1 - u²/c_s²)`. If that error remained, the
# balance between diffusion and the sharpening flux would depend on the orientation of the interface,
# and fluxes along the interface would distort its shape (error proportional to `M u² t`).
# Axis-only lattices (D2Q5, D3Q7) cannot represent the off-diagonal part of `u_a u_b`, so only the
# diagonal part is matched.
@inline phase_quadratic(::AbstractLattice, q::Int, cu::T, uu::T, k::T) where {T} =
    (k * k * cu * cu - k * uu) / 2
@inline phase_quadratic(::Union{D2Q5,D3Q7}, q::Int, cu::T, uu::T, k::T) where {T} =
    ifelse(q == 1, -k * uu, k * cu * cu)

"""
    phase_equilibrium(φ, u, s, lattice)

The phase-field equilibrium distribution `w_q [φ (1 + e_q(u)) + c_q·(φ u + s) / c_s²]`. `s` is the
sharpening flux and `e_q` the second-order velocity term (`(c_q·u)²/(2c_s⁴) - u²/(2c_s²)`; on the
axis-only lattices D2Q5 / D3Q7 it is `(c_q·u)²/c_s²`, and `-u²/c_s²` for the rest direction).
"""
@inline function phase_equilibrium(φ::T, u::SVector{D,T}, s::SVector{D,T},
                                   lat::AbstractLattice{D,Q}) where {D,Q,T}
    c = velocities(lat)
    w = weights(lat, T)
    k = inv_cs2(lat, T)
    j = φ * u + s
    uu = sdot(u, u)
    return ntuple(@inline(q -> w[q] * (φ * (1 + phase_quadratic(lat, q, sdot(c[q], u), uu, k)) +
                                       k * sdot(c[q], j))), Val(Q))
end

"""
    phase_collide(gl, φ, u, s, lattice, ωs, ωa)

Collision of the phase-field distributions. As in `scalar_collide`, the symmetric and antisymmetric
parts are relaxed separately. The sharpening flux `s` enters the antisymmetric part of the equilibrium,
`w_q c_q·(φ u + s) / c_s²`. `φ` is left unchanged.
"""
@inline function phase_collide(gl::NTuple{Q,T}, φ::T, u::SVector{D,T}, s::SVector{D,T},
                               lat::AbstractLattice{D,Q}, ωs::T, ωa::T) where {D,Q,T}
    c = velocities(lat)
    w = weights(lat, T)
    k = inv_cs2(lat, T)
    j = φ * u + s
    uu = sdot(u, u)
    out = ntuple(Val(Q)) do q
        @inline
        qb = opposite(q)
        ns = (gl[q] + gl[qb]) / 2 - w[q] * (φ * (1 + phase_quadratic(lat, q, sdot(c[q], u), uu, k)))
        na = (gl[q] - gl[qb]) / 2 - w[q] * (k * sdot(c[q], j))
        gl[q] - ωs * ns - ωa * na
    end
    ## Recompute the rest distribution from the sum of the others. In exact arithmetic this equals the value
    ## above, but in floating point the weights do not sum to exactly 1, so nodes with `φ ≈ 1` get rounding
    ## errors of the same sign every step and the total drifts in long single-precision runs. This way the
    ## error is one rounding of the sum, with no systematic sign
    rest = Base.tail(out)
    return (φ - tuplesum(rest), rest...)
end

# Write the sum of the distributions gathered from upstream (`φ` at the new time). Solid nodes get zero.
@inline function phase_pull_sum!(φ, g::AbstractArray{T}, flags, lat::AbstractLattice{D,Q},
                                 I::CartesianIndex{D}) where {D,Q,T}
    s = tuplesum(pull(g, flags, lat, I))
    @inbounds φ[I] = ifelse(flags[I] != SOLID, s, zero(T))
    return nothing
end

# One step of node `I` (pull and collision). `φ` must hold the values at the same time (the result of
# `phase_pull_sum!`). Every node is computed unconditionally; solid nodes get zero.
@inline function phase_stream_collide!(gnew, g, φ, flags, u::AbstractArray{T},
                                       lat::AbstractLattice{D,Q}, st::AbstractLattice{D}, walls,
                                       ωs::T, ωa::T, a::T, I::CartesianIndex{D}) where {D,Q,T}
    gl = pull(g, flags, lat, I)
    φI = tuplesum(gl)
    s = phase_sharpening_flux(φI, phase_gradient(φ, flags, st, I, walls), a)
    go = phase_collide(gl, φI, node_velocity(u, I, T), s, lat, ωs, ωa)
    fluid = @inbounds(flags[I]) != SOLID
    store!(gnew, I, ntuple(@inline(q -> ifelse(fluid, go[q], zero(T))), Val(Q)))
    return nothing
end

@kernel inbounds = true function phase_pull_sum_kernel!(φ, @Const(g), @Const(flags), lat)
    I = @index(Global, Cartesian)
    phase_pull_sum!(φ, g, flags, lat, I)
end

@kernel inbounds = true function phase_stream_collide_kernel!(gnew, @Const(g), @Const(φ),
                                                              @Const(flags), @Const(u), lat, st,
                                                              walls, ωs, ωa, a)
    I = @index(Global, Cartesian)
    phase_stream_collide!(gnew, g, φ, flags, u, lat, st, walls, ωs, ωa, a, I)
end

# ---- time stepping ----

"""
    step!(phase::PhaseField, n = 1)

`n` steps in the velocity field the phase field owns (`velocity` of the constructor).
"""
function step!(field::PhaseField, n::Integer = 1)
    isempty(field.u) && throw(ArgumentError(
        "a PhaseField built from a Simulation has no velocity field of its own; advance it with step!(phase, sim)"))
    _check_scalar_steps(n)
    _phase_step!(field, field.u, Int(n))
    return field
end

"""
    step!(phase::PhaseField, u::AbstractArray, n = 1)

`n` steps in the velocity field `u`, which must be of shape `(dims..., D)` and of the same array type
as the distributions of `phase` (same precision, same backend). For a velocity field that changes in
time, overwrite `u` and call this once per step.
"""
function step!(field::PhaseField{D,Q,T}, u::AbstractArray, n::Integer = 1) where {D,Q,T}
    u isa typeof(field.g) || throw(ArgumentError(
        "the type $(typeof(u)) of the velocity field does not match the array type $(typeof(field.g)) of the PhaseField"))
    size(u) == (size(field.flags)..., D) || throw(ArgumentError(
        "the size $(size(u)) of the velocity field does not match $((size(field.flags)..., D))"))
    _check_scalar_steps(n)
    _phase_step!(field, u, Int(n))
    return field
end

"""
    step!(phase::PhaseField, sim::Simulation, n = 1)

`n` steps in the current velocity field of the flow simulation `sim`. `sim` is not advanced. Called
alternately with the flow, this is a one-way coupling (`step!(sim); step!(phase, sim)`).
"""
function step!(field::PhaseField, sim::Simulation, n::Integer = 1)
    size(field) == size(sim) || throw(ArgumentError(
        "the size $(size(field)) of the PhaseField does not match the size $(size(sim)) of the Simulation"))
    isempty(field.u) && field.flags !== sim.flags && throw(ArgumentError(
        "this PhaseField was built from another Simulation"))
    macroscopic!(sim)
    return step!(field, sim.u, n)
end

function _phase_step!(field::PhaseField, u, n::Int)
    pullsum! = phase_pull_sum_kernel!(field.backend)
    collide! = phase_stream_collide_kernel!(field.backend)
    nd = size(field.flags)
    for _ in 1:n
        pullsum!(field.φ, field.g, field.flags, field.lattice; ndrange = nd)
        collide!(field.gtmp, field.g, field.φ, field.flags, u, field.lattice, field.stencil,
                 field.walls, field.ωs, field.ωa, field.sharpening; ndrange = nd)
        field.g, field.gtmp = field.gtmp, field.g
    end
    KA.synchronize(field.backend)
    field.nsteps += n
    return nothing
end

"""
    macroscopic!(phase::PhaseField)

Compute `φ` from the distributions and write it to `phase.φ`.
"""
function macroscopic!(field::PhaseField{D,Q,T}) where {D,Q,T}
    scalar_macroscopic_kernel!(field.backend)(field.φ, field.g, zero(T), field.lattice;
                                              ndrange = size(field.flags))
    KA.synchronize(field.backend)
    return field
end

"""
    scalar(phase::PhaseField)

The current `φ` as an `Array` on the host. Solid nodes hold 0.
"""
scalar(field::PhaseField) = Array(macroscopic!(field).φ)
