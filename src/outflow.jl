# Treatment of the density (pressure) boundary nodes, `outflow` of `Simulation` (issue #63).
#
# At low relaxation times, a mode attached to a density boundary grows and the simulation diverges
# (scripts/14_open_boundary_stability.jl). The options below replace the reconstruction of the density
# boundary nodes. The default, `RegularizedOutflow()`, keeps the reconstruction of `open_boundary`
# (kernels.jl) and compiles to the same code as before the options existed.
#
# The other options read distributions outside the node's own incoming ones (the node's own post-collision
# distributions of the previous step, or the incoming distributions of the inner neighbour). With
# `TwoGrid` these are in the array being read, which no node writes during the step. With `EsotericPull`
# they are overwritten by neighbouring nodes during the step, so the options are `TwoGrid` only.

"""
    AbstractOutflow

Treatment of the density boundary nodes (`density_bc`), chosen with the `outflow` keyword of
`Simulation`: [`RegularizedOutflow`](@ref) (the default), [`AveragedOutflow`](@ref),
[`ExtrapolatedOutflow`](@ref), [`AbsorbingOutflow`](@ref).
"""
abstract type AbstractOutflow end

"""
    RegularizedOutflow()

The default treatment of the density boundary nodes: the regularized boundary condition (Latt & Chopard,
Phys. Rev. E 77, 056703 (2008)). The normal velocity is found from the mass relation with the
distributions entering the node in the same step, the tangential velocity is zero, and the distributions
are rebuilt from the equilibrium and the non-equilibrium stress (see `Simulation`).

It is local to the node and works with every streaming scheme, the adjoint and `DistributedSimulation`.
It has a stability limit in the lattice Reynolds number `U/ν` at the boundary (7–8 for `BGK`, 5–6 for
`Regularized`, about 20 for `TRT` with `Λ = 3/16`); above it, use a sponge layer (`sponge`) or
[`ExtrapolatedOutflow`](@ref).
"""
struct RegularizedOutflow <: AbstractOutflow end

"""
    AveragedOutflow()

Density boundary nodes whose normal velocity is averaged with that of the previous step. With `u_m` the
normal velocity found from the mass relation in this step (as in [`RegularizedOutflow`](@ref)) and
`u^{n-1}` the velocity the node had in the previous step (the velocity of its own post-collision
distributions),

    u^n = (u_m + (u^{n-1}·n) n) / 2,

with `n` the inward normal. The tangential velocity is zero, and the distributions are rebuilt from `u^n`
as in `RegularizedOutflow` (the non-equilibrium part of the unknown directions by bounce-back, then the
equilibrium plus the projection of the non-equilibrium stress).

In a steady state `u^{n-1} = u_m`, so the steady solution is that of `RegularizedOutflow` (the two agree to
rounding in a steady channel flow; scripts/60_outflow_stabilization.jl). The average damps the mode of
eigenvalue close to -1 that otherwise stays at a density boundary (notebooks/43) and raises the stability
limit in `U/ν`, but not by as much as [`ExtrapolatedOutflow`](@ref). In a uniform flow, growth started
between `U/ν` = 15 and 22 for `BGK`, between 10 and 15 for `Regularized`, and between 30 and 45 for `TRT`
(`Λ = 3/16`); `RecursiveRegularized` showed none up to 45.

This averaging is the treatment found in notebooks/43 of this package; no published scheme was found to
match it. Only with `streaming = TwoGrid()`; not supported by the adjoint or `DistributedSimulation`.
"""
struct AveragedOutflow <: AbstractOutflow end

"""
    ExtrapolatedOutflow()

Density boundary nodes rebuilt by non-equilibrium extrapolation from the inner neighbour. The distribution
at the boundary node is split into an equilibrium part, built from the given density, and a
non-equilibrium part, copied from the neighbouring fluid node (the non-equilibrium extrapolation method of
Guo, Zheng & Shi, Chin. Phys. 11, 366 (2002), with first-order extrapolation of the non-equilibrium part).
With `J = I + n` the fluid node next to the boundary node `I` along the inward normal `n`, and `g_J` the
distributions entering `J` in the same step (density `ρ_J`, velocity `u_J`),

    f_I = f^eq(ρ_b, u_J) + (g_J - f^eq(ρ_J, u_J)),

where `ρ_b` is the given density. The velocity of the boundary node is that of `J` (all components); this
choice of velocity is made by this package. If `J` is a porous node (`brinkman`), `u_J` is its velocity
including the drag, and the non-equilibrium part is taken about the first moment of `g_J` instead, so that
it carries no momentum into the boundary node. With a per-node body force, `u_J` includes the half-step
shift of the force of `J`, and `f^eq - S/2` takes the place of `f^eq` in both terms, where `S` is Guo's forcing term with the force of the
node in question (`I` in the first term, `J` in the second). All directions of the node are replaced, then the node
collides as a fluid node.

It is the most stable of the options: with `BGK`, `TRT`, `Regularized` and `RecursiveRegularized`, no growth
at the outflow was found up to `U/ν = 45` in a uniform flow, nor in a channel at `U/ν = 15` where the default
diverges (scripts/60_outflow_stabilization.jl).
It changes the steady solution near the boundary: in a steady channel flow, the velocity at the boundary
node differs from that of `RegularizedOutflow` by about `1e-3` of the maximum velocity, the difference
decays over a few nodes inward, and the mass flux through the boundary node differs from that of the
interior by about `2e-4` (relative). With `TRT` (`Λ = 3/16`), the velocity inflow still has its own limit
(10–14), which this option does not change.

Only with `streaming = TwoGrid()`; not supported by the adjoint or `DistributedSimulation`.
"""
struct ExtrapolatedOutflow <: AbstractOutflow end

"""
    AbsorbingOutflow(; time = nothing)

Density boundary nodes that let pressure waves leave. A boundary with a fixed density reflects a pressure wave
almost completely, and so does a velocity inflow, so that waves run back and forth between the two and
disturb the force on a body for a long time. Here the density follows the wave instead: with `m` the momentum along the
inward normal, `m̄` its running average over `time` steps and `ρ_b` the given density,

    ρ - ρ_b = -(m - m̄) / (c_s - m̄/ρ_b),

the relation between density and momentum in a plane wave that leaves along the normal on top of the mean flow
(a characteristic boundary condition as in Izquierdo & Fueyo, Phys. Rev. E 78, 046707 (2008), reduced to its simplest form: normal
direction only, relaxed towards the given density through `m̄`). It is solved
together with the mass relation of [`RegularizedOutflow`](@ref) in the same step, and the distributions are rebuilt as
there, with zero tangential velocity. In a steady state `m = m̄` and `ρ = ρ_b`, so the steady solution is that of `RegularizedOutflow`.

`time` is the averaging time in steps. Waves with a period well below `2π time` are absorbed; the mean density at the boundary settles
to `ρ_b` within a few `time`. The default is `3 L / c_s` with `L` the largest size of the domain. In
scripts/71_nonreflecting_outflow.jl a plane pulse was reflected by 92 % with the default outflow and by about 1 % with this one, and the
oscillation of the drag of a cylinder fell to the level of an incompressible reference; the results
hardly changed between 1 and 10 `L / c_s`, while at 30 the mean had not settled after 100 `D/U`.

- One absorbing end is enough for waves along the channel: the inflow still reflects, once.
- Waves that meet the boundary at an angle are absorbed less.
- [`density`](@ref) returns the given density at the boundary nodes, not the one that follows the wave.
- A new density given with [`set_density_bc!`](@ref) is reached over about `time` steps, so
  this is not the choice for an imposed pressure signal.

- With 16-bit storage the rounding of the distributions enters the average: a plane pulse was reflected by 5 to 9 %, and the mean density at the
  outflow was off by up to `4e-4` (`FP16S`; `1e-5` with `FP16C`).

The stability limit in `U/ν` is that of [`AveragedOutflow`](@ref) (15 for `BGK`, 10 for `Regularized`, 30 for `TRT` with `Λ = 3/16`, no growth up
to 45 for `RecursiveRegularized`). Only with `streaming = TwoGrid()`; not supported by the adjoint or `DistributedSimulation`.
"""
struct AbsorbingOutflow{T<:Union{Nothing,Real}} <: AbstractOutflow
    time::T
    function AbsorbingOutflow(time::T) where {T<:Union{Nothing,Real}}
        time === nothing || (isfinite(time) && time >= 1) || throw(ArgumentError(
            "the averaging time of AbsorbingOutflow must be a finite number of at least 1 step: got $time"))
        return new{T}(time)
    end
end
AbsorbingOutflow(; time = nothing) = AbsorbingOutflow(time)

# The treatment as the kernels use it: numbers in the precision of the simulation, defaults filled in
_working_outflow(outflow::AbstractOutflow, ::Type{T}, sz) where {T} = outflow
_working_outflow(outflow::AbsorbingOutflow, ::Type{T}, sz) where {T} =
    AbsorbingOutflow(T(outflow.time === nothing ? 3 * sqrt(3) * maximum(sz) : outflow.time))

"""
    ForcedOutflow(outflow, last_force)

`outflow` together with the per-node force ([`NodeForce`](@ref)) of the last completed step, for the treatments that
read the velocity a boundary node had then: it is the first moment of the node's post-collision distributions minus half of
the force of that step, not of the force of the step being computed. Made for each step by `_step_outflow`; not for users.
"""
struct ForcedOutflow{O<:AbstractOutflow,F<:NodeForce} <: AbstractOutflow
    outflow::O
    last_force::F
end
Adapt.adapt_structure(to, o::ForcedOutflow) = ForcedOutflow(o.outflow, Adapt.adapt(to, o.last_force))

_with_last_force(outflow::AbstractOutflow, last_force) = outflow
_with_last_force(outflow::Union{AveragedOutflow,AbsorbingOutflow}, last_force::NodeForce) =
    ForcedOutflow(outflow, last_force)

@inline treatment(o::AbstractOutflow) = o
@inline treatment(o::ForcedOutflow) = o.outflow
@inline last_force(::AbstractOutflow) = nothing
@inline last_force(o::ForcedOutflow) = o.last_force

# The velocity and density deviation of a boundary node at the end of the last step, from its own
# post-collision distributions. `last` is the per-node force of that step; `nothing` with a uniform force, which is zero
@inline last_moments(last::Nothing, F::SVector{D,T}, f, lat::AbstractLattice{D,Q}, I) where {D,Q,T} =
    moments(ntuple(@inline(q -> @inbounds(f[I, q])), Val(Q)), lat, zero(SVector{D,T}))
@inline last_moments(last::NodeForce{D,T}, F::NodeForce{D,T}, f, lat::AbstractLattice{D,Q}, I) where {D,Q,T} =
    moments(ntuple(@inline(q -> @inbounds(f[I, q])), Val(Q)), lat, -node_force(last, I))

"""
    node_state(outflow, fl, t, ρ, u, lattice, F, I, f, incoming, op)

`node_state` with the treatment `outflow` of the density boundary nodes. `F` is the force of this step. `f` holds the
post-collision distributions of the previous step (the array being read, `TwoGrid` only), and
`incoming(J)` returns the distributions entering node `J` in this step with the same wall treatment as for
`I`. `op` is the collision operator of the simulation (for the Brinkman correction of the velocity of the
neighbour). With `RegularizedOutflow` none of the three is used, and this is the same as
`node_state(fl, t, ρ, u, lattice, F, I)`.
"""
@inline node_state(::RegularizedOutflow, fl::NTuple{Q,T}, t::UInt8, ρ, u::AbstractArray{T},
                    lat::AbstractLattice{D,Q}, F, I::CartesianIndex{D}, f, incoming, op) where {D,Q,T} =
    node_state(fl, t, ρ, u, lat, F, I)

@inline function node_state(outflow::AbstractOutflow, fl::NTuple{Q,T}, t::UInt8, ρ, u::AbstractArray{T},
                            lat::AbstractLattice{D,Q}, F, I::CartesianIndex{D}, f, incoming, op) where {D,Q,T}
    if t == FLUID
        δρ, v = moments(fl, lat, node_force(F, I))
        return fl, δρ, v
    end
    ## The reconstruction is called at one place only, and its result is replaced at density boundary nodes
    freg, δρ, v = open_boundary(fl, t, node_velocity(u, I, T), @inbounds(ρ[I]) - 1, lat, F, I)
    node_kind(t) == DENSITY_BC || return freg, δρ, v
    return outflow_state(treatment(outflow), last_force(outflow), fl, t, δρ, v, ρ, lat, F, I, f, incoming, op)
end

# `δρ` is the given density deviation and `v` the velocity from the mass relation. `ρ` is the density array
# (its size is that of the domain). `last` is the force of the last step (`last_moments`)
@inline function outflow_state(::AveragedOutflow, last, fl::NTuple{Q,T}, t::UInt8, δρ::T, v::SVector{D,T}, ρ,
                               lat::AbstractLattice{D,Q}, F, I::CartesianIndex{D}, f, incoming, op) where {D,Q,T}
    c = velocities(lat)
    n = SVector{D,T}(@inbounds c[node_normal(t)])
    ## The velocity of the node in the previous step
    vold = last_moments(last, F, f, lat, I)[2]
    va = (v + sdot(vold, n) * n) / 2
    return regularized_rebuild(fl, t, δρ, va, lat, F, I), δρ, va
end

@inline function outflow_state(::ExtrapolatedOutflow, last, fl::NTuple{Q,T}, t::UInt8, δρ::T, v::SVector{D,T}, ρ,
                               lat::AbstractLattice{D,Q}, F, I::CartesianIndex{D}, f, incoming, op) where {D,Q,T}
    c = velocities(lat)
    ## The inner neighbour, found as the normal was (`_set_normals!`): across the periodic edge of the domain
    ## if the boundary layer lies at one end and the fluid at the other. `ρ` has the size of the domain
    J = upstream(I, -(@inbounds c[node_normal(t)]), size(ρ))
    gJ = incoming(J)
    ## `mJ` is the bare first moment `m/ρ` of `g_J`. The velocity of `J` as its collision sees it is
    ## `vJ = (m + G/2)/ρ` with the force `G` acting on `J`: the body force `F_J` of this step plus the drag of a
    ## Brinkman node, which gives `vJ = (mJ + F_J/(2ρ))/(1 + α/2)` (`collide` of `BrinkmanNode`, porosity.jl;
    ## `J` is a fluid node, where `α` may be non-zero).
    δρJ, mJ = moments(gJ, lat, zero(SVector{D,T}))
    vJ = outflow_velocity_factor(op, J, T) * with_half_force(mJ, F, J, δρJ)
    feqJ, feq = extrapolation_equilibria(δρJ, mJ, δρ, vJ, lat, F, I)
    return ntuple(@inline(q -> feq[q] + (gJ[q] - feqJ[q])), Val(Q)), δρ, vJ
end

# `v + F_J/(2ρ)` with the force of node `J` (nothing for a uniform force, which is zero, `_check_open_force`)
@inline with_half_force(v, ::SVector, J, δρ) = v
@inline with_half_force(v, F::NodeForce, J, δρ) = v + node_force(F, J) / (2 * (1 + δρ))

# What `ExtrapolatedOutflow` subtracts at the neighbour `J`, and puts back at the boundary node `I`.
# Without a body force: the equilibrium about the bare moment `mJ` of `J`, so that the non-equilibrium part carries no
# mass and no momentum (about `vJ` it would carry the `-G/2` of a drag into the boundary node, where none acts).
@inline extrapolation_equilibria(δρJ, mJ, δρ, vJ, lat, ::SVector, I) =
    equilibrium(δρJ, mJ, lat), equilibrium(δρ, vJ, lat)
# With a per-node force: `f^eq - S/2` with Guo's source `S`, at `J` with the total force `G = 2ρ_J (vJ - mJ)` (drag included), at `I` with
# the body force of `I`. The non-equilibrium part is then the stress of `J` alone, whatever the two forces are.
@inline extrapolation_equilibria(δρJ, mJ, δρ, vJ, lat, F::NodeForce, I) =
    forced_equilibrium(δρJ, vJ, lat, 2 * (1 + δρJ) * (vJ - mJ)), forced_equilibrium(δρ, vJ, lat, node_force(F, I))

# The distributions entering a node in equilibrium under the force `F`: `f^eq - S/2` with Guo's source `S`, so that their
# momentum is `ρu - F/2`
@inline forced_equilibrium(δρ::T, v::SVector{D,T}, lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {D,Q,T} =
    ntuple(Val(Q)) do q
        @inline
        Sp, Sm = guo_source(v, F, lat, q)
        equilibrium(δρ, v, lat, q) - (Sp + Sm) / 2
    end

# The average `m̄` is not stored: the condition of the previous step, solved for it, gives it from the density and
# momentum the node had then, `m̄ = (m + c_s δ) ρ_b/ρ` with `δ = ρ - ρ_b`. (After `set_density_bc!`, `m̄` is thereby the one for which
# the node keeps its density at first.)
@inline function outflow_state(outflow::AbsorbingOutflow, last, fl::NTuple{Q,T}, t::UInt8, δρb::T, v::SVector{D,T}, ρ,
                               lat::AbstractLattice{D,Q}, F, I::CartesianIndex{D}, f, incoming, op) where {D,Q,T}
    c = velocities(lat)
    n = SVector{D,T}(@inbounds c[node_normal(t)])
    cs = sqrt(T(1) / 3)
    δρold, vold = last_moments(last, F, f, lat, I)
    mold = (1 + δρold) * sdot(vold, n)
    δ = δρold - δρb
    mbar = (mold + cs * δ) * ((1 + δρb) / (1 + δρold))
    mbar += (mold - mbar) / outflow.time
    ## `S = δρ - m` is given by the incoming distributions (and the force, included in `v`); `v` satisfies it for
    ## the given density
    S = δρb - (1 + δρb) * sdot(v, n)
    Z = cs - mbar / (1 + δρb)
    δρ = (Z * δρb + S + mbar) / (1 + Z)
    va = (δρ - S) / (1 + δρ) * n
    return regularized_rebuild(fl, t, δρ, va, lat, F, I), δρ, va
end

# Factor from `moments` to the velocity of node `J` in the collision: 1 without porosity. The method for
# `Brinkman` is in porosity.jl.
@inline outflow_velocity_factor(op, J, ::Type{T}) where {T} = one(T)

# Steps 2 and 3 of `open_boundary` (kernels.jl) with a given density deviation and velocity: the
# non-equilibrium part of the directions coming from outside by bounce-back, then the equilibrium plus the
# projection of the non-equilibrium stress. `open_boundary` keeps its own copy of these lines: calling this
# function from there changed the generated code of the default (a few more index computations).
@inline function regularized_rebuild(fl::NTuple{Q,T}, t::UInt8, δρ::T, v::SVector{D,T},
                                     lat::AbstractLattice{D,Q}) where {D,Q,T}
    c = velocities(lat)
    cn = normal_components(c, node_normal(t))
    feq = equilibrium(δρ, v, lat)
    fneq = ntuple(@inline(q -> ifelse(cn[q] > 0, fl[opposite(q)] - feq[opposite(q)], fl[q] - feq[q])), Val(Q))
    Π = ntuple(@inline(a -> tuplesum(ntuple(@inline(q -> (fneq[q] * c[q][a]) * SVector{D,T}(c[q])), Val(Q)))), Val(D))
    return ntuple(@inline(q -> feq[q] + stress_projection(Π, lat, q)), Val(Q))
end

# The same with the force `F` acting on the node: `f^eq - G/2` with Guo's source `G` in place of `f^eq` (the derivation is in the
# docstring of `open_boundary` with a force, kernels.jl)
@inline function regularized_rebuild(fl::NTuple{Q,T}, t::UInt8, δρ::T, v::SVector{D,T},
                                     lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {D,Q,T}
    c = velocities(lat)
    cn = normal_components(c, node_normal(t))
    feq = forced_equilibrium(δρ, v, lat, F)
    g = ntuple(@inline(q -> ifelse(cn[q] > 0, fl[opposite(q)] - feq[opposite(q)], fl[q] - feq[q])), Val(Q))
    Π = ntuple(@inline(a -> tuplesum(ntuple(@inline(q -> (g[q] * c[q][a]) * SVector{D,T}(c[q])), Val(Q)))), Val(D))
    return ntuple(@inline(q -> feq[q] + stress_projection(Π, lat, q)), Val(Q))
end

@inline regularized_rebuild(fl::NTuple, t::UInt8, δρ, v, lat, F::SVector, I::CartesianIndex) =
    regularized_rebuild(fl, t, δρ, v, lat)
@inline regularized_rebuild(fl::NTuple, t::UInt8, δρ, v, lat, F::NodeForce, I::CartesianIndex) =
    regularized_rebuild(fl, t, δρ, v, lat, node_force(F, I))

# Checks at construction: the options other than the default need `TwoGrid`
_check_outflow(::RegularizedOutflow, streaming) = nothing
_check_outflow(outflow::AbstractOutflow, streaming) = streaming isa TwoGrid || throw(ArgumentError(
    "outflow = $(nameof(typeof(outflow)))() is only available with streaming = TwoGrid(); it reads " *
    "distributions that EsotericPull overwrites during a step"))
