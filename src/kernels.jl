# Streaming, and thin KernelAbstractions wrappers.
#
# Array shapes: distributions `f` are (dims..., Q), velocity `u` is (dims..., D).
# `f` holds the post-collision distributions, pulled at the start of the next step.

const FLUID = 0x00
const SOLID = 0x01
# Open-boundary nodes. The low 2 bits are the kind; above them is the inward normal (the index of the
# lattice velocity pointing to the fluid side).
const VELOCITY_BC = 0x02   # velocity given. The value is stored in `u`
const DENSITY_BC = 0x03    # density (pressure) given. The value is stored in `ρ`
@inline node_kind(t::UInt8) = t & 0x03
@inline node_normal(t::UInt8) = Int(t >> 2)
@inline open_flag(kind::UInt8, normal::Integer) = kind | (UInt8(normal) << 2)

# Upstream node. The edges of the domain are periodic (non-periodic boundaries are made with solid nodes).
@inline function upstream(I::CartesianIndex{D}, c::SVector{D,Int}, sz::NTuple{D,Int}) where {D}
    return CartesianIndex(ntuple(Val(D)) do d
        @inline
        s = I[d] - c[d]
        ifelse(s < 1, sz[d], ifelse(s > sz[d], 1, s))
    end)
end

@inline node_velocity(u, I::CartesianIndex{D}, ::Type{T}) where {D,T} =
    SVector{D,T}(ntuple(@inline(d -> @inbounds(u[I, d])), Val(D)))

@inline function node_density(f, I, ::Val{Q}) where {Q}
    return 1 + tuplesum(ntuple(@inline(q -> @inbounds(f[I, q])), Val(Q)))
end

# Wall treatment. The kernel variant is chosen by type.
#
# The CPU backend (PoCL) vectorizes across the node loop (the loop over work-items). This only works when
# the node update has no conditional reads or writes and no inner loop, and whether it works makes a
# difference of at least 2x in Float32 (benchmark/mlups.jl).
# The moving-wall correction reads `u` of the solid nodes per direction, which does not pay off without
# branches. So simulations whose walls are all stationary (most simulations) use a dedicated variant that
# updates every node without a branch on the node type.
# With `TwoGrid` on the CPU, simulations with moving walls, open boundaries or interpolated walls use this
# variant too, followed by the general one on the nodes that need it (`_step_two_passes!`, simulation.jl).
#
# `B` tells whether `pull` reads only the bounce-back value it uses (`true`) or reads both candidates and
# selects one without a branch (`false`). `step!` uses `true` on GPUs and `false` on the CPU
# (`_branch_gather`, simulation.jl); both give the same values (issue #121).
struct StaticWalls{B} end
struct MovingWalls{B} end
StaticWalls() = StaticWalls{false}()
MovingWalls() = MovingWalls{false}()
# Simulations with open boundaries (nodes with a given velocity or density). The general variant, which
# also handles moving walls. `outflow` is the treatment of the density boundary nodes (outflow.jl).
struct OpenBoundaries{O<:AbstractOutflow}
    outflow::O
end
OpenBoundaries() = OpenBoundaries(RegularizedOutflow())
# The outflow treatment may hold an array (`ForcedOutflow`, outflow.jl)
Adapt.adapt_structure(to, w::OpenBoundaries) = OpenBoundaries(Adapt.adapt(to, w.outflow))
# Interpolated bounce-back using the wall distances. Walls are stationary. Also handles open boundaries.
struct InterpolatedWalls end
# Interpolated bounce-back with openings: links that cross an opening of the shape (`openings` of
# `Simulation`) get the momentum term of a moving wall. Also handles open boundaries.
struct InterpolatedOpenings end

"""
    pull(f, flags, lattice, I, Val(branch) = Val(false))

Gather the distributions entering node `I` from upstream. If the upstream node is solid, use the node's own
distribution in the opposite direction (halfway bounce-back). All walls are taken as stationary.

With `branch = false`, all reads are unconditional and the selection uses `ifelse` (no branches), so the CPU
vectorizes the loop over the nodes. With `branch = true`, only the value that is used is read; on GPUs this
saves up to `Q` reads per node. Both give the same values. `step!` uses `branch = true` on GPUs only.
"""
@inline function pull(f, flags, lat::AbstractLattice{D,Q}, I::CartesianIndex{D},
                      ::Val{B} = Val(false)) where {D,Q,B}
    c = velocities(lat)
    sz = size(flags)
    return ntuple(Val(Q)) do q
        @inline
        J = upstream(I, c[q], sz)
        if B
            @inbounds flags[J] != SOLID ? f[J, q] : f[I, opposite(q)]
        else
            @inbounds ifelse(flags[J] != SOLID, f[J, q], f[I, opposite(q)])
        end
    end
end

"""
    wall_correction(fl, f, flags, u, lattice, I)

Momentum correction for moving walls. `fl` holds the distributions gathered as if the walls were stationary
(halfway bounce-back already applied); `6 w_q ρ_w (c_q · u_w)` is added in the directions whose upstream
node is solid. The wall velocity is stored in `u` at the solid nodes.

The wall density `ρ_w` is the reference density 1 (the same reference as for the stored form with the
weights subtracted), not the density of the node (issue #83, scripts/25_cavity_instability.jl). Using the
density of the node (the sum of the distributions entering it) adds a term proportional to the density
deviation, `6 w_q δρ (c_q · u_w)`, to the correction, and

- in the lid-driven cavity, a striped mode that alternates in sign every step and from node to node in x
  (eigenvalue close to -1) was driven by it and grew, diverging after tens of thousands to hundreds of
  thousands of steps.
- the corrections on diagonal links of neighbouring wall nodes no longer cancelled overall, and when the
  wall velocity varied in space (stopping the corners of the cavity, a smooth velocity profile) the mass
  increased or decreased.

With the reference density, the sum of the corrections depends only on the wall velocity. For a flat wall
moving tangentially at a uniform velocity, the sum is zero at each node. When the velocity varies in space it
is not zero at each node, but summed along the wall the neighbours cancel and only the terms at the two ends
of the moving section remain (zero if the wall velocity is the same at both ends). The difference from using
the density of the node is O(δρ u_w), the same order as the compressibility error. With an initial density
far from 1 (e.g. `density = 2`), the wall acts on a fluid of density ρ0 as a wall moving at `u_w/ρ0`.
"""
@inline function wall_correction(fl::NTuple{Q,T}, flags, u::AbstractArray{T},
                                 lat::AbstractLattice{D,Q}, I::CartesianIndex{D}) where {T,D,Q}
    # `T` comes from the type parameter. Capturing `T = eltype(f)` in a closure does not propagate as a
    # concrete type on Julia 1.10, and the kernel fails to compile.
    c = velocities(lat)
    w = weights(lat, T)
    sz = size(flags)
    return ntuple(Val(Q)) do q
        @inline
        J = upstream(I, c[q], sz)
        @inbounds if flags[J] != SOLID
            fl[q]
        else
            cu = sdot(c[q], node_velocity(u, J, T))
            cu == 0 ? fl[q] : fl[q] + 6 * w[q] * cu
        end
    end
end

"""
    pull(f, flags, u, lattice, I)

Gather the distributions entering node `I` from upstream. The variant for moving walls.
"""
@inline pull(f, flags, u, lat, I) = wall_correction(pull(f, flags, lat, I), flags, u, lat, I)

@inline pull(::StaticWalls{B}, f, flags, u, lat, I) where {B} = pull(f, flags, lat, I, Val(B))
@inline pull(::MovingWalls{B}, f, flags, u, lat, I) where {B} =
    wall_correction(pull(f, flags, lat, I, Val(B)), flags, u, lat, I)
@inline pull(::OpenBoundaries, f, flags, u, lat, I) = pull(f, flags, u, lat, I)

# The writes are unrolled instead of a `for q in 1:Q` loop. As a loop, Q=19 is not unrolled, the tuple is
# put on the stack, and the node loop is no longer vectorized.
@inline function store!(f, I, fl::NTuple{Q}) where {Q}
    ntuple(@inline(q -> (@inbounds f[I, q] = fl[q]; nothing)), Val(Q))
    return nothing
end

@inline function store_velocity!(u, I, v::SVector{D}) where {D}
    ntuple(@inline(d -> (@inbounds u[I, d] = v[d]; nothing)), Val(D))
    return nothing
end

"""
    pull_interpolated(f, flags, qw, lattice, I)

Gather the distributions entering node `I`. Directions whose upstream node is solid use linear interpolated
bounce-back with the wall distance (Bouzidi, Firdaouss & Lallemand, Phys. Fluids 13, 3452 (2001)).

Let `q` be the incoming direction, `o` its opposite (towards the wall), and `d = qw[I, q]` the distance
from `I` to the wall divided by the link length (0 < d ≤ 1). From the post-collision distributions `f`:

- `d < 1/2`: `2d f[I, o] + (1 - 2d) f[I + c_q, o]` (uses the neighbour on the side away from the wall)
- `d ≥ 1/2`: `(f[I, o] + (2d - 1) f[I, q]) / 2d`

At `d = 1/2` both reduce to halfway bounce-back. If `d < 1/2` and the neighbour on the far side is solid,
halfway bounce-back is used. The weights sum to 1, so this holds for the distributions with the weights
subtracted as well.
"""
@inline function pull_interpolated(f::AbstractArray{T}, flags, qw, lat::AbstractLattice{D,Q},
                                   I::CartesianIndex{D}) where {T,D,Q}
    c = velocities(lat)
    sz = size(flags)
    return ntuple(Val(Q)) do q
        @inline
        J = upstream(I, c[q], sz)
        @inbounds if flags[J] != SOLID
            f[J, q]
        else
            o = opposite(q)
            d = qw[I, q]
            if d < T(0.5)
                K = upstream(I, -c[q], sz)
                flags[K] != SOLID ? 2d * f[I, o] + (1 - 2d) * f[K, o] : f[I, o]
            else
                (f[I, o] + (2d - 1) * f[I, q]) / (2d)
            end
        end
    end
end

"""
    AbstractWallInterpolation

How interpolated bounce-back uses the distance to the wall (`wall_interpolation` of [`Simulation`](@ref)):
[`BouzidiInterpolation`](@ref) (default) or [`CentralInterpolation`](@ref).
"""
abstract type AbstractWallInterpolation end

"""
    BouzidiInterpolation()

Linear interpolated bounce-back of Bouzidi, Firdaouss & Lallemand, Phys. Fluids 13, 3452 (2001), the default. The
position of the wall it stands for shifts slightly with the viscosity in lattice units, also with
[`TRT`](@ref) at a fixed `Λ`. The error vanishes at second order in the grid spacing, but on coarse grids a permeability
depends on `ν`.
"""
struct BouzidiInterpolation <: AbstractWallInterpolation end

"""
    CentralInterpolation()

Central linear interpolation (CLI) of Ginzburg, Verhaeghe & d'Humières, Commun. Comput. Phys. 3, 427 (2008), in the form
of eq. (14) of arXiv:1508.02960. It reads the same two nodes as [`BouzidiInterpolation`](@ref). With [`TRT`](@ref) at a
fixed `Λ`, these walls do not depend on the viscosity in lattice units in steady slow (Stokes) flow, so neither does the permeability
of a periodic medium. Use it for porous media. With `BGK` the dependence on the viscosity remains, as for halfway bounce-back.

Not available with `openings` and with the adjoint. Like the default it does not conserve mass exactly.
"""
struct CentralInterpolation <: AbstractWallInterpolation end

# The wall distances as the kernels get them. The type selects the method of `pull_interpolated`
struct CentralDistances{A}
    d::A
end
Adapt.adapt_structure(to, w::CentralDistances) = CentralDistances(Adapt.adapt(to, w.d))
Base.isempty(w::CentralDistances) = isempty(w.d)

_distances(::BouzidiInterpolation, qw) = qw
_distances(::CentralInterpolation, qw) = CentralDistances(qw)

"""
    pull_interpolated(f, flags, qw::CentralDistances, lattice, I)

The same for [`CentralInterpolation`](@ref). With `q`, `o` and `d` as above,

    f[I, o] + κ (f[I + c_q, o] - f[I, q]),   κ = (1 - 2d) / (1 + 2d)

for every `d`; halfway bounce-back if the neighbour on the far side is solid.
"""
@inline function pull_interpolated(f::AbstractArray{T}, flags, qw::CentralDistances, lat::AbstractLattice{D,Q},
                                   I::CartesianIndex{D}) where {T,D,Q}
    c = velocities(lat)
    sz = size(flags)
    return ntuple(Val(Q)) do q
        @inline
        J = upstream(I, c[q], sz)
        @inbounds if flags[J] != SOLID
            f[J, q]
        else
            o = opposite(q)
            d = qw.d[I, q]
            K = upstream(I, -c[q], sz)
            flags[K] != SOLID ? f[I, o] + (1 - 2d) / (1 + 2d) * (f[K, o] - f[I, q]) : f[I, o]
        end
    end
end

# Kinds of the links in `LinkOpenings`
const WALL_LINK = 0x00       # a wall (or not a link into a solid node)
const VELOCITY_LINK = 0x01   # crosses a velocity opening. The value is `6 w_q (c_q · u)`
const PRESSURE_LINK = 0x02   # crosses a pressure opening. The value is the density deviation `ρ - 1`

"""
    LinkOpenings(value, kind)

The openings of a simulation (`openings` of `Simulation`), per link. `kind[I, q]` tells whether the link
from node `I` to its upstream node in direction `q` crosses an opening (`VELOCITY_LINK`,
`PRESSURE_LINK`) or not (`WALL_LINK`), and `value[I, q]` holds the value given there. Both arrays have the
shape of the wall distances `qw`. The values of the velocity links are multiplied by `scale` (1 unless
changed by [`set_openings!`](@ref)), which is passed to the kernel by value.
"""
struct LinkOpenings{P,A,K,T}
    value::A
    kind::K
    scale::T
end
## `P`: whether there are pressure links (the velocity of the node is computed only then; a type parameter,
## so that simulations with velocity openings only do not carry that code)
LinkOpenings{P}(value::A, kind::K, scale::T = one(eltype(value))) where {P,A,K,T} =
    LinkOpenings{P,A,K,T}(value, kind, scale)
LinkOpenings(value, kind) = LinkOpenings{any(==(PRESSURE_LINK), kind)}(value, kind)
Adapt.adapt_structure(to, o::LinkOpenings{P}) where {P} =
    LinkOpenings{P}(Adapt.adapt(to, o.value), Adapt.adapt(to, o.kind), o.scale)

"""
    pull_openings(f, flags, qw, openings, lattice, F, I)

Gather the distributions entering node `I`, with interpolated bounce-back at walls and at openings
(`openings` is a [`LinkOpenings`](@ref)). Let `q` be the incoming direction of a link into a solid node,
`o` its opposite, `d = qw[I, q]` the wall distance and `K = I + c_q` the neighbour on the side away from
the wall. With the post-collision distributions `f`,

- `d < 1/2`: `s (2d f[I, o] + (1 - 2d) f[K, o]) + B` (`s f[I, o] + B` if `K` is solid)
- `d ≥ 1/2`: `(s f[I, o] + (2d - 1) f[I, q] + B) / 2d`

Walls have `s = 1` and `B = 0` (as [`pull_interpolated`](@ref)). Velocity openings have `s = 1` and the
momentum term of a moving wall, `B = 6 w_q (c_q · u)` times the scale of `openings` (linear interpolated bounce-back of a moving wall:
Bouzidi, Firdaouss & Lallemand, Phys. Fluids 13, 3452 (2001); Lallemand & Luo, J. Comput. Phys. 184, 406
(2003)). Pressure openings have `s = -1` and
`B = 2 w_q (δρ + ρ (9/2 (c_q · u)² - 3/2 u²))` with the given density `ρ = 1 + δρ` and the velocity `u`
of node `I` (anti-bounce-back, Ginzburg, Verhaeghe & d'Humières, Commun. Comput. Phys. 3, 427 (2008);
Krüger et al., The Lattice Boltzmann Method (2017), sec. 5.3.4, with the linear interpolation of
Bouzidi). The forms are those of the distributions with the weights included, rewritten for the stored
form (weights subtracted).

The velocity of `I` is computed from its own post-collision distributions, and only if `I` has a link
into a pressure opening.
"""
@inline function pull_openings(f::AbstractArray{T}, flags, qw, op::LinkOpenings{P}, lat::AbstractLattice{D,Q},
                               F, I::CartesianIndex{D}) where {T,D,Q,P}
    c = velocities(lat)
    w = weights(lat, T)
    sz = size(flags)
    ## The velocity of the node (at the time of `f`), for the anti-bounce-back of pressure openings
    pressure = P && tuplesum(ntuple(@inline(q -> Int(@inbounds(op.kind[I, q]) == PRESSURE_LINK)), Val(Q))) > 0
    uI = if pressure
        moments(ntuple(@inline(q -> @inbounds(f[I, q])), Val(Q)), lat, -node_force(F, I))[2]
    else
        zero(SVector{D,T})
    end
    return ntuple(Val(Q)) do q
        @inline
        J = upstream(I, c[q], sz)
        @inbounds if flags[J] != SOLID
            f[J, q]
        else
            o = opposite(q)
            d = qw[I, q]
            k = op.kind[I, q]
            b = op.value[I, q]
            ispressure = P && k == PRESSURE_LINK
            s = ifelse(ispressure, -one(T), one(T))
            B = if ispressure
                cu = sdot(c[q], uI)
                2 * w[q] * (b + (1 + b) * (9 * cu * cu / 2 - 3 * sdot(uI, uI) / 2))
            else
                ifelse(k == VELOCITY_LINK, op.scale * b, zero(T))
            end
            if d < T(0.5)
                K = upstream(I, -c[q], sz)
                s * (flags[K] != SOLID ? 2d * f[I, o] + (1 - 2d) * f[K, o] : f[I, o]) + B
            else
                (s * f[I, o] + (2d - 1) * f[I, q] + B) / (2d)
            end
        end
    end
end

"""
    open_boundary(fl, t, ub, δρb, lattice)

At an open-boundary node, rebuild the incoming distributions `fl` and return them together with the density
deviation and the velocity. `t` is the node flag; `ub` and `δρb` are the given velocity and density deviation
(only one of them is used, depending on the kind).

With `n` the inward normal, the distributions in directions with `c·n > 0` should come from outside the
domain, and the gathered values are meaningless. The node is closed from the remaining distributions as
follows (regularized boundary condition, Latt & Chopard, Phys. Rev. E 77, 056703 (2008)).

1. From the mass relation `ρ (1 - u·n) = Σ_{c·n=0} f + 2 Σ_{c·n<0} f`, find the density for a velocity
   boundary, or the normal velocity for a density boundary (the tangential velocity is set to zero on a
   density boundary).
2. Replace the non-equilibrium part of the directions coming from outside by that of the opposite directions
   (bounce-back), and compute the non-equilibrium stress `Π = Σ c c f^neq`.
3. Rebuild the distributions in all directions as `f^eq + (9/2) w (c c - I/3) : Π`.

Everything is local to the node and independent of the dimension, the lattice and the streaming scheme.
No body force is included; the method with a last argument `F` includes one.
"""
@inline function open_boundary(fl::NTuple{Q,T}, t::UInt8, ub::SVector{D,T}, δρb::T,
                               lat::AbstractLattice{D,Q}) where {D,Q,T}
    c = velocities(lat)
    n = SVector{D,T}(@inbounds c[node_normal(t)])
    cn = normal_components(c, node_normal(t))
    S = tuplesum(ntuple(@inline(q -> ifelse(cn[q] == 0, fl[q], ifelse(cn[q] < 0, 2 * fl[q], zero(T)))), Val(Q)))
    isvelocity = node_kind(t) == VELOCITY_BC
    δρ = isvelocity ? (S + sdot(n, ub)) / (1 - sdot(n, ub)) : δρb
    ## Written to avoid subtracting numbers close to 1 (prevents cancellation error in single precision)
    v = isvelocity ? ub : (δρb - S) / (1 + δρb) * n
    feq = equilibrium(δρ, v, lat)
    fneq = ntuple(@inline(q -> ifelse(cn[q] > 0, fl[opposite(q)] - feq[opposite(q)], fl[q] - feq[q])), Val(Q))
    ## Rows of the stress Π[a, :]
    Π = ntuple(@inline(a -> tuplesum(ntuple(@inline(q -> (fneq[q] * c[q][a]) * SVector{D,T}(c[q])), Val(Q)))), Val(D))
    freg = ntuple(@inline(q -> feq[q] + stress_projection(Π, lat, q)), Val(Q))
    return freg, δρ, v
end

"""
    open_boundary(fl, t, ub, δρb, lattice, F)

The same with the force `F` that acts on the node in this step (a per-node force, [`NodeForce`](@ref)).

With Guo's forcing, the distributions entering the node carry the momentum `Σ_q c_q f_q = ρu - F/2`. Let `S₀`, `S₊` and
`S₋` be the sums of `f` over the directions with `c·n = 0`, `> 0` (unknown) and `< 0`. Then

    ρ = S₀ + S₊ + S₋,    S₊ - S₋ = ρ u·n - F·n/2,

and eliminating `S₊` gives the mass relation

    ρ (1 - u·n) = S₀ + 2 S₋ - F·n/2.

The weights satisfy `Σ_{c·n=0} w + 2 Σ_{c·n<0} w = 1`, so with the stored deviations `h_q = f_q - w_q` and
`S = Σ_{c·n=0} h + 2 Σ_{c·n<0} h` it reads `δρ - ρ u·n = S - F·n/2`: `S` is replaced by `S - F·n/2` in both kinds of
boundary.

The part to bounce back changes too. To first order in the gradients,
`f_q = f^eq_q - G_q/2 + g_q`, where `G_q` is Guo's source without its relaxation factor (`Σ G = 0`, `Σ c G = F`,
`Σ c c G = uF + Fu`), and `g_q` carries only the stress and is even in `c_q`. So `f^eq - G/2` takes the place of `f^eq` in
steps 2 and 3. The result has the density `ρ` and the momentum `ρu - F/2` that the collision with `F` expects, and is
exact for a fluid at rest under a constant force (`f = f^eq - G/2`, `g = 0`).
"""
@inline function open_boundary(fl::NTuple{Q,T}, t::UInt8, ub::SVector{D,T}, δρb::T,
                               lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {D,Q,T}
    c = velocities(lat)
    n = SVector{D,T}(@inbounds c[node_normal(t)])
    cn = normal_components(c, node_normal(t))
    S = tuplesum(ntuple(@inline(q -> ifelse(cn[q] == 0, fl[q], ifelse(cn[q] < 0, 2 * fl[q], zero(T)))), Val(Q))) -
        sdot(n, F) / 2
    isvelocity = node_kind(t) == VELOCITY_BC
    δρ = isvelocity ? (S + sdot(n, ub)) / (1 - sdot(n, ub)) : δρb
    v = isvelocity ? ub : (δρb - S) / (1 + δρb) * n
    return regularized_rebuild(fl, t, δρ, v, lat, F), δρ, v
end

# The reconstruction for the force of the simulation. A uniform force is zero with open boundaries
# (`_check_open_force`), and the method without a force is used, so that nothing is computed for it.
@inline open_boundary(fl::NTuple, t::UInt8, ub, δρb, lat, F::SVector, I::CartesianIndex) =
    open_boundary(fl, t, ub, δρb, lat)
@inline open_boundary(fl::NTuple, t::UInt8, ub, δρb, lat, F::NodeForce, I::CartesianIndex) =
    open_boundary(fl, t, ub, δρb, lat, node_force(F, I))

# Component of each lattice velocity along the normal (lattice velocity number `k`). The set of lattice
# velocities is taken through the argument type so that static analysis (JET), which analyses the lattice
# as an abstract type, does not suspect dot products between velocities of different lattices.
@inline normal_components(c::Tuple, k::Int) = map(@inline(cq -> sdot(cq, @inbounds(c[k]))), c)

# Decide the distributions and macroscopic fields passed to the collision, according to the node kind. `F` is the
# force of this step, uniform or per node.
@inline function node_state(fl::NTuple{Q,T}, t::UInt8, ρ, u::AbstractArray{T}, lat::AbstractLattice{D,Q}, F,
                            I::CartesianIndex{D}) where {D,Q,T}
    if t == FLUID
        δρ, v = moments(fl, lat, node_force(F, I))
        return fl, δρ, v
    else
        return open_boundary(fl, t, node_velocity(u, I, T), @inbounds(ρ[I]) - 1, lat, F, I)
    end
end

"""
    stream_collide!(fnew, f, flags, ρ, u, lattice, op, F, walls, I)

One step (pull and collision) at node `I`. The body of the kernel, unaware of the backend.

With `StaticWalls`, every node is computed and written unconditionally. Solid nodes get the same value as
at initialization (zero in the form with the weights subtracted), so their contents are the same as if
nothing were written. The distributions at solid nodes are never read.
"""
@inline function stream_collide!(fnew, f, flags, ρ, u, lat::AbstractLattice{D,Q}, op, F,
                                 walls::StaticWalls, I::CartesianIndex{D}) where {D,Q}
    fl = pull(walls, f, flags, u, lat, I)
    FI = node_force(F, I)
    δρ, v = moments(fl, lat, FI)
    fo = collide(local_collision(op, I), fl, δρ, v, lat, FI)
    fluid = @inbounds(flags[I]) == FLUID
    store!(fnew, I, ntuple(@inline(q -> ifelse(fluid, fo[q], zero(fo[q]))), Val(Q)))
    return nothing
end

@inline function stream_collide!(fnew, f, flags, ρ, u, lat::AbstractLattice{D,Q}, op, F,
                                 walls::MovingWalls, I::CartesianIndex{D}) where {D,Q}
    if @inbounds(flags[I]) == FLUID
        fl = pull(walls, f, flags, u, lat, I)
        FI = node_force(F, I)
        δρ, v = moments(fl, lat, FI)
        store!(fnew, I, collide(local_collision(op, I), fl, δρ, v, lat, FI))
    end
    return nothing
end

@inline function stream_collide!(fnew, f, flags, ρ, u, lat::AbstractLattice{D,Q}, op, F,
                                 walls::OpenBoundaries, I::CartesianIndex{D}) where {D,Q}
    t = @inbounds flags[I]
    if t != SOLID
        FI = node_force(F, I)
        fl, δρ, v = node_state(walls.outflow, pull(f, flags, u, lat, I), t, ρ, u, lat, F, I, f,
                               @inline(J -> pull(f, flags, u, lat, J)), op)
        store!(fnew, I, collide(local_collision(op, I), fl, δρ, v, lat, FI))
    end
    return nothing
end

# One step with interpolated bounce-back. Only non-solid nodes are updated. `outflow` is the treatment
# of the density boundary nodes (outflow.jl).
@inline function stream_collide_interpolated!(fnew, f, flags, ρ, u, qw, lat::AbstractLattice{D,Q},
                                              op, F, outflow, I::CartesianIndex{D}) where {D,Q}
    t = @inbounds flags[I]
    if t != SOLID
        FI = node_force(F, I)
        fl, δρ, v = node_state(outflow, pull_interpolated(f, flags, qw, lat, I), t, ρ, u, lat, F, I, f,
                               @inline(J -> pull_interpolated(f, flags, qw, lat, J)), op)
        store!(fnew, I, collide(local_collision(op, I), fl, δρ, v, lat, FI))
    end
    return nothing
end

# One step with interpolated bounce-back and openings. Only non-solid nodes are updated.
@inline function stream_collide_openings!(fnew, f, flags, ρ, u, qw, ops, lat::AbstractLattice{D,Q},
                                          op, F, outflow, I::CartesianIndex{D}) where {D,Q}
    t = @inbounds flags[I]
    if t != SOLID
        FI = node_force(F, I)
        fl, δρ, v = node_state(outflow, pull_openings(f, flags, qw, ops, lat, F, I), t, ρ, u, lat, F, I, f,
                               @inline(J -> pull_openings(f, flags, qw, ops, lat, F, J)), op)
        store!(fnew, I, collide(local_collision(op, I), fl, δρ, v, lat, FI))
    end
    return nothing
end

# Write out the density and velocity of the fluid nodes. `u` at solid nodes (the wall velocity) is left
# untouched. At open-boundary nodes the given values (`u` of a velocity boundary, `ρ` of a density boundary)
# are not overwritten.
#
# `f` holds the post-collision distributions. Collision keeps the mass and increases the momentum by `F`.
# The Guo forcing velocity is the pre-collision momentum plus `F/2`, so subtracting `F/2` from the
# post-collision momentum gives the same value. Hence the density and velocity at the same time are found
# from the node alone, without reading the neighbours.
@inline function macroscopic!(ρ, u, f, flags, lat::AbstractLattice{D,Q}, F, I) where {D,Q}
    t = @inbounds flags[I]
    if t != SOLID
        fl = ntuple(@inline(q -> @inbounds(f[I, q])), Val(Q))
        write_macroscopic!(ρ, u, t, I, moments(fl, lat, -node_force(F, I))...)
    end
    return nothing
end

@inline function write_macroscopic!(ρ, u, t::UInt8, I, δρ, v)
    node_kind(t) == DENSITY_BC || (@inbounds ρ[I] = 1 + δρ)
    node_kind(t) == VELOCITY_BC || store_velocity!(u, I, v)
    return nothing
end

# KernelAbstractions wrappers. Do not write indexing expressions directly in the body: `inbounds = true`
# does not reach closures written in the body of a `@kernel`, and the bounds-check branches remain.

# One step of two-grid pull with streaming and collision fused.
@kernel inbounds = true function stream_collide_kernel!(fnew, @Const(f), @Const(flags), @Const(ρ),
                                                        @Const(u), lat, op, F, walls)
    I = @index(Global, Cartesian)
    stream_collide!(fnew, f, flags, ρ, u, lat, op, F, walls, I)
end

@kernel inbounds = true function macroscopic_kernel!(ρ, u, @Const(f), @Const(flags), lat, F)
    I = @index(Global, Cartesian)
    macroscopic!(ρ, u, f, flags, lat, F, I)
end

@kernel inbounds = true function stream_collide_interpolated_kernel!(fnew, @Const(f), @Const(flags),
                                                                     @Const(ρ), @Const(u), @Const(qw),
                                                                     lat, op, F, outflow)
    I = @index(Global, Cartesian)
    stream_collide_interpolated!(fnew, f, flags, ρ, u, qw, lat, op, F, outflow, I)
end

@kernel inbounds = true function stream_collide_openings_kernel!(fnew, @Const(f), @Const(flags),
                                                                 @Const(ρ), @Const(u), @Const(qw),
                                                                 ops, lat, op, F, outflow)
    I = @index(Global, Cartesian)
    stream_collide_openings!(fnew, f, flags, ρ, u, qw, ops, lat, op, F, outflow, I)
end

# The same steps on a list of nodes: the second pass of `_step_two_passes!` (simulation.jl), CPU only
@kernel inbounds = true function stream_collide_nodes_kernel!(fnew, @Const(f), @Const(flags), @Const(ρ),
                                                              @Const(u), lat, op, F, walls, @Const(nodes))
    k = @index(Global, Linear)
    stream_collide!(fnew, f, flags, ρ, u, lat, op, F, walls, nodes[k])
end

@kernel inbounds = true function stream_collide_interpolated_nodes_kernel!(fnew, @Const(f), @Const(flags),
                                                                           @Const(ρ), @Const(u), @Const(qw),
                                                                           lat, op, F, outflow, @Const(nodes))
    k = @index(Global, Linear)
    stream_collide_interpolated!(fnew, f, flags, ρ, u, qw, lat, op, F, outflow, nodes[k])
end

@kernel inbounds = true function stream_collide_openings_nodes_kernel!(fnew, @Const(f), @Const(flags),
                                                                       @Const(ρ), @Const(u), @Const(qw), ops,
                                                                       lat, op, F, outflow, @Const(nodes))
    k = @index(Global, Linear)
    stream_collide_openings!(fnew, f, flags, ρ, u, qw, ops, lat, op, F, outflow, nodes[k])
end
