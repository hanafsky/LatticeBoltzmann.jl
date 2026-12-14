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

"""
    NodeForce{D,T}(F)

Per-node body force: `F` is an array of shape `(dims..., D)` and `F[I, d]` is the `d`-th
component of the force density at node `I`. A `Simulation` built with `force` given as an
array or a function holds its force as this type; a uniform force is held as an
`SVector{D,T}`. The kernels read the force of a node with `node_force`, so the uniform
case compiles to the same code as before per-node forces existed.
"""
struct NodeForce{D,T,A<:AbstractArray{T}}
    F::A
end
NodeForce{D,T}(F::AbstractArray{T}) where {D,T} = NodeForce{D,T,typeof(F)}(F)

# Turn the array into its device-side form when the force is passed to a kernel
Adapt.adapt_structure(to, nf::NodeForce{D,T}) where {D,T} = NodeForce{D,T}(Adapt.adapt(to, nf.F))

"""
    node_force(F, I)

The force acting on node `I`: `F` itself for a uniform force (`SVector`), the `I`-th entry of
the array for a [`NodeForce`](@ref). The array is read unconditionally (no branch), so the node
loop can still be vectorized on the CPU.
"""
@inline node_force(F::SVector, I) = F
@inline node_force(F::NodeForce{D,T}, I) where {D,T} = node_velocity(F.F, I, T)

# Wall treatment. The kernel variant is chosen by type.
#
# The CPU backend (PoCL) vectorizes across the node loop (the loop over work-items). This only works when
# the node update has no conditional reads or writes and no inner loop, and whether it works makes a
# difference of at least 2x in Float32 (benchmark/mlups.jl).
# The moving-wall correction reads `u` of the solid nodes per direction, which does not pay off without
# branches. So simulations whose walls are all stationary (most simulations) use a dedicated branch-free
# variant.
struct StaticWalls end
struct MovingWalls end
# Simulations with open boundaries (nodes with a given velocity or density). The general variant, which
# also handles moving walls.
struct OpenBoundaries end
# Interpolated bounce-back using the wall distances. Walls are stationary. Also handles open boundaries.
struct InterpolatedWalls end
# Interpolated bounce-back with openings: links that cross an opening of the shape (`openings` of
# `Simulation`) get the momentum term of a moving wall. Also handles open boundaries.
struct InterpolatedOpenings end

"""
    pull(f, flags, lattice, I)

Gather the distributions entering node `I` from upstream. If the upstream node is solid, use the node's own
distribution in the opposite direction (halfway bounce-back). All walls are taken as stationary.
All reads are unconditional and the selection uses `ifelse` (no branches).
"""
@inline function pull(f, flags, lat::AbstractLattice{D,Q}, I::CartesianIndex{D}) where {D,Q}
    c = velocities(lat)
    sz = size(flags)
    return ntuple(Val(Q)) do q
        @inline
        J = upstream(I, c[q], sz)
        @inbounds ifelse(flags[J] != SOLID, f[J, q], f[I, opposite(q)])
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

@inline pull(::StaticWalls, f, flags, u, lat, I) = pull(f, flags, lat, I)
@inline pull(::MovingWalls, f, flags, u, lat, I) = pull(f, flags, u, lat, I)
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

# Kinds of the links in `LinkOpenings`
const WALL_LINK = 0x00       # a wall (or not a link into a solid node)
const VELOCITY_LINK = 0x01   # crosses a velocity opening. The value is `6 w_q (c_q · u)`
const PRESSURE_LINK = 0x02   # crosses a pressure opening. The value is the density deviation `ρ - 1`

"""
    LinkOpenings(value, kind)

The openings of a simulation (`openings` of `Simulation`), per link. `kind[I, q]` tells whether the link
from node `I` to its upstream node in direction `q` crosses an opening (`VELOCITY_LINK`,
`PRESSURE_LINK`) or not (`WALL_LINK`), and `value[I, q]` holds the value given there. Both arrays have the
shape of the wall distances `qw`.
"""
const _PRESSURE_SCHEME = Ref(0)  # EXPLORATION switch (host side), read when a simulation is built
struct LinkOpenings{P,A,K,N}
    value::A
    kind::K
    normal::N
end
## `P`: whether there are pressure links (the velocity of the node is computed only then; a type parameter,
## so that simulations with velocity openings only do not carry that code)
LinkOpenings{P}(value::A, kind::K, normal::N) where {P,A,K,N} = LinkOpenings{P,A,K,N}(value, kind, normal)
LinkOpenings(value, kind, normal) = LinkOpenings{any(==(PRESSURE_LINK), kind) ? 10 + _PRESSURE_SCHEME[] : false}(value, kind, normal)
Adapt.adapt_structure(to, o::LinkOpenings{P}) where {P} =
    LinkOpenings{P}(Adapt.adapt(to, o.value), Adapt.adapt(to, o.kind), Adapt.adapt(to, o.normal))

"""
    pull_openings(f, flags, qw, openings, lattice, F, I)

Gather the distributions entering node `I`, with interpolated bounce-back at walls and at openings
(`openings` is a [`LinkOpenings`](@ref)). Let `q` be the incoming direction of a link into a solid node,
`o` its opposite, `d = qw[I, q]` the wall distance and `K = I + c_q` the neighbour on the side away from
the wall. With the post-collision distributions `f`,

- `d < 1/2`: `s (2d f[I, o] + (1 - 2d) f[K, o]) + B` (`s f[I, o] + B` if `K` is solid)
- `d ≥ 1/2`: `(s f[I, o] + (2d - 1) f[I, q] + B) / 2d`

Walls have `s = 1` and `B = 0` (as [`pull_interpolated`](@ref)). Velocity openings have `s = 1` and the
momentum term of a moving wall, `B = 6 w_q (c_q · u)` (linear interpolated bounce-back of a moving wall:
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
@inline function pull_openings(f::AbstractArray{T}, flags, qw, ops::LinkOpenings{P}, lat::AbstractLattice{D,Q},
                               op, F, I::CartesianIndex{D}) where {T,D,Q,P}
    c = velocities(lat)
    w = weights(lat, T)
    sz = size(flags)
    ## The velocity of the node (at the time of `f`), for the anti-bounce-back of pressure openings
    pressure = P !== false && tuplesum(ntuple(@inline(q -> Int(@inbounds(ops.kind[I, q]) == PRESSURE_LINK)), Val(Q))) > 0
    uI = if pressure
        moments(ntuple(@inline(q -> @inbounds(f[I, q])), Val(Q)), lat, -node_force(F, I))[2]
    else
        zero(SVector{D,T})
    end
    ωp = pressure ? T(shear_relaxation(local_collision(op, I))) : one(T)
    ## EXPLORATION (scripts/50_pressure_openings.jl): the variant of the pressure links, `P - 10`
    ##  0 anti-bounce-back (ABB) with Bouzidi interpolation (Dubois-Lallemand-Tekitek eq. (26))
    ##  1 ABB + post-collision correction 2(1 - dω)n⁺ (d < 1/2), 2(1 - (1-d)ω)n⁺ (d ≥ 1/2, inside /2d),
    ##    n⁺ from the post-collision stress of I divided by (1 - ω)
    ##  2 ABB + the same correction with n⁺ = -τ ∂e⁻, ∂e⁻ from e⁻(I + c_q) - e⁻(I) (no division by 1 - ω)
    ##  3 as 2, only on links with d < 1/2;  4 as 2, only on links with d ≥ 1/2
    ##  5 ABB + correction exact to the second gradient: ∂e⁻ at the wall and ∂²e⁻ from I, I + c_q, I + 2c_q
    ##  6 mixed: pressure (0) for the normal part, bounce-back of a wall at rest for the tangential part
    ##  7 mixed: as 6 with the wall moving at the normal velocity (u_I·n)n
    ##  8 non-equilibrium extrapolation per link: e(ρ_w, u_I) + f*(I) - e(ρ_I, u_I)
    ##  9 mixed as 7, with the pressure part of 2
    ## 10 mixed as 7, with the pressure part of 1;  11 as 10 with the modified bounce-back (MBB) of GVD-b
    scheme = P === false ? 0 : P - 10
    Πs = if pressure && (scheme == 1 || scheme >= 10)
        fI = ntuple(@inline(q -> @inbounds(f[I, q])), Val(Q))
        δρI, _ = moments(fI, lat, -node_force(F, I))
        feq = equilibrium(δρI, uI, lat)
        ntuple(@inline(a -> tuplesum(ntuple(@inline(q -> ((fI[q] - feq[q]) * c[q][a]) * SVector{D,T}(c[q])), Val(Q)))), Val(D))
    else
        ntuple(_ -> zero(SVector{D,T}), Val(D))
    end
    fl = ntuple(Val(Q)) do q
        @inline
        J = upstream(I, c[q], sz)
        @inbounds if flags[J] != SOLID
            f[J, q]
        else
            o = opposite(q)
            d = qw[I, q]
            k = ops.kind[I, q]
            b = ops.value[I, q]
            ispressure = P !== false && k == PRESSURE_LINK
            s = ifelse(ispressure, -one(T), one(T))
            B = if ispressure
                corr = zero(T)
                if scheme == 1 || scheme >= 10
                    np = stress_projection(Πs, lat, q) / (1 - ωp)
                    corr = d < T(0.5) ? 2 * (1 - d * ωp) * np : 2 * (1 - (1 - d) * ωp) * np
                elseif 2 <= scheme <= 5 || scheme == 9
                    τ = 1 / ωp
                    N1 = upstream(I, -c[q], sz)
                    active = scheme == 3 ? d < T(0.5) : scheme == 4 ? d >= T(0.5) : true
                    if flags[N1] != SOLID && active
                        e0 = (f[I, q] - f[I, o]) / 2
                        e1 = (f[N1, q] - f[N1, o]) / 2
                        g = e1 - e0
                        g2 = zero(T)
                        N2 = upstream(N1, -c[q], sz)
                        if scheme == 5 && flags[N2] != SOLID
                            e2 = (f[N2, q] - f[N2, o]) / 2
                            g2 = e2 - 2 * e1 + e0
                            g = g - (d + T(0.5)) * g2
                        end
                        corr = d < T(0.5) ? -2 * (τ - d) * g + d * (2d - 1) * g2 :
                               -2 * (τ - (1 - d)) * g + d * (1 - 2d) * g2
                    end
                end
                cu = sdot(c[q], uI)
                2 * w[q] * (b + (1 + b) * (9 * cu * cu / 2 - 3 * sdot(uI, uI) / 2)) + corr
            else
                ifelse(k == VELOCITY_LINK, b, zero(T))
            end
            if d < T(0.5)
                K = upstream(I, -c[q], sz)
                s * (flags[K] != SOLID ? 2d * f[I, o] + (1 - 2d) * f[K, o] : f[I, o]) + B
            else
                (s * f[I, o] + (2d - 1) * f[I, q] + B) / (2d)
            end
        end
    end
    if pressure && scheme == 8
        ## link-wise non-equilibrium extrapolation (Guo): e(ρ_w, u_I) + f*(I) - e(ρ_I, u_I)
        δρI = tuplesum(ntuple(@inline(q -> @inbounds(f[I, q])), Val(Q)))
        return _nee_pulls(f, ops, lat, uI, δρI, fl, I)
    end
    (pressure && (6 <= scheme <= 7 || scheme >= 9)) || return fl
    ## mixed scheme (pressure + tangential velocity; Ginzburg, Verhaeghe & d'Humieres 2008b, sec. 2.6)
    n = node_velocity(ops.normal, I, T)
    Mu0 = _normal_velocity_pulls(f, flags, qw, ops.kind, lat, scheme == 6 ? zero(SVector{D,T}) : sdot(uI, n) * n, fl, I)
    ## modified bounce-back (GVD-b eq. (3.4)): add -p_q = ω n⁺_q (divided by 2d as the other terms for d ≥ 1/2)
    Mu = scheme == 11 ? ntuple(@inline(q -> @inbounds(ops.kind[I, q]) == PRESSURE_LINK ?
                                Mu0[q] + ωp * stress_projection(Πs, lat, q) / (1 - ωp) /
                                         ifelse(qw[I, q] < T(0.5), one(T), 2 * qw[I, q]) : Mu0[q]), Val(Q)) : Mu0
    return _mixed_combination(fl, Mu, ops.kind, n, lat, I)
end

@inline function _nee_pulls(f::AbstractArray{T}, ops, lat::AbstractLattice{D,Q}, uI::SVector{D,T}, δρI::T,
                            fl::NTuple{Q,T}, I::CartesianIndex{D}) where {T,D,Q}
    return ntuple(Val(Q)) do q
        @inline
        @inbounds if ops.kind[I, q] == PRESSURE_LINK
            f[I, q] + equilibrium(ops.value[I, q], uI, lat, q) - equilibrium(δρI, uI, lat, q)
        else
            fl[q]
        end
    end
end

@inline function _normal_velocity_pulls(f::AbstractArray{T}, flags, qw, kind, lat::AbstractLattice{D,Q},
                                        unw::SVector{D,T}, fl::NTuple{Q,T}, I::CartesianIndex{D}) where {T,D,Q}
    c = velocities(lat)
    w = weights(lat, T)
    sz = size(flags)
    return ntuple(Val(Q)) do q
        @inline
        @inbounds if kind[I, q] == PRESSURE_LINK
            o = opposite(q)
            d = qw[I, q]
            B = 6 * w[q] * sdot(c[q], unw)
            if d < T(0.5)
                K = upstream(I, -c[q], sz)
                (flags[K] != SOLID ? 2d * f[I, o] + (1 - 2d) * f[K, o] : f[I, o]) + B
            else
                (f[I, o] + (2d - 1) * f[I, q] + B) / (2d)
            end
        else
            fl[q]
        end
    end
end

@inline function _tangent_solve(Mp::NTuple{Q,T}, Mu::NTuple{Q,T}, kind, n::SVector{2,T}, b::SVector{2,T},
                                lat::AbstractLattice{2,Q}, I) where {Q,T}
    c = velocities(lat)
    t = SVector{2,T}(-n[2], n[1])
    a = tuplesum(ntuple(@inline(q -> ifelse(@inbounds(kind[I, q]) == PRESSURE_LINK, sdot(SVector{2,T}(c[q]), t)^2, zero(T))), Val(Q)))
    return a > T(1e-6) ? (sdot(b, t) / a) * t : zero(SVector{2,T})
end

@inline function _tangent_solve(Mp::NTuple{Q,T}, Mu::NTuple{Q,T}, kind, n::SVector{3,T}, b::SVector{3,T},
                                lat::AbstractLattice{3,Q}, I) where {Q,T}
    c = velocities(lat)
    e = abs(n[1]) < T(0.9) ? SVector{3,T}(1, 0, 0) : SVector{3,T}(0, 1, 0)
    t1 = e - sdot(e, n) * n
    t1 = t1 / sqrt(sdot(t1, t1))
    t2 = SVector{3,T}(n[2] * t1[3] - n[3] * t1[2], n[3] * t1[1] - n[1] * t1[3], n[1] * t1[2] - n[2] * t1[1])
    ispl(q) = @inbounds(kind[I, q]) == PRESSURE_LINK
    a11 = tuplesum(ntuple(@inline(q -> ifelse(ispl(q), sdot(SVector{3,T}(c[q]), t1)^2, zero(T))), Val(Q)))
    a22 = tuplesum(ntuple(@inline(q -> ifelse(ispl(q), sdot(SVector{3,T}(c[q]), t2)^2, zero(T))), Val(Q)))
    a12 = tuplesum(ntuple(@inline(q -> ifelse(ispl(q), sdot(SVector{3,T}(c[q]), t1) * sdot(SVector{3,T}(c[q]), t2), zero(T))), Val(Q)))
    b1, b2 = sdot(b, t1), sdot(b, t2)
    tr = a11 + a22
    det = a11 * a22 - a12 * a12
    return if det > T(1e-6) * tr * tr
        ((a22 * b1 - a12 * b2) / det) * t1 + ((a11 * b2 - a12 * b1) / det) * t2
    elseif tr > T(1e-6)
        (b1 * t1 + b2 * t2) / tr
    else
        zero(SVector{3,T})
    end
end

## the tangential part of the vectors `c_q`, and a solve in the tangent plane
@inline function _mixed_combination(Mp::NTuple{Q,T}, Mu::NTuple{Q,T}, kind, n::SVector{D,T},
                                    lat::AbstractLattice{D,Q}, I) where {Q,T,D}
    c = velocities(lat)
    ispl(q) = @inbounds(kind[I, q]) == PRESSURE_LINK
    tang(q) = SVector{D,T}(c[q]) - sdot(SVector{D,T}(c[q]), n) * n
    b = tuplesum(ntuple(@inline(q -> ifelse(ispl(q), (Mu[q] - Mp[q]) * tang(q), zero(SVector{D,T}))), Val(Q)))
    λ = _tangent_solve(Mp, Mu, kind, n, b, lat, I)
    return ntuple(@inline(q -> ifelse(ispl(q), Mp[q] + sdot(tang(q), λ), Mp[q])), Val(Q))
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
The body force `F` is not included.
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

# Component of each lattice velocity along the normal (lattice velocity number `k`). The set of lattice
# velocities is taken through the argument type so that static analysis (JET), which analyses the lattice
# as an abstract type, does not suspect dot products between velocities of different lattices.
@inline normal_components(c::Tuple, k::Int) = map(@inline(cq -> sdot(cq, @inbounds(c[k]))), c)

# Decide the distributions and macroscopic fields passed to the collision, according to the node kind.
@inline function node_state(fl::NTuple{Q,T}, t::UInt8, ρ, u::AbstractArray{T}, lat::AbstractLattice{D,Q}, F,
                            I::CartesianIndex{D}) where {D,Q,T}
    if t == FLUID
        δρ, v = moments(fl, lat, F)
        return fl, δρ, v
    else
        return open_boundary(fl, t, node_velocity(u, I, T), @inbounds(ρ[I]) - 1, lat)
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
                                 ::StaticWalls, I::CartesianIndex{D}) where {D,Q}
    fl = pull(f, flags, lat, I)
    FI = node_force(F, I)
    δρ, v = moments(fl, lat, FI)
    fo = collide(local_collision(op, I), fl, δρ, v, lat, FI)
    fluid = @inbounds(flags[I]) == FLUID
    store!(fnew, I, ntuple(@inline(q -> ifelse(fluid, fo[q], zero(fo[q]))), Val(Q)))
    return nothing
end

@inline function stream_collide!(fnew, f, flags, ρ, u, lat::AbstractLattice{D,Q}, op, F,
                                 ::MovingWalls, I::CartesianIndex{D}) where {D,Q}
    if @inbounds(flags[I]) == FLUID
        fl = pull(f, flags, u, lat, I)
        FI = node_force(F, I)
        δρ, v = moments(fl, lat, FI)
        store!(fnew, I, collide(local_collision(op, I), fl, δρ, v, lat, FI))
    end
    return nothing
end

@inline function stream_collide!(fnew, f, flags, ρ, u, lat::AbstractLattice{D,Q}, op, F,
                                 ::OpenBoundaries, I::CartesianIndex{D}) where {D,Q}
    t = @inbounds flags[I]
    if t != SOLID
        FI = node_force(F, I)
        fl, δρ, v = node_state(pull(f, flags, u, lat, I), t, ρ, u, lat, FI, I)
        store!(fnew, I, collide(local_collision(op, I), fl, δρ, v, lat, FI))
    end
    return nothing
end

# One step with interpolated bounce-back. Only non-solid nodes are updated.
@inline function stream_collide_interpolated!(fnew, f, flags, ρ, u, qw, lat::AbstractLattice{D,Q},
                                              op, F, I::CartesianIndex{D}) where {D,Q}
    t = @inbounds flags[I]
    if t != SOLID
        FI = node_force(F, I)
        fl, δρ, v = node_state(pull_interpolated(f, flags, qw, lat, I), t, ρ, u, lat, FI, I)
        store!(fnew, I, collide(local_collision(op, I), fl, δρ, v, lat, FI))
    end
    return nothing
end

# One step with interpolated bounce-back and openings. Only non-solid nodes are updated.
@inline function stream_collide_openings!(fnew, f, flags, ρ, u, qw, ops, lat::AbstractLattice{D,Q},
                                          op, F, I::CartesianIndex{D}) where {D,Q}
    t = @inbounds flags[I]
    if t != SOLID
        FI = node_force(F, I)
        fl, δρ, v = node_state(pull_openings(f, flags, qw, ops, lat, op, F, I), t, ρ, u, lat, FI, I)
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
                                                                     lat, op, F)
    I = @index(Global, Cartesian)
    stream_collide_interpolated!(fnew, f, flags, ρ, u, qw, lat, op, F, I)
end

@kernel inbounds = true function stream_collide_openings_kernel!(fnew, @Const(f), @Const(flags),
                                                                 @Const(ρ), @Const(u), @Const(qw),
                                                                 ops, lat, op, F)
    I = @index(Global, Cartesian)
    stream_collide_openings!(fnew, f, flags, ρ, u, qw, ops, lat, op, F, I)
end
