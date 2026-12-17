# Esoteric pull: streaming with a single distribution array, updated in place.
# The scheme of M. Lehmann, "Esoteric Pull and Esoteric Push: Two Simple In-Place Streaming Schemes for
# the Lattice Boltzmann Method on GPUs", Computation 10, 92 (2022), implemented from the description in
# the paper.
#
# The velocities are ordered in opposite pairs `(i, i+1)` (`i` even, `c_{i+1} = -c_i`). Consider node `x`
# and its "positive neighbour" `p = x + c_i`. In one step, node `x` touches only these two locations per
# pair:
#
#   even step: read  `f_i ← A[x, i]`,   `f_{i+1} ← A[p, i+1]`
#              write `A[x, i] ← f*_{i+1}`, `A[p, i+1] ← f*_i`
#   odd step:  read  `f_i ← A[x, i+1]`, `f_{i+1} ← A[p, i]`
#              write `A[x, i+1] ← f*_{i+1}`, `A[p, i] ← f*_i`
#
# (`f` is the incoming distribution, `f*` the post-collision distribution.) A node reads and writes the
# same locations, and every location is touched by exactly one node, so the nodes can be processed in any
# order (in parallel). In the next step, each written value sits exactly where the node that needs it
# reads.
#
# Walls (halfway bounce-back): when the upstream node is solid, the incoming distribution is the opposite
# distribution the node itself wrote one step earlier. It is in the other slot of the pair at the same
# node. So it is enough to "swap the slots when the upstream node is solid". The node read from does not
# change.
#
# The parity of the step is passed as the type `Val(P)`, and separate kernels are compiled for even and
# odd steps.

"""
    esoteric_pull(walls, f, flags, u, lattice, I, Val(P))

Gather the distributions entering node `I`. `P` tells whether the step is odd.
"""
@inline function esoteric_pull(::StaticWalls, f, flags, u, lat::AbstractLattice{D,Q},
                               I::CartesianIndex{D}, ::Val{P}) where {D,Q,P}
    c = velocities(lat)
    sz = index_size(flags)
    return ntuple(Val(Q)) do q
        @inline
        if q == 1
            @inbounds f[I, 1]
        else
            ## Even q is read from the node itself, odd q from the positive neighbour (upstream of q).
            ## In both cases, swap the slots if the upstream node `J` is solid. Read only the one chosen
            ## location: if upstream is fluid, the other slot is written by the neighbour in this step, so
            ## do not touch it
            J = upstream(I, c[q], sz)
            K = iseven(q) ? I : J
            r = iseven(q) ? q + 1 : q - 1
            swap = P ⊻ (@inbounds(flags[J]) == SOLID)
            @inbounds f[K, ifelse(swap, r, q)]
        end
    end
end

@inline esoteric_pull(::Union{MovingWalls,OpenBoundaries}, f, flags, u, lat, I, par::Val) =
    wall_correction(esoteric_pull(StaticWalls(), f, flags, u, lat, I, par), flags, u, lat, I)

"""
    esoteric_own(f, flags, lattice, I, Val(P))

Gather the post-collision distributions of node `I` itself from the previous step. `P` tells whether the
next step is odd. The locations read here are overwritten by neighbouring nodes during a step, so this can
only be used between steps.
"""
@inline function esoteric_own(f, flags, lat::AbstractLattice{D,Q}, I::CartesianIndex{D},
                              ::Val{P}) where {D,Q,P}
    c = velocities(lat)
    sz = index_size(flags)
    return ntuple(Val(Q)) do q
        @inline
        if q == 1
            @inbounds f[I, 1]
        elseif iseven(q)
            ## The distribution of the positive direction is stored at the positive neighbour
            @inbounds f[upstream(I, c[q+1], sz), P ? q + 1 : q]
        else
            @inbounds f[I, P ? q - 1 : q]
        end
    end
end

# Write the post-collision distributions `fo`. In directions whose upstream node is fluid, this is the same
# location that was read. In directions whose upstream node is solid, it is the other slot of the pair from
# the one read (the swapped slot the node wrote one step earlier); both slots lie between this node and the
# solid node, and solid nodes do not write, so they do not overlap with any other node.
#
# If `active` is false (a solid node), all writes are directed to the rest-direction slot `(I, 1)` of that
# node. No other node reads or writes there, so this has the same effect as "not writing", without a
# branch.
@inline function esoteric_store!(f, flags, lat::AbstractLattice{D,Q}, I::CartesianIndex{D},
                                 fo::NTuple{Q}, ::Val{P}, active::Bool) where {D,Q,P}
    c = velocities(lat)
    sz = index_size(flags)
    ntuple(Val(Q)) do q
        @inline
        if q == 1
            @inbounds f[I, 1] = fo[1]
        elseif iseven(q)
            @inbounds f[I, ifelse(active, P ? q + 1 : q, 1)] = fo[q+1]
        else
            J = upstream(I, c[q], sz)
            K = CartesianIndex(ntuple(@inline(d -> ifelse(active, J[d], I[d])), Val(D)))
            @inbounds f[K, ifelse(active, P ? q - 1 : q, 1)] = fo[q-1]
        end
        nothing
    end
    return nothing
end

"""
    esoteric_step!(f, flags, ρ, u, lattice, op, F, walls, I, Val(P))

One step at node `I`, updating `f` in place.

The slots of a solid node are used by the neighbouring fluid nodes to store their bounce-back values, so a
solid node must not write there. With `StaticWalls`, every node is computed unconditionally (for the same
reason as in kernels.jl), and only the writes of solid nodes are redirected to their own private slot. The
locations a solid node reads are limited to ones that no other node writes in this step (test/runtests.jl
checks this by recording the reads and writes of every node).
"""
@inline function esoteric_step!(f, flags, ρ, u, lat::AbstractLattice{D,Q}, op, F,
                                walls::StaticWalls, I::CartesianIndex{D}, par::Val) where {D,Q}
    fl = esoteric_pull(walls, f, flags, u, lat, I, par)
    FI = node_force(F, I)
    δρ, v = moments(fl, lat, FI)
    fo = collide(local_collision(op, I), fl, δρ, v, lat, FI)
    esoteric_store!(f, flags, lat, I, fo, par, @inbounds(flags[I]) == FLUID)
    return nothing
end

@inline function esoteric_step!(f, flags, ρ, u, lat::AbstractLattice{D,Q}, op, F,
                                walls::MovingWalls, I::CartesianIndex{D}, par::Val) where {D,Q}
    if @inbounds(flags[I]) == FLUID
        fl = esoteric_pull(walls, f, flags, u, lat, I, par)
        FI = node_force(F, I)
        δρ, v = moments(fl, lat, FI)
        esoteric_store!(f, flags, lat, I, collide(local_collision(op, I), fl, δρ, v, lat, FI), par, true)
    end
    return nothing
end

@inline function esoteric_step!(f, flags, ρ, u, lat::AbstractLattice{D,Q}, op, F,
                                walls::OpenBoundaries, I::CartesianIndex{D}, par::Val) where {D,Q}
    t = @inbounds flags[I]
    if t != SOLID
        FI = node_force(F, I)
        fl, δρ, v = node_state(esoteric_pull(walls, f, flags, u, lat, I, par), t, ρ, u, lat, FI, I)
        esoteric_store!(f, flags, lat, I, collide(local_collision(op, I), fl, δρ, v, lat, FI), par, true)
    end
    return nothing
end

@inline function esoteric_macroscopic!(ρ, u, f, flags, lat, F, I, par::Val)
    t = @inbounds flags[I]
    if t != SOLID
        fl = esoteric_own(f, flags, lat, I, par)
        write_macroscopic!(ρ, u, t, I, moments(fl, lat, -node_force(F, I))...)
    end
    return nothing
end

@kernel inbounds = true function esoteric_step_kernel!(f, @Const(flags), @Const(ρ), @Const(u), lat,
                                                       op, F, walls, par)
    I = @index(Global, Cartesian)
    esoteric_step!(f, flags, ρ, u, lat, op, F, walls, I, par)
end

@kernel inbounds = true function esoteric_macroscopic_kernel!(ρ, u, @Const(f), @Const(flags), lat, F,
                                                              par)
    I = @index(Global, Cartesian)
    esoteric_macroscopic!(ρ, u, f, flags, lat, F, I, par)
end

# Rearrange the post-collision distributions per node (in the same order as the two-grid pull array) into
# the layout before an even step.
function esoteric_layout(fh::Array{T}, lat::AbstractLattice{D,Q}) where {T,D,Q}
    c = velocities(lat)
    sz = size(fh)[1:D]
    A = similar(fh)
    for I in CartesianIndices(sz), q in 1:Q
        K = q > 1 && iseven(q) ? upstream(I, c[q+1], sz) : I
        A[K, q] = fh[I, q]
    end
    return A
end
