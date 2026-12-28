# Conduction in solids (conjugate heat transfer, issue #192): a `ScalarField` with a heat capacity per node.
#
# With `capacity` or `conducting` the field solves, on the fluid and on the conducting solid nodes together,
#
#     ∂(C φ)/∂t + ∇·(C φ u) = ∇·(κ ∇φ) + S
#
# with a heat capacity `C` and a conductivity `κ` per node, both relative to the heat capacity of the fluid (`C = 1` in
# the fluid, where `κ` is the diffusivity). With the constant reference capacity `C₀`, the scheme is
#
#     C φ = Σ_q g_q,    g_q^eq = w_q (C₀ φ + C φ c_q·u / c_s²)  (q ≠ rest),    g_rest^eq = C φ - (1 - w_rest) C₀ φ,
#     κ = C₀ c_s² (τ - 1/2)
#
# (Korba & Li 2019, "Group 3"; arXiv:2410.23802, Eqs. 19 and 22). The populations that move carry `C₀ φ`, the same
# multiple of `φ` on both sides of an interface, so `φ` and the heat flux are continuous there without any treatment of
# the links; the rest population holds the difference of the heat capacities. The interface lies halfway between
# the nodes. With `C = C₀ = 1` it is the scheme of scalar.jl.
#
# - Stability: `C₀ ≤ C / (1 - w_rest)` on every node (1.5 C for D2Q5, 1.33 C for D3Q7), found from the eigenvalues of
#   the scheme on a uniform medium in scripts/86_conjugate_heat_prototype.jl. `C₀ = min(C)` keeps it everywhere.
# - Flow: `Σ_q c_q c_q g_q^eq` lacks `C φ u u`, so the diffusivity along the flow is `κ/C (1 - C u² / (C₀ c_s²))`. In the fluid
#   (`C = 1`) `u²` must stay well below `C₀ c_s²`; beyond it the diffusivity is negative and the scheme unstable. For a solid of a
#   very small heat capacity next to a fluid that is a real limit (`_warn_small_capacity`).
# - Walls and open nodes: only the `C₀ φ` of the moving populations enters, so the conditions of scalar.jl hold with the
#   fixed values times `C₀` (`_boundary_nodes`). Fluxes are amounts of heat and stay as they are.
# - Source: the term of scalar.jl (`scalar_source_term`), with `C φ = Σ g + S/2`. It does not contain `C`. In a steady
#   state the second moment of the moving populations is `C₀ c_s² φ` plus terms made of `S` and of the flux, and the
#   capacity of a solid at rest drops out: the steady solution does not depend on it, to rounding (test/conjugate_heat.jl).
#   If a small `C` changes `C₀` too, that holds at a fixed `Λ` only: all relaxation times change, and with BGK the errors that
#   depend on them (walls, sources). A source shaped like the equilibrium would bring `C₀ / C` back in.
# - The rest population changes by what the others gained or lost and by the source, so rounded weights cannot make
#   heat appear or vanish.
# - Below double precision the rest population of a node with a large `C` is so large that the heat a step brings in falls below its
#   last digit: a metal in air (`C` = 3000) heated up at half its rate and stopped there (scripts/87_conjugate_heat.jl). So
#   what the rounding of each addition takes away is kept per node (`low`) and given back in the next step. The rest
#   population does not move, so this too stays within the node.
# - Conducting solid nodes are at rest whatever the velocity array of the flow holds there.
#
# The kernel stays local to the node and reads one more array (`C`) than the one with a diffusivity per node.

# TRT by default where solids conduct: around a cylinder of 1000 times the conductivity of the fluid the error of BGK is
# 2.5 to 5 times larger (scripts/87_conjugate_heat.jl)
_default_magic(capacity, conducting) = capacity === nothing && conducting === nothing ? nothing : 1 / 4

_reference_capacity(::Nothing) = 1.0
_reference_capacity(c::NodeCapacity) = Float64(c.reference)

# The solid flags of the `Simulation` a field belongs to
_flow_flags(field::ScalarField) = field.capacity === nothing ? field.flags : field.capacity.flow_flags

# For code that does not know of a heat capacity per node
_check_no_capacity(field::ScalarField, what) = field.capacity === nothing || throw(ArgumentError(
    "$what does not support a ScalarField with conducting solids or a heat capacity per node (conducting, capacity)"))

# ---- setup on the host ----

# The heat capacity on the host and the flags of the field: `(nothing, flags)` without `capacity` and `conducting`
function _host_capacity(::Type{T}, capacity, conducting, flags::Array{UInt8}, shape = nothing) where {T}
    capacity === nothing && conducting === nothing && return nothing, flags
    C, own = _capacity_nodes(T, capacity, conducting, flags, shape)
    found, smallest, fluid = _capacity_summary(C, own)
    return _node_capacity(C, conducting !== nothing, found, smallest, fluid), own
end

# The part that looks at each node on its own: the heat capacity and the flags of the field. `label(I)` is the index of
# node `I` for the messages (the global one on the local window of a distributed run)
function _capacity_nodes(::Type{T}, capacity, conducting, flags::Array{UInt8}, shape, label = Tuple) where {T}
    shape === nothing || throw(ArgumentError(
        "interpolated walls of a ScalarField (shape) cannot be combined with conducting solids or a heat capacity per " *
        "node (conducting, capacity); without shape its walls and the surface of the solids lie halfway between the nodes"))
    sz = size(flags)
    for (name, x) in (("capacity", capacity), ("conducting", conducting))
        x === nothing || (x isa AbstractArray ? size(x) == sz : applicable(x, Tuple(first(CartesianIndices(sz)))...)) ||
            throw(ArgumentError("$name must be an array of the size $sz of the lattice or a function of the indices, got " *
                                (x isa AbstractArray ? "an array of the size $(size(x))" : repr(x))))
    end
    own = map(t -> t == SOLID ? SOLID : FLUID, flags)
    if conducting !== nothing
        sel = conducting isa AbstractArray ? Array(conducting) : conducting
        for I in findall(==(SOLID), flags)
            v = _at(sel, I)
            v === nothing || v isa Bool || throw(ArgumentError(
                "conducting must give true, false or nothing: got $v at node $(label(I))"))
            v === true && (own[I] = CONDUCTING)
        end
    end
    C = ones(T, sz)
    if capacity !== nothing
        c = capacity isa AbstractArray ? Array(capacity) : capacity
        for I in CartesianIndices(sz)
            own[I] == SOLID && continue
            v = _at(c, I)
            v isa Real && isfinite(T(v)) && T(v) > 0 && isfinite(1 / T(v)) || throw(ArgumentError(
                "the heat capacity must be a positive number, finite in precision $T, on every node where the scalar is " *
                "solved: got $v at node $(label(I))"))
            C[I] = T(v)
        end
    end
    return C, own
end

# What the whole lattice decides (a distributed run reduces it over the ranks): whether any node conducts, the smallest
# heat capacity where the scalar is solved (`Inf` if it is solved nowhere) and the largest one of the fluid (0 without fluid)
_capacity_summary(C::Array{T}, own::Array{UInt8}) where {T} =
    any(==(CONDUCTING), own), minimum(C[own.!=SOLID]; init = T(Inf)), maximum(C[own.==FLUID]; init = zero(T))

function _node_capacity(C::Array{T}, conducting::Bool, found::Bool, smallest::T, fluid::T; warn::Bool = true) where {T}
    conducting && !found && throw(ArgumentError(
        "conducting selects no solid node (it applies to the solid nodes of the flow)"))
    isfinite(smallest) || throw(ArgumentError("the lattice has no node where the scalar is solved"))
    warn && _warn_small_capacity(smallest, fluid)
    none = zeros(T, map(zero, size(C)))
    return NodeCapacity(C, smallest, nothing, conducting, none, none)
end

# In a fluid of capacity `C` the relative error of the diffusivity along the flow is `C u² / (C₀ c_s²)`: 30 % at `u = 0.1` where
# `C₀ = C / 10`
function _warn_small_capacity(smallest, fluid)
    iszero(fluid) && return nothing
    ratio = smallest / fluid
    ratio < 0.1 && @warn "the smallest heat capacity is $(round(Float64(ratio); sigdigits = 2)) times that of the fluid: the " *
        "error of the diffusivity along the flow grows by its inverse, and the scalar is unstable where the velocity exceeds " *
        "c_s √$(round(Float64(ratio); sigdigits = 2)). For a steady state give the solid a heat capacity of about that of the fluid"
    return nothing
end

# In arrays of the type of `φ`
_capacity_to_device(φ::AbstractArray, ::Nothing, flow_flags) = nothing
function _capacity_to_device(φ::AbstractArray{T}, c::NodeCapacity, flow_flags) where {T}
    C = copyto!(similar(φ), c.C)
    none = similar(φ, map(zero, size(φ)))
    low = T === Float64 ? none : fill!(similar(φ), zero(T))
    return NodeCapacity(C, c.reference, flow_flags, c.conducting, low, none)
end

# The edges of the lattice are periodic for the solids too. Where the fluid is cut open along an axis (an inlet and an
# outlet), a solid that conducts from the last plane into the first one is most likely a mistake
function _warn_conducting_edges(flags::Array{UInt8,D}, spec::ScalarBoundarySpec{D}, c) where {D}
    any(==(CONDUCTING), flags) || return nothing
    for d in 1:D
        n = size(flags, d)
        _open_end(spec, c, d, n, CartesianIndices(flags)) && _conducting_ends(flags, d, 1, n) && _conducting_edges_warning(d)
    end
    return nothing
end
# Whether the fluid is cut open on an end plane of axis `d` (`n` nodes) by one of the nodes `nodes`
_open_end(spec::ScalarBoundarySpec, c, d::Int, n::Int, nodes, label = Tuple) =
    any(I -> spec.normal[I] != 0 && c[spec.normal[I]][d] != 0 && label(I)[d] in (1, n), nodes)
# Whether a conducting node of the plane `a` lies across the periodic edge from one of the plane `b`
_conducting_ends(flags, d::Int, a::Int, b::Int) =
    any((selectdim(flags, d, a) .== CONDUCTING) .& (selectdim(flags, d, b) .== CONDUCTING))
_conducting_edges_warning(d::Int) =
    @warn "conducting solid nodes on both end planes of axis $d, where the fluid is cut open (inflow, outflow): the edges " *
          "are periodic, so heat is conducted from one end to the other. Leave the solid nodes of the end planes out " *
          "of the conducting solids (they are insulated walls then)"

# The initial distributions, as in scalar.jl. The nonequilibrium part carries the heat flux, for which the
# difference of `φ` between two nodes is taken over the resistance between them: next to a good conductor
# `κ ∇φ` with a central difference of `φ` would be a flux that is wrong by the ratio of the conductivities, and
# the large relaxation time of the conductor would keep it for many steps. Only the nodes `owned` are filled: on the halo of a
# distributed run the neighbours are wrong ones, whose difference could even overflow
function _scalar_distribution(::Type{T}, lattice::AbstractLattice{D,Q}, flags::Array{UInt8,D}, u::Array{T}, initial,
                              reference, relaxation::NodeDiffusivity, nonequilibrium::Bool, src, advect_deviation::Bool,
                              cap::NodeCapacity, owned::CartesianIndices{D} = CartesianIndices(flags)) where {T,D,Q}
    φ, shift = _initial_deviation(T, flags, initial, reference, advect_deviation)
    sz = size(flags)
    c, w, k = velocities(lattice), weights(lattice, Float64), inv_cs2(lattice, Float64)
    C₀ = Float64(cap.reference)
    κ(I) = Float64(relaxation.κ[I])
    flux(I, J) = (φ[J] - φ[I]) / (1 / 2κ(I) + 1 / 2κ(J))
    g = zeros(T, sz..., Q)
    for I in owned
        flags[I] == SOLID && continue
        C = Float64(cap.C[I])
        v = SVector{D,Float64}(ntuple(d -> flags[I] == CONDUCTING ? 0.0 : Float64(u[I, d]), Val(D)))
        ∇φ = SVector{D,Float64}(ntuple(Val(D)) do a
            e = SVector{D,Int}(ntuple(d -> Int(d == a), Val(D)))
            Ip, Im = upstream(I, -e, sz), upstream(I, e, sz)
            nonequilibrium && flags[Ip] != SOLID && flags[Im] != SOLID ? (flux(I, Ip) - flux(I, Im)) / 2κ(I) : 0.0
        end)
        S = _host_source_at(src, I)
        τ = κ(I) / C₀ * k + 0.5
        total = C * φ[I] + S / 2
        for q in 2:Q
            gq = w[q] * (C₀ * φ[I] + C * (φ[I] + shift) * k * sdot(c[q], v) - C₀ * (τ - 1) * sdot(c[q], ∇φ) + S / 2)
            g[I, q] = T(gq)
            total -= gq
        end
        g[I, 1] = T(total)
    end
    all(isfinite, g) || throw(ArgumentError("the initial distributions are not finite in precision $T"))
    return g
end

# ---- operations on a node ----

@inline _source_or_zero(::Nothing, I, ::Type{T}) where {T} = zero(T)
@inline _source_or_zero(src, I, ::Type{T}) where {T} = source_at(src, I)

# The part of the rest population below its last digit (none in double precision)
@inline _low_part(::Nothing, I, ::Type{T}) where {T} = zero(T)
@inline _low_part(low, I, ::Type{T}) where {T} = @inbounds low[I]
@inline _store_low!(::Nothing, I, r) = nothing
@inline _store_low!(low, I, r) = (@inbounds low[I] = r; nothing)

# `a + b` and what the rounding of the sum took away (Knuth's two-sum)
@inline function _two_sum(a::T, b::T) where {T}
    s = a + b
    t = s - a
    return s, (a - (s - t)) + (b - t)
end

"""
    capacity_collide(gl, low, C, C₀, φ₀, S, u, lattice, ωs, ωa)

Collision of the scalar distributions `gl` (minus those of the reference value) on a node of heat capacity `C`, with the
reference capacity `C₀` and the source `S`. `low` belongs to the rest population `gl[1]`. `φ₀` is the value added to `φ - φ₀` in
the advective part. Returns the new distributions and the new `low`; the sum of all grows by `S`.
"""
@inline function capacity_collide(gl::NTuple{Q,T}, low::T, C::T, C₀::T, φ₀::T, S::T, u::SVector{D,T}, lat::AbstractLattice{D,Q},
                                  ωs::T, ωa::T) where {D,Q,T}
    c, w, k = velocities(lat), weights(lat, T), inv_cs2(lat, T)
    streamed = tuplesum(Base.tail(gl))
    δφ = (gl[1] + (streamed + low + S / 2)) / C
    e, a = C₀ * δφ, C * (φ₀ + δφ) * k
    R = scalar_source_term(S, u, lat, ωs, ωa)
    moving = ntuple(Val(Q)) do q
        @inline
        q == 1 && return zero(T)
        qb = opposite(q)
        ns = (gl[q] + gl[qb]) / 2 - w[q] * e
        na = (gl[q] - gl[qb]) / 2 - w[q] * (a * sdot(c[q], u))
        gl[q] - ωs * ns - ωa * na + R[q]
    end
    rest, below = _two_sum(gl[1], (streamed - tuplesum(Base.tail(moving))) + S + low)
    return ntuple(@inline(q -> q == 1 ? rest : moving[q]), Val(Q)), below
end

# The velocity that carries the scalar: zero in a conducting solid, whatever the array holds
@inline function _carrying_velocity(u, conducting::Bool, I::CartesianIndex{D}, ::Type{T}) where {D,T}
    v = node_velocity(u, I, T)
    return SVector{D,T}(ntuple(@inline(d -> ifelse(conducting, zero(T), v[d])), Val(D)))
end

@inline function capacity_stream_collide!(gnew, g, flags, u, lat::AbstractLattice{D,Q}, relaxation, C, low, C₀::T, φ₀::T, bc, src,
                                          I::CartesianIndex{D}) where {D,Q,T}
    ωs, ωa = _node_rates(@inbounds(relaxation.κ[I]) / C₀, relaxation.Λ, lat)
    v = _carrying_velocity(u, @inbounds(flags[I]) == CONDUCTING, I, T)
    gl = scalar_pull(g, flags, bc, lat, I)
    go, below = capacity_collide(gl, _low_part(low, I, T), @inbounds(C[I]), C₀, φ₀, _source_or_zero(src, I, T), v, lat, ωs, ωa)
    store!(gnew, I, _scalar_store(go, flags, bc, lat, I))
    _store_low!(low, I, ifelse(@inbounds(flags[I]) != SOLID, below, zero(T)))
    return nothing
end

# `φ - φ₀` of the post-collision distributions, zero on nodes where the scalar is not solved
@inline function _capacity_deviation(g, flags, C::AbstractArray{T}, low, src, ::AbstractLattice{D,Q}, I) where {T,D,Q}
    gl = ntuple(@inline(q -> @inbounds(g[I, q])), Val(Q))
    δφ = (gl[1] + (tuplesum(Base.tail(gl)) + _low_part(low, I, T) - _source_or_zero(src, I, T) / 2)) / @inbounds(C[I])
    return ifelse(@inbounds(flags[I]) != SOLID, δφ, zero(T))
end

# Add the heat that takes the node to `φ`: `w_q C₀ δφ` to the moving populations, the remainder to the rest population
@inline function capacity_set!(g, flags, φ, φ₀::T, C, low, C₀::T, src, lat::AbstractLattice{D,Q}, I::CartesianIndex{D}) where {D,Q,T}
    @inbounds flags[I] == SOLID && return nothing
    w = weights(lat, T)
    δ = (@inbounds(φ[I]) - φ₀) - _capacity_deviation(g, flags, C, low, src, lat, I)
    Cδ, C₀δ = @inbounds(C[I]) * δ, C₀ * δ
    gl = ntuple(@inline(q -> @inbounds(g[I, q])), Val(Q))
    rest, below = _two_sum(gl[1], Cδ - (1 - w[1]) * C₀δ + _low_part(low, I, T))
    store!(g, I, ntuple(@inline(q -> q == 1 ? rest : gl[q] + w[q] * C₀δ), Val(Q)))
    _store_low!(low, I, below)
    return nothing
end

@kernel inbounds = true function capacity_stream_collide_kernel!(gnew, @Const(g), @Const(flags), @Const(u), lat,
                                                                 @Const(relaxation), @Const(C), low, C₀, φ₀,
                                                                 @Const(bc), @Const(src))
    I = @index(Global, Cartesian)
    capacity_stream_collide!(gnew, g, flags, u, lat, relaxation, C, low, C₀, φ₀, bc, src, I)
end

@kernel inbounds = true function capacity_macroscopic_kernel!(φ, @Const(g), @Const(flags), φ₀, @Const(C), @Const(low),
                                                              @Const(src), lat)
    I = @index(Global, Cartesian)
    φ[I] = φ₀ + _capacity_deviation(g, flags, C, low, src, lat, I)
end

@kernel inbounds = true function capacity_set_kernel!(g, @Const(flags), @Const(φ), φ₀, @Const(C), low, C₀, @Const(src), lat)
    I = @index(Global, Cartesian)
    capacity_set!(g, flags, φ, φ₀, C, low, C₀, src, lat, I)
end

# ---- stepping and setters ----

function _capacity_step!(field::ScalarField, cap::NodeCapacity, u, n::Int)
    kernel! = capacity_stream_collide_kernel!(field.backend)
    for _ in 1:n
        kernel!(field.gtmp, field.g, field.flags, u, field.lattice, field.relaxation, cap.C, _low_array(cap), cap.reference,
                _advection_shift(field), field.boundary, field.source; ndrange = size(field.flags))
        field.g, field.gtmp = field.gtmp, field.g
        field.source_pending = false
    end
    KA.synchronize(field.backend)
    field.nsteps += n
    return nothing
end

function _capacity_macroscopic!(field::ScalarField, cap::NodeCapacity)
    capacity_macroscopic_kernel!(field.backend)(field.φ, field.g, field.flags, field.reference, cap.C, _low_array(cap),
                                                _macroscopic_source(field), field.lattice; ndrange = size(field.flags))
    return nothing
end

function _capacity_commit!(field::ScalarField, cap::NodeCapacity, target, φ₀, src)
    capacity_set_kernel!(field.backend)(field.g, field.flags, target, φ₀, cap.C, _low_array(cap), cap.reference, src, field.lattice;
                                        ndrange = size(field.flags))
    KA.synchronize(field.backend)
    return nothing
end

# A conducting solid cannot move: its heat would have to move with it. The walls may have been set in motion after
# the field was built (`set_wall_velocity!`), so this is checked at every `step!` with a flow with moving walls
_moving_conductor() = throw(ArgumentError(
    "a conducting solid node has a wall velocity; conducting solids must be at rest (other walls may move)"))
function _check_conducting_at_rest(u::Array, flags::Array{UInt8}, sim::Simulation)
    sim.moving_walls || return nothing
    any(I -> flags[I] == CONDUCTING && any(!iszero, view(u, I, :)), CartesianIndices(flags)) && _moving_conductor()
    return nothing
end
function _check_conducting_at_rest(field::ScalarField{D}, sim::Simulation) where {D}
    cap = field.capacity
    cap !== nothing && cap.conducting && sim.moving_walls || return nothing
    _check_conducting_at_rest(sim.u, field.flags, sim)
    return nothing
end
# Arrays on a device
function _check_conducting_at_rest(u::AbstractArray, flags::AbstractArray{UInt8,D}, sim::Simulation) where {D}
    sim.moving_walls || return nothing
    any(d -> mapreduce((t, v) -> (t == CONDUCTING) & !iszero(v), |, flags, selectdim(u, D + 1, d); init = false), 1:D) &&
        _moving_conductor()
    return nothing
end

# ---- the surface of the conducting solids ----

# Call `f(I, J, q, amount, area)` for every link from a conducting solid node `J` into a fluid node `I`, on the host.
# `amount` is the heat that crosses it into the fluid in the next step: what node `I` receives from `J` minus what
# it sends there. The step moves exactly these amounts, so the balances of the solid and of the fluid close to rounding.
# Only the nodes `I` in `owned` are visited (all by default; the nodes of the rank in a distributed run).
function _each_interface_link(f::F, field::ScalarField{D,Q}, owned = CartesianIndices(field.flags)) where {F,D,Q}
    cap = field.capacity
    cap !== nothing && cap.conducting || return nothing
    g, flags = Array(field.g), Array(field.flags)
    kind = field.boundary === nothing ? nothing : Array(field.boundary.kind)
    c = velocities(field.lattice)
    for I in owned
        flags[I] == FLUID || continue
        for q in 2:Q
            J = upstream(I, c[q], size(flags))
            flags[J] == CONDUCTING || continue
            kind !== nothing && bc_inward(c[q], kind[I]) > 0 && continue      # follows the open boundary
            f(I, J, q, g[J, q] - g[I, opposite(q)], Float64(sum(abs, c[q]) == 1))
        end
    end
    return nothing
end
