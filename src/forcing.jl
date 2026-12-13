# Spatially varying body force and uniform linear friction (issue #54).
#
# `Simulation(...; force = (i, j) -> (A sin(k y_j), 0), friction = γ)` applies a per-node force `g(x)`
# and a friction `-γ ρ u`. This is what is needed to write the forced Kolmogorov flow of
# Kochkov et al., PNAS 118, e2101784118 (2021) (`f = sin(4y) x̂ - 0.1 u`) directly in lattice units.
#
# Like the porosity model (`Brinkman` in porosity.jl) it wraps the collision operator, so the kernels are
# unchanged. `local_collision(op, I)` returns a `BodyForceNode` carrying the node's force and friction
# coefficient; its `collide` corrects the velocity and the force and then calls the inner operator.
# The uniform force `F` (`sim.force`) still goes to the kernels as before, so simulations whose `force`
# is a uniform tuple generate the same code and the same results.
#
# With Guo forcing the velocity is `ρu = m + F_tot/2` (`m = Σ c f` is the momentum of the incoming
# populations). The total force `F_tot = F + g - γ ρ u` is linear in the velocity, so this has a closed
# form:
#
#     ρu = (m + (F + g)/2) / (1 + γ/2)
#
# This is the `Brinkman` formula with the inverse permeability `α` replaced by the uniform `γ` and the
# uniform force by `F + g`. The node collision therefore calls `BrinkmanNode(op, γ)` with `g/(2ρ)` added
# to the velocity and `g` added to the force. For `γ = 0` `BrinkmanNode` is bit-identical to the inner
# operator (porosity.jl).
#
# Why not `Brinkman` itself: `Brinkman` refuses turbulence models (WALE would not receive the velocity
# array). The Kolmogorov baselines need Smagorinsky, so this wrapper sits outermost and can contain
# Smagorinsky (which is local to the node). WALE is refused: `before_step!` dispatches on the outer type
# and the velocity correction would not reach it.

"""
    BodyForce(op, g, γ)

A collision operator `op` together with a per-node body force `g` (an array of shape `(dims..., D)`) and
a uniform linear friction coefficient `γ`. `sim.collision` has this type when `Simulation` receives a
function or an array as `force`, or a positive `friction`. The force on a node is `F + g(x) - γ ρ u`, where
`F` is the uniform force `sim.force`.
"""
struct BodyForce{C<:AbstractCollision,A,T<:AbstractFloat} <: AbstractCollision
    op::C
    g::A
    γ::T
end

"""
    BodyForceNode(op, g, γ)

[`BodyForce`](@ref) for a single node: collision operator `op`, the node's force `g` (an `SVector`) and the
friction coefficient `γ`. isbits.
"""
struct BodyForceNode{C<:AbstractCollision,D,T<:AbstractFloat} <: AbstractCollision
    op::C
    g::SVector{D,T}
    γ::T
end

Adapt.adapt_structure(to, b::BodyForce) = BodyForce(Adapt.adapt(to, b.op), Adapt.adapt(to, b.g), b.γ)

viscosity(b::Union{BodyForce,BodyForceNode}) = viscosity(b.op)
shear_relaxation(b::Union{BodyForce,BodyForceNode}) = shear_relaxation(b.op)
base_collision(b::Union{BodyForce,BodyForceNode}) = base_collision(b.op)
has_sponge(b::BodyForce) = has_sponge(b.op)
turbulence_model(b::BodyForce) = turbulence_model(b.op)
initial_higher(b::BodyForceNode, lat::AbstractLattice{D,Q}, ρ::T, Π::NTuple{D,SVector{D,T}},
               u::SVector{D,T}) where {D,Q,T} = initial_higher(b.op, lat, ρ, Π, u)

@inline function local_collision(b::BodyForce{C,A,T}, I::CartesianIndex{D}) where {C,A,T,D}
    g = SVector{D,T}(ntuple(d -> @inbounds(b.g[I, d]), Val(D)))
    return BodyForceNode(local_collision(b.op, I), g, b.γ)
end

# The incoming `u` is `(m + F/2)/ρ` (`moments`). Adding `g/(2ρ)` gives `(m + (F + g)/2)/ρ`; the rest is
# porosity with a uniform `γ` (`BrinkmanNode` multiplies by `1/(1 + γ/2)` and adds `-γ ρ u`).
@inline function collide(b::BodyForceNode{C,D,T}, fl::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                         lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {C,D,Q,T}
    return collide(BrinkmanNode(b.op, b.γ), fl, δρ, u + b.g / (2 * (1 + δρ)), lat, F + b.g)
end

@inline local_force(b::BodyForceNode, F, ρ, u) = local_force(BrinkmanNode(b.op, b.γ), F + b.g, ρ, u)

# Smagorinsky eddy viscosity (called per node by `eddy_viscosity(sim)`), with the same velocity and force as the collision
@inline function eddy_viscosity(b::BodyForceNode{C,D,T}, fl::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                                lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {C,D,Q,T}
    ρ = 1 + δρ
    v = (u + b.g / (2ρ)) / (1 + b.γ / 2)
    return eddy_viscosity(b.op, fl, δρ, v, lat, F + b.g - (b.γ * ρ) * v)
end

# Whether `force` is a uniform force (a tuple or vector of length `D`). Otherwise it is treated as a
# function of the node indices or as an array of shape `(dims..., D)`
_uniform_force(force, ::Val{D}) where {D} =
    force isa Union{Tuple,AbstractVector} && length(force) == D && all(x -> x isa Number, force)

# Build the per-node force array. Zero at solid nodes
function _force_field(::Type{T}, force, flags::Array{UInt8,D}) where {T,D}
    sz = size(flags)
    g = zeros(T, sz..., D)
    if force isa AbstractArray
        size(force) == (sz..., D) || throw(ArgumentError(
            "the size $(size(force)) of the force array does not match (dims..., $D) = $((sz..., D))"))
    end
    for I in CartesianIndices(sz)
        flags[I] == SOLID && continue
        v = force isa AbstractArray ? ntuple(d -> force[I, d], Val(D)) : force(Tuple(I)...)
        length(v) == D || throw(ArgumentError("force returned $v at node $(Tuple(I)), which does not have length $D"))
        for d in 1:D
            x = T(v[d])
            isfinite(x) || throw(ArgumentError("force returned a non-finite value $v at node $(Tuple(I))"))
            g[I, d] = x
        end
    end
    return g
end

function _check_friction(γ)
    γ isa Real && isfinite(γ) && 0 <= γ < 2 ||
        throw(ArgumentError("friction (the linear friction coefficient γ) must satisfy 0 ≤ γ < 2: $γ"))
    return nothing
end

function _to_backend(backend, b::BodyForce)
    g = KA.allocate(backend, eltype(b.g), size(b.g))
    copyto!(g, b.g)
    return BodyForce(_to_backend(backend, b.op), g, b.γ)
end

"""
    body_force(sim)

Return the per-node body force `g` (excluding the uniform force `sim.force`) as a host `Array` of shape
`(dims..., D)`. Zero when `force` was not given as a function or an array.
"""
body_force(sim::Simulation{D,Q,T}) where {D,Q,T} =
    sim.collision isa BodyForce ? Array(sim.collision.g) : zeros(T, size(sim.flags)..., D)

# Velocity correction. The `macroscopic!` kernel writes `(m* - F/2)/ρ` (`m*` is the post-collision momentum).
# Since `m* = ρu + (F + g)/2 - γ ρ u / 2`, subtract `g/(2ρ)` and multiply by `1/(1 - γ/2)`.
@inline function body_force_velocity!(u, ρ, flags, g, γ, ::Val{D}, I) where {D}
    if @inbounds(flags[I]) == FLUID
        s = 1 / (1 - γ / 2)
        r = @inbounds ρ[I]
        ntuple(d -> (@inbounds u[I, d] = (u[I, d] - g[I, d] / (2r)) * s; nothing), Val(D))
    end
    return nothing
end

@kernel inbounds = true function body_force_velocity_kernel!(u, @Const(ρ), @Const(flags), @Const(g), γ, dim)
    I = @index(Global, Cartesian)
    body_force_velocity!(u, ρ, flags, g, γ, dim, I)
end

function correct_macroscopic!(sim::Simulation{D}, b::BodyForce) where {D}
    body_force_velocity_kernel!(sim.backend)(sim.u, sim.ρ, sim.flags, b.g, b.γ, Val(D);
                                             ndrange = size(sim.flags))
    KA.synchronize(sim.backend)
    return nothing
end
