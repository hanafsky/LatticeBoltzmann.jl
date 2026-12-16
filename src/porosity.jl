# Brinkman porosity model (issue #49): a drag force from the per-node inverse permeability `α(x)`.
#
# The fluid is subject to a drag force proportional to the velocity, `F = G - α ρ u` (`G` is the uniform force).
# `α = 0` is plain fluid; a node with large `α` is a porous medium that hardly lets the flow through, and
# approximates a solid. In topology optimization `α` is built from the design variables, so that the layout
# of solid and fluid is described by a continuous quantity (Borrvall & Petersson, Int. J. Numer. Meth. Fluids
# 41, 77 (2003)).
#
# The Guo forcing velocity is `ρu = Σ c f + F/2`. The force depends on the velocity, so the equation is
# implicit, but it is linear and can be solved in closed form. With the momentum of the incoming
# distributions `m = Σ c f`,
#
#     ρu = (m + G/2) / (1 + α/2),      F = G - α ρ u
#
# The collision increases the momentum by `F`, so the post-collision momentum is `m* = m + F`, that is
#
#     m* - G/2 = (1 - α/2) ρu
#
# In one step the momentum (minus `G/2`) is multiplied by `(1 - α/2)/(1 + α/2)`. At `α = 2` the post-collision
# `m* - G/2` is zero; this is the strongest drag. There the velocity cannot be recovered from the
# post-collision distributions (`0/0`). For `α > 2` the sign of `m* - G/2` flips at every collision. Hence
# `0 ≤ α < 2`. When `α` is close to 2, the division `1/(1 - α/2)` that recovers the velocity from the
# post-collision distributions becomes ill-conditioned.
#
# With `α = 0` the values are the same as without the wrapper (it only multiplies by `s = 1` and subtracts
# `0 × v`). Signed zeros are the exception: a force component of `-0.0` becomes `-0.0 - (-0.0) = +0.0`
# (equal as values).
#
# On the forward path, the collision operator is wrapped, as for the sponge layer (`LocalViscosity` in
# sponge.jl). The kernels call `collide(local_collision(op, I), hl, δρ, u, lattice, G)`, so `local_collision`
# returns a `BrinkmanNode` holding the `α` of the node, and its `collide` corrects the velocity and the force
# before calling the wrapped operator. The kernels (kernels.jl, esoteric.jl) are unchanged. In simulations
# without porosity `local_collision` returns the operator as it is, so neither the generated code nor the
# results change.
#
# The alternative considered was to pass a per-node force array to the kernels. Since the force depends on
# the velocity, the array would have to hold `α`, and the arguments and bodies of all kernels (4 wall
# treatments × 2 streaming schemes) would have to change. The wrapper works independently of the wall
# treatment, the streaming scheme and the backend.

"""
    Brinkman(op, α)

A collision operator `op` paired with the per-node inverse permeability `α` (an array with the same dims
as the lattice). When `brinkman` is given to `Simulation`, `sim.collision` has this type. The drag force is `F = -α ρ u`.
"""
struct Brinkman{C<:AbstractCollision,A} <: AbstractCollision
    op::C
    α::A
end

"""
    BrinkmanNode(op, α)

[`Brinkman`](@ref) for a single node: the collision operator `op` and the inverse permeability `α` of that
node (a number). It is isbits and can be passed as it is to `collide`, `node_collide` and `collision_vjp`.
"""
struct BrinkmanNode{C<:AbstractCollision,T<:AbstractFloat} <: AbstractCollision
    op::C
    α::T
end

# When passed to a kernel, convert the array inside to its device-side representation
Adapt.adapt_structure(to, b::Brinkman) = Brinkman(Adapt.adapt(to, b.op), Adapt.adapt(to, b.α))

viscosity(b::Union{Brinkman,BrinkmanNode}) = viscosity(b.op)
shear_relaxation(b::Union{Brinkman,BrinkmanNode}) = shear_relaxation(b.op)
base_collision(b::Union{Brinkman,BrinkmanNode}) = base_collision(b.op)
initial_higher(b::BrinkmanNode, lat::AbstractLattice{D,Q}, ρ::T, Π::NTuple{D,SVector{D,T}},
               u::SVector{D,T}) where {D,Q,T} = initial_higher(b.op, lat, ρ, Π, u)

turbulence_model(b::Brinkman) = turbulence_model(b.op)

has_sponge(::AbstractCollision) = false
has_sponge(::LocalViscosity) = true
has_sponge(b::Brinkman) = has_sponge(b.op)

@inline local_collision(b::Brinkman, I) = BrinkmanNode(local_collision(b.op, I), @inbounds(b.α[I]))

# Correct the velocity and force of the node, then collide with the wrapped operator. The incoming `u` is
# `(m + G/2)/ρ` (`moments`), so multiplying by `1/(1 + α/2)` gives the velocity including the drag force. At
# open-boundary nodes `u` is the prescribed velocity, and there `α = 0` (checked at construction), so nothing
# changes. With `α = 0`, `s = 1` and `F = G` hold without rounding error, and the result matches the unwrapped
# operator bit for bit.
@inline function collide(b::BrinkmanNode{C,T}, fl::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                         lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {C,D,Q,T}
    s = 1 / (1 + b.α / 2)
    v = s * u
    return collide(b.op, fl, δρ, v, lat, F - (b.α * (1 + δρ)) * v)
end

# Smagorinsky eddy viscosity of a porous node (`eddy_viscosity(sim)` calls it per node): the same corrected
# velocity and force as `collide` above.
@inline function eddy_viscosity(b::BrinkmanNode{C,T}, fl::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                                lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {C,D,Q,T}
    s = 1 / (1 + b.α / 2)
    v = s * u
    return eddy_viscosity(b.op, fl, δρ, v, lat, F - (b.α * (1 + δρ)) * v)
end

"""
    local_force(op, F, ρ, u)

Return the force acting on a node, from the node operator `op` (the return value of `local_collision(op, I)`),
the uniform force `F`, the density `ρ` and the velocity `u`. Without porosity it is `F` itself. Used when
building the initial distributions.
"""
@inline local_force(::AbstractCollision, F, ρ, u) = F
@inline local_force(b::BrinkmanNode, F, ρ, u) = F - (b.α * ρ) * u

# The same factor for the neighbour of a density boundary node with `ExtrapolatedOutflow` (outflow.jl)
@inline outflow_velocity_factor(b::Brinkman, J, ::Type{T}) where {T} = 1 / (1 + @inbounds(b.α[J]) / 2)

# Factor that converts `(m* - G/2)/ρ`, obtained from the post-collision distributions, to the velocity.
@inline brinkman_velocity_factor(α) = 1 / (1 - α / 2)

# Build the per-node inverse permeability array from `brinkman` (function, array or number). Solid nodes do not use it, so they get 0.
function _brinkman_field(::Type{T}, brinkman, flags::Array{UInt8,D}) where {T,D}
    brinkman === nothing && return nothing
    sz = size(flags)
    brinkman isa AbstractArray && size(brinkman) != sz &&
        throw(ArgumentError("the size of brinkman $(size(brinkman)) does not match dims $sz"))
    α = zeros(T, sz)
    for I in CartesianIndices(sz)
        flags[I] == SOLID && continue
        a = _at(brinkman, I)
        a = a === nothing ? zero(T) : T(a)
        _check_inverse_permeability(a, flags[I], I)
        α[I] = a
    end
    return α
end

function _check_inverse_permeability(a::Real, t::UInt8, I)
    isfinite(a) && 0 <= a < 2 || throw(ArgumentError(
        "brinkman (the inverse permeability α) must satisfy 0 ≤ α < 2: got $a at node $(Tuple(I))"))
    t == FLUID || t == SOLID || iszero(a) || throw(ArgumentError(
        "brinkman (the inverse permeability α) must be 0 at the open-boundary node $(Tuple(I))"))
    return nothing
end

function _to_backend(backend, b::Brinkman)
    α = KA.allocate(backend, eltype(b.α), size(b.α))
    copyto!(α, b.α)
    return Brinkman(_to_backend(backend, b.op), α)
end

"""
    inverse_permeability(sim)

Return the per-node inverse permeability `α` as a host `Array`. An array of zeros for a simulation without `brinkman`.
"""
inverse_permeability(sim::Simulation{D,Q,T}) where {D,Q,T} =
    sim.collision isa Brinkman ? Array(sim.collision.α) : zeros(T, size(sim.flags))

"""
    set_inverse_permeability!(sim, α)

Replace the per-node inverse permeability. As with `brinkman` at construction, `α` is a number, an array
with the same dims as the lattice, or a function of the node indices. The `Simulation` must have been built
with `brinkman` (`brinkman = 0` if it starts as fluid only). The distributions are not changed, so
optimization iterations can continue the simulation from the previous flow field.
"""
function set_inverse_permeability!(sim::Simulation{D,Q,T}, brinkman) where {D,Q,T}
    sim.collision isa Brinkman || throw(ArgumentError(
        "set_inverse_permeability! is only available for a Simulation built with brinkman"))
    brinkman === nothing && throw(ArgumentError("give the inverse permeability α"))
    copyto!(sim.collision.α, _brinkman_field(T, brinkman, Array(sim.flags)))
    return sim
end

# Velocity correction at porous nodes. The `macroscopic!` kernel writes `(m* - G/2)/ρ`, so it is corrected by
# multiplying by `1/(1 - α/2)`. Fluid nodes only (α = 0 at open-boundary nodes).
@inline function brinkman_velocity!(u, flags, α, ::Val{D}, I) where {D}
    if @inbounds(flags[I]) == FLUID
        s = brinkman_velocity_factor(@inbounds(α[I]))
        ntuple(@inline(d -> (@inbounds u[I, d] *= s; nothing)), Val(D))
    end
    return nothing
end

@kernel inbounds = true function brinkman_velocity_kernel!(u, @Const(flags), @Const(α), dim)
    I = @index(Global, Cartesian)
    brinkman_velocity!(u, flags, α, dim, I)
end

function correct_macroscopic!(sim::Simulation{D}, b::Brinkman) where {D}
    brinkman_velocity_kernel!(sim.backend)(sim.u, sim.flags, b.α, Val(D); ndrange = size(sim.flags))
    KA.synchronize(sim.backend)
    return nothing
end
