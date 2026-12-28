# The per-node body force, as the kernels get it.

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
