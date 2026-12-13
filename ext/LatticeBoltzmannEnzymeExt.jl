# Local VJP of the collision with Enzyme (issue #48).
#
# Only the collision of a single node, `node_collide`, is differentiated. All its arguments are isbits
# (`NTuple`, `SVector`, the collision operator structs) and it is an allocation-free `@inline` function,
# so reverse mode goes through as is.
module LatticeBoltzmannEnzymeExt

using LatticeBoltzmann
using LatticeBoltzmann: AbstractCollision, AbstractLattice, SVector, node_collide, relaxation_rates
using LatticeBoltzmann: open_node_collide
using Enzyme: Enzyme, Active, Const, Reverse

# Inner product with λ. The gradient of this scalar is the VJP.
@inline contracted(op, fl, F, λ, lat) = sum(map(*, λ, node_collide(op, fl, lat, F)))

@inline function LatticeBoltzmann.enzyme_collision_vjp(op::AbstractCollision, fl::NTuple{Q,T},
                                                       lat::AbstractLattice{D,Q}, F::SVector{D,T},
                                                       λ::NTuple{Q,T}) where {D,Q,T}
    ## The derivative of an Active struct comes back as a struct of the same type; its fields are the
    ## sensitivities to the relaxation rates
    dop, dfl, dF = Enzyme.autodiff(Reverse, contracted, Active, Active(op), Active(fl), Active(F),
                                   Const(λ), Const(lat))[1]
    return dfl, relaxation_rates(dop), dF
end

# Inner product with the update of an open-boundary node (reconstruction of the distributions and
# collision). The flag and the prescribed values are passed as constants.
@inline contracted_open(op, fl, λ, t, ub, δρb, lat, F) =
    sum(map(*, λ, open_node_collide(op, fl, t, ub, δρb, lat, F)))

@inline function LatticeBoltzmann.enzyme_open_vjp(op::AbstractCollision, fl::NTuple{Q,T}, t::UInt8,
                                                  ub::SVector{D,T}, δρb::T, lat::AbstractLattice{D,Q},
                                                  F::SVector{D,T}, λ::NTuple{Q,T}) where {D,Q,T}
    dop, dfl = Enzyme.autodiff(Reverse, contracted_open, Active, Active(op), Active(fl), Const(λ),
                               Const(t), Const(ub), Const(δρb), Const(lat), Const(F))[1]
    return dfl, relaxation_rates(dop)
end

end
