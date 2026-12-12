# Enzyme による衝突の局所VJP(issue #48)。
#
# 自動微分するのは節点1つ分の衝突 `node_collide` だけ。引数はすべてisbits(`NTuple`、`SVector`、
# 衝突演算子の構造体)で、アロケーションの無い `@inline` 関数なので、逆モードがそのまま通る。
module LatticeBoltzmannEnzymeExt

using LatticeBoltzmann
using LatticeBoltzmann: AbstractCollision, AbstractLattice, SVector, node_collide, relaxation_rates
using LatticeBoltzmann: open_node_collide
using Enzyme: Enzyme, Active, Const, Reverse

# λ との内積。これのスカラー値の勾配がVJPになる。
@inline contracted(op, fl, F, λ, lat) = sum(map(*, λ, node_collide(op, fl, lat, F)))

@inline function LatticeBoltzmann.enzyme_collision_vjp(op::AbstractCollision, fl::NTuple{Q,T},
                                                       lat::AbstractLattice{D,Q}, F::SVector{D,T},
                                                       λ::NTuple{Q,T}) where {D,Q,T}
    ## Active な構造体の導関数は同じ型の構造体で返る。フィールドが緩和率についての感度
    dop, dfl, dF = Enzyme.autodiff(Reverse, contracted, Active, Active(op), Active(fl), Active(F),
                                   Const(λ), Const(lat))[1]
    return dfl, relaxation_rates(dop), dF
end

# 開境界の節点の更新(分布の作り直しと衝突)との内積。フラグと与えた値は定数として渡す。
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
