# 節点ごとの演算。すべて普通の `@inline` 関数で、バックエンドを知らない。
# 浮動小数リテラルは使わず `T(...)` から作る(MetalはFloat64を扱えない)。
#
# 分布は重みを引いた形 `h_q = f_q - w_q` で持つ(DDF shifting)。静止状態で `h = 0` になり、
# 密度も `δρ = ρ - 1` で扱うので、`1 + 小さな数` の和で下の桁が落ちることがない。
# Float32での精度がこれで決まる。衝突は `f - feq` の形なので、`h - heq` でも式は変わらない。

"""
    tuplesum(t)

浮動小数点数(とその `SVector`)のタプルの要素を左から順に足した和。32要素以下では
`sum(::Tuple)` と同じ順序なので、結果はビット単位で同じ(整数の拡幅など、`sum` の
ほかの振る舞いは真似ない)。
GPUでは `sum(::Tuple)` が `Base.afoldl` の呼び出しとして残ることがある(D3Q19の19要素の和、
issue #23 の調査)ので、再帰で完全に展開する。
"""
@inline tuplesum(t::Tuple) = _tuplesum(t...)
@inline _tuplesum(a) = a
@inline _tuplesum(a, b, rest...) = _tuplesum(a + b, rest...)

"""
    moments(hl, lattice, F)

重みを引いた分布 `hl` から密度の偏差 `δρ = ρ - 1` と速度を求める。
Guo forcingに合わせて運動量に `F/2` を加える。
"""
@inline function moments(fl::NTuple{Q,T}, lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {D,Q,T}
    c = velocities(lat)
    δρ = tuplesum(fl)
    j = tuplesum(ntuple(@inline(q -> fl[q] * c[q]), Val(Q))) + F / 2
    return δρ, j / (1 + δρ)
end

"""
    equilibrium(δρ, u, lattice, q)

方向 `q` の2次の平衡分布から重み `w_q` を引いたもの。密度は偏差 `δρ = ρ - 1` で渡す。
"""
@inline function equilibrium(δρ::T, u::SVector{D,T}, lat::AbstractLattice{D}, q) where {D,T}
    c = velocities(lat)[q]
    w = weights(lat, T)[q]
    cu = sdot(c, u)
    return w * (δρ + (1 + δρ) * (3 * cu + T(9) / 2 * cu * cu - T(3) / 2 * sdot(u, u)))
end

@inline equilibrium(δρ::T, u::SVector{D,T}, lat::AbstractLattice{D,Q}) where {D,Q,T} =
    ntuple(@inline(q -> equilibrium(δρ, u, lat, q)), Val(Q))

# Guoの外力項を、方向反転に対して対称な部分と反対称な部分に分けて返す。
@inline function guo_source(u::SVector{D,T}, F::SVector{D,T}, lat::AbstractLattice{D}, q) where {D,T}
    c = velocities(lat)[q]
    w = weights(lat, T)[q]
    cF = sdot(c, F)
    Sp = w * (9 * sdot(c, u) * cF - 3 * sdot(u, F))
    Sm = w * 3 * cF
    return Sp, Sm
end

"""
    AbstractCollision

衝突演算子。カーネルに渡すのでisbitsでなければならない。
"""
abstract type AbstractCollision end

_relaxation_time(ν, τ) =
    if τ !== nothing && ν === nothing
        float(τ)
    elseif ν !== nothing && τ === nothing
        3 * float(ν) + 0.5
    else
        throw(ArgumentError("動粘性係数 ν と緩和時間 τ のどちらか一方を指定してください"))
    end

"""
    BGK(; ν) / BGK(; τ)

単一緩和時間の衝突。格子単位の動粘性係数 `ν` か緩和時間 `τ = 3ν + 1/2` で指定する。
"""
struct BGK{T<:AbstractFloat} <: AbstractCollision
    ω::T
end
BGK(; ν = nothing, τ = nothing) = BGK(1 / _relaxation_time(ν, τ))

"""
    TRT(; ν, Λ = 3/16) / TRT(; τ, Λ = 3/16)

二緩和時間の衝突。対称成分の緩和が粘性を決め、反対称成分の緩和は
magic parameter `Λ` から決まる。`Λ = 3/16` でhalfway bounce-backの壁が
ちょうど半格子の位置になる。
"""
struct TRT{T<:AbstractFloat} <: AbstractCollision
    ωp::T
    ωm::T
end
function TRT(; ν = nothing, τ = nothing, Λ = 3 / 16)
    τp = _relaxation_time(ν, τ)
    τm = Λ / (τp - 0.5) + 0.5
    return TRT(1 / τp, 1 / τm)
end

"""格子単位の動粘性係数。"""
viscosity(op::BGK) = (1 / op.ω - 1 // 2) / 3
viscosity(op::TRT) = (1 / op.ωp - 1 // 2) / 3

# せん断応力(分布の非平衡部分のうち粘性を担う成分)の緩和率。
shear_relaxation(op::BGK) = op.ω
shear_relaxation(op::TRT) = op.ωp

# ユーザーが緩い型で作った演算子を、計算の精度に揃える。
with_precision(::Type{T}, op::BGK) where {T} = BGK{T}(T(op.ω))
with_precision(::Type{T}, op::TRT) where {T} = TRT{T}(T(op.ωp), T(op.ωm))

"""
    collide(op, hl, δρ, u, lattice, F)

衝突後の分布を `NTuple{Q,T}` で返す。入力も出力も重みを引いた分布で、密度は偏差 `δρ` で渡す。
"""
function collide end

@inline function collide(op::BGK{T}, fl::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                         lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {D,Q,T}
    ω = op.ω
    return ntuple(Val(Q)) do q
        @inline
        Sp, Sm = guo_source(u, F, lat, q)
        fl[q] - ω * (fl[q] - equilibrium(δρ, u, lat, q)) + (1 - ω / 2) * (Sp + Sm)
    end
end

@inline function collide(op::TRT{T}, fl::NTuple{Q,T}, δρ::T, u::SVector{D,T},
                         lat::AbstractLattice{D,Q}, F::SVector{D,T}) where {D,Q,T}
    ωp, ωm = op.ωp, op.ωm
    return ntuple(Val(Q)) do q
        @inline
        qb = opposite(q)
        feq, feqb = equilibrium(δρ, u, lat, q), equilibrium(δρ, u, lat, qb)
        np = (fl[q] + fl[qb]) / 2 - (feq + feqb) / 2
        nm = (fl[q] - fl[qb]) / 2 - (feq - feqb) / 2
        Sp, Sm = guo_source(u, F, lat, q)
        fl[q] - ωp * np - ωm * nm + (1 - ωp / 2) * Sp + (1 - ωm / 2) * Sm
    end
end
