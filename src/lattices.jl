# 格子記述子。フィールドを持たない型で表し、速度集合と重みは関数がタプルで返す。
# タプルはカーネルの中で定数として畳み込まれる。
#
# 速度の並びには規約がある: 1番目が静止、以降は (q, q+1) が互いに逆向きの対(qは偶数)。
# これにより逆方向は表を引かずに算術で求まる。

"""
    AbstractLattice{D,Q}

`D` 次元、`Q` 速度の格子。
"""
abstract type AbstractLattice{D,Q} end

"""2次元9速度の格子。"""
struct D2Q9 <: AbstractLattice{2,9} end

"""3次元19速度の格子。"""
struct D3Q19 <: AbstractLattice{3,19} end

"""
3次元27速度の格子。静止、軸方向6、面対角12、立方体対角8からなる。
D3Q19より演算量は多いが、等方性が高い。
"""
struct D3Q27 <: AbstractLattice{3,27} end

"""
2次元5速度の格子(静止と軸方向4)。スカラーの移流拡散([`ScalarField`](@ref))用で、
流体の計算には等方性が足りない。音速の2乗は 1/3。
"""
struct D2Q5 <: AbstractLattice{2,5} end

"""
3次元7速度の格子(静止と軸方向6)。スカラーの移流拡散([`ScalarField`](@ref))用で、
流体の計算には等方性が足りない。音速の2乗は 1/4(他の格子は 1/3)。
"""
struct D3Q7 <: AbstractLattice{3,7} end

"""格子の空間次元。"""
spacedim(::AbstractLattice{D}) where {D} = D

"""格子の速度の数。"""
nq(::AbstractLattice{D,Q}) where {D,Q} = Q

"""
    opposite(q)

方向 `q` の逆方向の番号。
"""
@inline opposite(q::Integer) = ifelse(q == 1, 1, ifelse(iseven(q), q + 1, q - 1))

"""
    velocities(lattice)

離散速度の `NTuple{Q,SVector{D,Int}}`。
"""
function velocities end

velocities(::D2Q9) = (
    SVector(0, 0),
    SVector(1, 0), SVector(-1, 0),
    SVector(0, 1), SVector(0, -1),
    SVector(1, 1), SVector(-1, -1),
    SVector(1, -1), SVector(-1, 1),
)

velocities(::D3Q19) = (
    SVector(0, 0, 0),
    SVector(1, 0, 0), SVector(-1, 0, 0),
    SVector(0, 1, 0), SVector(0, -1, 0),
    SVector(0, 0, 1), SVector(0, 0, -1),
    SVector(1, 1, 0), SVector(-1, -1, 0),
    SVector(1, -1, 0), SVector(-1, 1, 0),
    SVector(1, 0, 1), SVector(-1, 0, -1),
    SVector(1, 0, -1), SVector(-1, 0, 1),
    SVector(0, 1, 1), SVector(0, -1, -1),
    SVector(0, 1, -1), SVector(0, -1, 1),
)

# 最初の19本はD3Q19と同じ並びで、その後ろに立方体対角の8本が続く。
velocities(::D3Q27) = (
    SVector(0, 0, 0),
    SVector(1, 0, 0), SVector(-1, 0, 0),
    SVector(0, 1, 0), SVector(0, -1, 0),
    SVector(0, 0, 1), SVector(0, 0, -1),
    SVector(1, 1, 0), SVector(-1, -1, 0),
    SVector(1, -1, 0), SVector(-1, 1, 0),
    SVector(1, 0, 1), SVector(-1, 0, -1),
    SVector(1, 0, -1), SVector(-1, 0, 1),
    SVector(0, 1, 1), SVector(0, -1, -1),
    SVector(0, 1, -1), SVector(0, -1, 1),
    SVector(1, 1, 1), SVector(-1, -1, -1),
    SVector(1, 1, -1), SVector(-1, -1, 1),
    SVector(1, -1, 1), SVector(-1, 1, -1),
    SVector(-1, 1, 1), SVector(1, -1, -1),
)

velocities(::D2Q5) = (
    SVector(0, 0),
    SVector(1, 0), SVector(-1, 0),
    SVector(0, 1), SVector(0, -1),
)

velocities(::D3Q7) = (
    SVector(0, 0, 0),
    SVector(1, 0, 0), SVector(-1, 0, 0),
    SVector(0, 1, 0), SVector(0, -1, 0),
    SVector(0, 0, 1), SVector(0, 0, -1),
)

"""
    weights(lattice, T)

精度 `T` の重みの `NTuple{Q,T}`。
"""
function weights end

function weights(::D2Q9, ::Type{T}) where {T}
    a, b, c = T(4) / 9, T(1) / 9, T(1) / 36
    return (a, b, b, b, b, c, c, c, c)
end

function weights(::D3Q19, ::Type{T}) where {T}
    a, b, c = T(1) / 3, T(1) / 18, T(1) / 36
    return (a, b, b, b, b, b, b, c, c, c, c, c, c, c, c, c, c, c, c)
end

function weights(::D3Q27, ::Type{T}) where {T}
    a, b, c, d = T(8) / 27, T(2) / 27, T(1) / 54, T(1) / 216
    return (a, b, b, b, b, b, b, c, c, c, c, c, c, c, c, c, c, c, c, d, d, d, d, d, d, d, d)
end

function weights(::D2Q5, ::Type{T}) where {T}
    a, b = T(1) / 3, T(1) / 6
    return (a, b, b, b, b)
end

function weights(::D3Q7, ::Type{T}) where {T}
    a, b = T(1) / 4, T(1) / 8
    return (a, b, b, b, b, b, b)
end

# 音速の2乗の逆数 `1/c_s²`(`Σ w_q c_qa c_qb = c_s² δ_ab`)。D3Q7だけ4で、他は3。
# 流体の平衡分布(collision.jl)は3を直接書いている。スカラーの移流拡散(scalar.jl)はここから引く。
@inline inv_cs2(::AbstractLattice, ::Type{T}) where {T} = T(3)
@inline inv_cs2(::D3Q7, ::Type{T}) where {T} = T(4)

# 静的ベクトルの内積。LinearAlgebraに依存しないよう自前で持つ。
@inline sdot(a::SVector{D}, b::SVector{D}) where {D} = sum(a .* b)
