# 符号付き距離関数(SDF)による形状の定義。形状は物理座標で与え、`Grid` を通して節点に落とす。
# 形状はどれも isbits な構造体で、合成は子の型をパラメータに持つ。`sdf` は多重ディスパッチで
# 静的に解決されるので、型安定でアロケーションが無い。

"""
    AbstractShape{D}

`D` 次元の形状。`sdf(shape, x)` が符号付き距離を返す。
`∪`、`∩`、`\\`、`!` で合成できる。
"""
abstract type AbstractShape{D} end

const PointLike{D} = Union{SVector{D,<:Real},NTuple{D,Real}}

_floattype(xs...) = float(promote_type(map(typeof, xs)...))
_floattype(p::PointLike, xs...) = _floattype(Tuple(p)..., xs...)
_floattype(p::PointLike, q::PointLike, xs...) = _floattype(Tuple(p)..., Tuple(q)..., xs...)

# ノルム。LinearAlgebraに依存しないよう自前で持つ。
@inline _norm(v::SVector) = sqrt(sdot(v, v))

# --- プリミティブ ---

"""
    Sphere(center, radius)

中心 `center`、半径 `radius` の球。次元は `center` の長さで決まり、2次元では円になる。
"""
struct Sphere{D,T<:AbstractFloat} <: AbstractShape{D}
    center::SVector{D,T}
    radius::T
    function Sphere{D,T}(center, radius) where {D,T<:AbstractFloat}
        radius > 0 || throw(ArgumentError("radius は正にしてください"))
        return new{D,T}(center, radius)
    end
end

function Sphere(center::PointLike{D}, radius::Real) where {D}
    T = _floattype(center, radius)
    return Sphere{D,T}(SVector{D,T}(Tuple(center)), T(radius))
end

"""
    Box(lo, hi)

軸に沿った箱。向かい合う頂点 `lo` と `hi`(各成分で `lo < hi`)で与える。
"""
struct Box{D,T<:AbstractFloat} <: AbstractShape{D}
    lo::SVector{D,T}
    hi::SVector{D,T}
    function Box{D,T}(lo, hi) where {D,T<:AbstractFloat}
        all(lo .< hi) || throw(ArgumentError("各成分で lo < hi にしてください"))
        return new{D,T}(lo, hi)
    end
end

function Box(lo::PointLike{D}, hi::PointLike{D}) where {D}
    T = _floattype(lo, hi)
    return Box{D,T}(SVector{D,T}(Tuple(lo)), SVector{D,T}(Tuple(hi)))
end

"""
    HalfSpace(point, normal)

`point` を通る平面で区切った半空間。`normal` は外向き(内部から外へ向かう向き)の法線で、
長さは1でなくてよい。内部は `(x - point) ⋅ normal < 0` の側。
"""
struct HalfSpace{D,T<:AbstractFloat} <: AbstractShape{D}
    point::SVector{D,T}
    ## 単位法線
    normal::SVector{D,T}
    function HalfSpace{D,T}(point, normal) where {D,T<:AbstractFloat}
        n = SVector{D,T}(normal)
        len = _norm(n)
        (len > 0 && isfinite(len)) || throw(ArgumentError("normal は零でない有限のベクトルにしてください"))
        return new{D,T}(point, n / len)
    end
end

function HalfSpace(point::PointLike{D}, normal::PointLike{D}) where {D}
    T = _floattype(point, normal)
    return HalfSpace{D,T}(SVector{D,T}(Tuple(point)), SVector{D,T}(Tuple(normal)))
end

"""
    Cylinder(center, radius; axis = 3)

座標軸 `axis`(1, 2, 3)に平行な、無限に長い円柱(3次元)。中心軸は `center` を通り、
`center` の `axis` 成分は使わない。有限の長さにするには `Box` や `HalfSpace` との積をとる。
"""
struct Cylinder{T<:AbstractFloat} <: AbstractShape{3}
    center::SVector{3,T}
    radius::T
    axis::Int
    function Cylinder{T}(center, radius, axis) where {T<:AbstractFloat}
        radius > 0 || throw(ArgumentError("radius は正にしてください"))
        axis in 1:3 || throw(ArgumentError("axis は 1, 2, 3 のいずれかにしてください"))
        return new{T}(center, radius, axis)
    end
end

function Cylinder(center::PointLike{3}, radius::Real; axis::Integer = 3)
    T = _floattype(center, radius)
    return Cylinder{T}(SVector{3,T}(Tuple(center)), T(radius), Int(axis))
end

# --- 合成 ---

"""2つの形状の和。`a ∪ b` で作る。"""
struct ShapeUnion{D,A<:AbstractShape{D},B<:AbstractShape{D}} <: AbstractShape{D}
    a::A
    b::B
end

"""2つの形状の積(共通部分)。`a ∩ b` で作る。"""
struct ShapeIntersection{D,A<:AbstractShape{D},B<:AbstractShape{D}} <: AbstractShape{D}
    a::A
    b::B
end

"""形状の差(`a` から `b` を除く)。`a \\ b` か `setdiff(a, b)` で作る。"""
struct ShapeDifference{D,A<:AbstractShape{D},B<:AbstractShape{D}} <: AbstractShape{D}
    a::A
    b::B
end

"""形状の反転(補集合)。`!a` で作る。"""
struct ShapeComplement{D,A<:AbstractShape{D}} <: AbstractShape{D}
    a::A
end

# 次元の違う形状どうしは既定のコンストラクタに合わず、MethodErrorになる。
Base.union(a::AbstractShape, b::AbstractShape) = ShapeUnion(a, b)
Base.union(a::AbstractShape, b::AbstractShape, rest::AbstractShape...) = union(union(a, b), rest...)
Base.intersect(a::AbstractShape, b::AbstractShape) = ShapeIntersection(a, b)
Base.intersect(a::AbstractShape, b::AbstractShape, rest::AbstractShape...) =
    intersect(intersect(a, b), rest...)
Base.setdiff(a::AbstractShape, b::AbstractShape) = ShapeDifference(a, b)
Base.:\(a::AbstractShape, b::AbstractShape) = ShapeDifference(a, b)
Base.:!(a::AbstractShape) = ShapeComplement(a)
Base.:!(s::ShapeComplement) = s.a

# --- 評価 ---

"""
    sdf(shape, x)

点 `x`(`SVector{D}`)から形状の表面までの符号付き距離。内部が負、外部が正。

プリミティブでは厳密な距離を返す。合成(和・積・差)の値は `min`/`max` で作るので、
厳密な距離ではない: 符号と零点(表面の位置)は正しく、絶対値は真の距離を超えないが、
小さくなることがある(たとえば和の内部や、積の角の外側)。

戻り値の型は形状と `x` の要素型を昇格したもの。`Float32` で計算するなら形状も
`Float32` で作る。
"""
function sdf end

@inline sdf(s::Sphere{D}, x::SVector{D}) where {D} = _norm(x - s.center) - s.radius

@inline function sdf(s::Box{D}, x::SVector{D}) where {D}
    ## 各軸で面からはみ出した量。外では正の成分のノルム、中では最も近い面までの距離。
    q = abs.(x - (s.lo + s.hi) / 2) - (s.hi - s.lo) / 2
    return _norm(max.(q, 0)) + min(maximum(q), 0)
end

@inline sdf(s::HalfSpace{D}, x::SVector{D}) where {D} = sdot(x - s.point, s.normal)

@inline function sdf(s::Cylinder, x::SVector{3})
    r = x - s.center
    keep = SVector(s.axis != 1, s.axis != 2, s.axis != 3)
    return _norm(r .* keep) - s.radius
end

@inline sdf(s::ShapeUnion{D}, x::SVector{D}) where {D} = min(sdf(s.a, x), sdf(s.b, x))
@inline sdf(s::ShapeIntersection{D}, x::SVector{D}) where {D} = max(sdf(s.a, x), sdf(s.b, x))
@inline sdf(s::ShapeDifference{D}, x::SVector{D}) where {D} = max(sdf(s.a, x), -sdf(s.b, x))
@inline sdf(s::ShapeComplement{D}, x::SVector{D}) where {D} = -sdf(s.a, x)

"""
    solid_mask(shape, grid) -> Array{Bool,D}

格子の各節点が固体かどうか。節点の位置(セルの中心)で `sdf < 0` なら固体とする。
`Simulation(...; solid = mask)` にそのまま渡せる。
"""
function solid_mask(shape::AbstractShape{D}, grid::Grid{D}) where {D}
    mask = Array{Bool,D}(undef, grid.dims)
    for I in CartesianIndices(grid.dims)
        mask[I] = sdf(shape, position(grid, I)) < 0
    end
    return mask
end

"""
    wall_distance(shape, x, c, spacing)

流体側の点 `x` から方向 `c`(格子の速度、整数の `SVector`)へ1リンク進む間に、形状の表面と
交わる位置の割合 `q`。リンクは `x` から `x + c * spacing` までで、交点は
`x + q * c * spacing` にある。補間bounce-backに使う。

# 規約
- 始点が流体側(`sdf ≥ 0`)、終点が固体側(`sdf < 0`)のときに交わるとみなし、`0 < q ≤ 1` を返す。
  これは `solid_mask` の固体の判定と一致する。
- それ以外(交わらない、始点が固体の中、`c` が零)では `2` を返す。交わるかどうかは `q ≤ 1` で判定する。
- 戻り値の型は常に `x` の要素型と `spacing` を昇格した浮動小数点型 `T`。

交点は二分法で求めるので、合成した形状のように `sdf` が厳密な距離でなくてもよい。
リンクの両端の符号だけを見るので、両端がともに流体側なら、途中で1リンクより薄い形状を
横切っていても交わらない扱いになる。交点が複数あるときは、そのどれか1つに収束する。
"""
function wall_distance(shape::AbstractShape{D}, x::SVector{D,<:Real}, c::SVector{D,<:Integer},
                       spacing::Real) where {D}
    T = float(promote_type(eltype(x), typeof(spacing)))
    x0 = SVector{D,T}(x)
    link = SVector{D,T}(c) * T(spacing)
    (sdf(shape, x0) >= 0 && sdf(shape, x0 + link) < 0) || return T(2)
    ## 不変条件: lo は流体側、hi は固体側。区間が浮動小数点の分解能に達したら止まる。
    lo, hi = zero(T), one(T)
    for _ in 1:precision(T)
        mid = (lo + hi) / 2
        (lo < mid < hi) || break
        if sdf(shape, x0 + mid * link) < 0
            hi = mid
        else
            lo = mid
        end
    end
    return hi
end

export AbstractShape, Sphere, Box, HalfSpace, Cylinder
export sdf, solid_mask, wall_distance
