# 格子と物理座標の対応。形状(SDFやメッシュ)は物理座標で与え、ここを通して節点に落とす。

"""
    Grid(dims; origin = (0, ...), spacing = 1)

節点数 `dims` の一様な格子。節点 `I` はセルの中心

    x = origin + (I - 1/2) * spacing

にあり、領域全体は `origin` から `origin + dims * spacing` までを占める。
halfway bounce-backの壁は固体節点と流体節点の中間、つまりセルの面にある。
"""
struct Grid{D,T<:AbstractFloat}
    dims::NTuple{D,Int}
    origin::SVector{D,T}
    spacing::T
end

function Grid(dims; origin = ntuple(_ -> 0.0, length(dims)), spacing = 1.0)
    D = length(dims)
    length(origin) == D || throw(ArgumentError("origin の長さは dims と同じ $D にしてください"))
    T = float(promote_type(typeof(spacing), map(typeof, Tuple(origin))...))
    isfinite(spacing) && spacing > 0 || throw(ArgumentError("spacing は正の有限の数にしてください: $spacing"))
    return Grid{D,T}(ntuple(d -> Int(dims[d]), D), SVector{D,T}(Tuple(origin)), T(spacing))
end

Base.size(g::Grid) = g.dims
Base.size(g::Grid, d::Integer) = g.dims[d]

"""
    position(grid, I)

節点 `I`(`CartesianIndex` か添字のタプル)の物理座標。
"""
@inline position(g::Grid{D,T}, I::CartesianIndex{D}) where {D,T} = position(g, Tuple(I))
@inline position(g::Grid{D,T}, I::NTuple{D,Integer}) where {D,T} =
    g.origin + (SVector{D,T}(I) .- T(1) / 2) .* g.spacing

export Grid
