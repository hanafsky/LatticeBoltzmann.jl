# 格子のリンクと三角形メッシュの交差。補間bounce-backの壁までの距離をメッシュから求める。
#
# 総当たりを避けるため、三角形を格子のセルに振り分けておく。節点 I から隣 J へのリンク(線分)は
# I と J のセル(節点を中心とする一辺 h の立方体)の中だけを通るので、その2つのセルに
# かかる三角形だけを調べればよい。振り分けは、壁に面したセルに限る。

"""
    segment_triangle(o, d, a, b, c)

線分 `o + t d`(`0 ≤ t ≤ 1`)と三角形 `a b c` の交点の `t`。交わらなければ `Inf`。
辺や頂点をかすめる線分を取りこぼさないよう、わずかに広げて判定する(Möller-Trumbore法)。
`t` の許容幅は、単精度の格子やメッシュで節点がちょうど面の上に来る場合の丸め誤差
(リンクの長さの 1e-7 程度)より大きく取る。
"""
@inline function segment_triangle(o::SVector{3,Float64}, d::SVector{3,Float64},
                                  a::SVector{3,Float64}, b::SVector{3,Float64},
                                  c::SVector{3,Float64})
    tol, ttol = 1e-9, 1e-5
    e1, e2 = b - a, c - a
    p = _cross(d, e2)
    det = sdot(e1, p)
    ## 線分が三角形の面に平行(または三角形がつぶれている)
    abs(det) <= 1e-14 * sqrt(sdot(e1, e1) * sdot(e2, e2) * sdot(d, d)) && return Inf
    s = o - a
    u = sdot(s, p) / det
    (u < -tol || u > 1 + tol) && return Inf
    r = _cross(s, e1)
    v = sdot(d, r) / det
    (v < -tol || u + v > 1 + tol) && return Inf
    t = sdot(e2, r) / det
    (t < -ttol || t > 1 + ttol) && return Inf
    return clamp(t, 0.0, 1.0)
end

"""
    MeshLinks(mesh, grid, solid)

メッシュとリンクの交差を求めるための索引。`solid` は固体節点を示す配列で、固体と流体が
隣り合うセルにだけ三角形を振り分ける。

`links(I, c)` は、節点 `I` から方向 `c` へ1リンク進む間にメッシュの面と最初に交わる位置の割合
(`0`〜`1`)を返す。交わらなければ `2`。領域の端を越えるリンクは周期で折り返し、反対側の端に
あるメッシュの面と交わる。
"""
struct MeshLinks{G<:Grid{3}}
    triangles::Vector{NTuple{3,SVector{3,Float64}}}
    bins::Dict{Int,Vector{Int32}}
    grid::G
end

function MeshLinks(mesh::TriangleMesh, grid::Grid{3}, solid::AbstractArray{Bool,3})
    dims = size(grid)
    size(solid) == dims ||
        throw(ArgumentError("solid の大きさ $(size(solid)) が格子 $dims と一致しません"))
    origin, h = SVector{3,Float64}(grid.origin), Float64(grid.spacing)
    triangles = [ntuple(k -> SVector{3,Float64}(mesh.vertices[f[k]]), 3) for f in mesh.faces]
    ## 壁に面したセル: 周囲3×3×3に、固体かどうかが自分と違う節点がある
    R = CartesianIndices(solid)
    near = falses(dims)
    one3 = CartesianIndex(1, 1, 1)
    for I in R
        s = solid[I]
        ## 領域の端は周期で折り返す(simulation.jl のリンクと同じ)
        for O in -one3:one3
            if solid[CartesianIndex(mod1.(Tuple(I + O), dims))] != s
                near[I] = true
                break
            end
        end
    end
    bins = Dict{Int,Vector{Int32}}()
    L = LinearIndices(solid)
    pad = 1e-9
    for (k, (a, b, c)) in enumerate(triangles)
        lo = (min.(a, b, c) .- origin) ./ h
        hi = (max.(a, b, c) .- origin) ./ h
        ## セル i は [i-1, i] を占める。境目に乗る三角形は両側のセルに入れる
        r = ntuple(3) do d
            max(1, floor(Int, lo[d] - pad) + 1):min(dims[d], floor(Int, hi[d] + pad) + 1)
        end
        for I in CartesianIndices(r)
            near[I] && push!(get!(() -> Int32[], bins, L[I]), Int32(k))
        end
    end
    return MeshLinks(triangles, bins, grid)
end

function (m::MeshLinks)(I::CartesianIndex{3}, c::SVector{3,<:Integer})
    dims = size(m.grid)
    h = Float64(m.grid.spacing)
    ## 節点の座標は、ボクセル化(solid_mask)と同じく格子の精度で求める
    o = SVector{3,Float64}(position(m.grid, I))
    d = SVector{3,Float64}(c) .* h
    t = _first_hit(m, I, o, d, Inf)
    ## 隣のセル。領域の外に出たら周期で折り返し、線分のほうを領域の大きさだけずらす
    J = Tuple(I) .+ Tuple(c)
    Jw = mod1.(J, dims)
    shift = SVector{3,Float64}(Jw .- J) .* h
    t = _first_hit(m, CartesianIndex(Jw), o + shift, d, t)
    return isfinite(t) ? t : 2.0
end

function _first_hit(m::MeshLinks, I::CartesianIndex{3}, o, d, t)
    list = get(m.bins, LinearIndices(size(m.grid))[I], nothing)
    list === nothing && return t
    for k in list
        a, b, c = m.triangles[k]
        t = min(t, segment_triangle(o, d, a, b, c))
    end
    return t
end

# 壁までの距離を返す関数を作る(simulation.jl の `_wall_distances` が使う)。
# 返す関数は `(I, x, c)` を受け、節点 `I`(位置 `x`)から方向 `c` のリンクについて距離の割合を返す。
_link_caster(shape::AbstractShape, grid::Grid, solid) =
    (I, x, c) -> wall_distance(shape, x, c, grid.spacing)

function _link_caster(mesh::TriangleMesh, grid::Grid{3}, solid)
    links = MeshLinks(mesh, grid, solid)
    return (I, x, c) -> links(I, c)
end

_link_caster(g::CADGeometry, grid::Grid{3}, solid) = _link_caster(g.mesh, grid, solid)
