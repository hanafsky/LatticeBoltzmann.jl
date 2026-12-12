# CADから受け渡された形状(領域別のSTLと geom.json)。形式は docs/geom_json.md。
# 書き出す側は python/lbm_export.py(build123d)。

import JSON

"""
    Region

境界の領域。`name` と種別 `kind`(`:wall`、`:inlet`、`:outlet`)、その領域の三角形 `mesh`
(単独では閉じていない)を持つ。領域全体が1枚の平面に載っていれば、`plane` に平面上の点と
外向きの単位法線が入る(なければ `nothing`)。
"""
struct Region{T<:AbstractFloat}
    name::String
    kind::Symbol
    mesh::TriangleMesh{T}
    plane::Union{Nothing,Tuple{SVector{3,T},SVector{3,T}}}
    lo::SVector{3,T}
    hi::SVector{3,T}
end

"""
    CADGeometry

`read_geometry` が返す形状。`regions` が領域の一覧、`mesh` が全領域を合わせた閉曲面。
`interior` は閉曲面の内側が流体(`:fluid`)か固体(`:solid`)か。座標はファイルの単位のままで、
`unit_to_m` を掛けるとメートルになる。
"""
struct CADGeometry{T<:AbstractFloat}
    name::String
    unit::String
    unit_to_m::Float64
    interior::Symbol
    regions::Vector{Region{T}}
    mesh::TriangleMesh{T}
    lo::SVector{3,T}
    hi::SVector{3,T}
end

function Base.show(io::IO, g::CADGeometry)
    print(io, "CADGeometry(", repr(g.name), ", ", length(g.mesh.faces), " triangles, interior = ",
          g.interior, ", regions = [", join((string(r.name, "::", r.kind) for r in g.regions), ", "), "])")
end

const _REGION_KINDS = ("wall", "inlet", "outlet")

_need(obj, key, where) = haskey(obj, key) ? obj[key] :
    throw(ArgumentError("geom.json: $where に必須のキー \"$key\" がありません"))

"""
    read_geometry(dir; T = Float64)

`dir` にある `geom.json` と領域別のSTLを読む。全領域を合わせたメッシュが水密でなければ
エラーにする。知らない `format_version` や領域の種別もエラーにする(知らないキーは無視する)。
"""
function read_geometry(dir::AbstractString; T::Type{<:AbstractFloat} = Float64)
    path = joinpath(dir, "geom.json")
    isfile(path) || throw(ArgumentError("geom.json がありません: $path"))
    meta = JSON.parsefile(path)
    _need(meta, "format", "最上位") == "lbm-geom" ||
        throw(ArgumentError("geom.json: format が \"lbm-geom\" ではありません"))
    version = _need(meta, "format_version", "最上位")
    version == 1 || throw(ArgumentError("geom.json: 形式のバージョン $version は読めません(対応は 1)"))
    interior = _need(meta, "interior", "最上位")
    interior in ("fluid", "solid") ||
        throw(ArgumentError("geom.json: interior は \"fluid\" か \"solid\" です: $interior"))

    regions = Region{T}[]
    triangles = NTuple{3,SVector{3,T}}[]
    for (k, r) in enumerate(_need(meta, "regions", "最上位"))
        where = "regions[$k]"
        name, kind = String(_need(r, "name", where)), String(_need(r, "kind", where))
        kind in _REGION_KINDS ||
            throw(ArgumentError("geom.json: 領域 $name の種別 \"$kind\" は扱えません"))
        file = String(_need(r, "file", where))
        (isabspath(file) || occursin("..", file)) &&
            throw(ArgumentError("geom.json: 領域 $name のファイル名が不正です: $file"))
        mesh = read_stl(joinpath(dir, file); T)
        isempty(mesh.faces) && throw(ArgumentError("領域 $name のSTLに三角形がありません"))
        plane = if haskey(r, "plane")
            p, n = _need(r["plane"], "point", where), _need(r["plane"], "normal", where)
            (SVector{3,T}(p...), SVector{3,T}(n...))
        else
            nothing
        end
        lo, hi = bounding_box(mesh)
        push!(regions, Region{T}(name, Symbol(kind), mesh, plane, lo, hi))
        append!(triangles, (ntuple(v -> mesh.vertices[f[v]], 3) for f in mesh.faces))
    end
    isempty(regions) && throw(ArgumentError("geom.json: 領域がありません"))
    allunique(lowercase(r.name) for r in regions) ||
        throw(ArgumentError("geom.json: 領域の名前が重複しています"))
    whole = TriangleMesh(triangles)
    iswatertight(whole) ||
        throw(ArgumentError("全領域を合わせたメッシュが水密ではありません: $dir"))
    lo, hi = bounding_box(whole)
    return CADGeometry{T}(String(get(meta, "name", "")), String(_need(meta, "unit", "最上位")),
                          Float64(_need(meta, "unit_to_m", "最上位")), Symbol(interior), regions,
                          whole, lo, hi)
end

"""
    Grid(geometry::CADGeometry; spacing, padding = 1)

形状のバウンディングボックスを覆う格子。下端をバウンディングボックスの下端に合わせ、
外側に `padding` 節点ぶんの余白を付ける。内側が流体の形状では、余白の節点は固体になり、
壁と開境界の外側を閉じる。
"""
function Grid(g::CADGeometry{T}; spacing::Real, padding::Integer = 1) where {T}
    spacing > 0 || throw(ArgumentError("spacing は正の数にしてください"))
    padding >= 0 || throw(ArgumentError("padding は0以上にしてください"))
    h = T(spacing)
    ## STLの座標は単精度なので、寸法が格子幅のちょうど整数倍でも、わずかに超えて見えることがある。
    ## 格子幅の1万分の1までの超過は丸め誤差とみなす
    n = ntuple(d -> max(1, ceil(Int, (g.hi[d] - g.lo[d]) / h - 1e-4)) + 2padding, 3)
    return Grid(n; origin = Tuple(g.lo .- padding * h), spacing = h)
end

"""
    solid_mask(geometry::CADGeometry, grid)

固体の節点。形状の内側が流体なら閉曲面の外側が、内側が固体なら内側が固体になる。
"""
function solid_mask(g::CADGeometry, grid::Grid{3}; kwargs...)
    inside = solid_mask(g.mesh, grid; kwargs...)
    return g.interior === :fluid ? .!inside : inside
end

"""
    region(geometry, name)

名前で領域を引く(大文字小文字は区別しない)。
"""
function region(g::CADGeometry, name::AbstractString)
    k = findfirst(r -> lowercase(r.name) == lowercase(name), g.regions)
    k === nothing && throw(ArgumentError(
        "領域 \"$name\" はありません。あるのは: " * join((r.name for r in g.regions), ", ")))
    return g.regions[k]
end

"""
    region_nodes(geometry, grid, name)

平面の領域(流入・流出)に接する流体節点の `Bool` 配列。`Simulation` の `velocity_bc` や
`density_bc` で、開境界にする節点を選ぶのに使う。

領域の平面から内側へ1格子幅までにある、固体でない節点を選ぶ(節点はセルの中心にあるので、
開境界は平面から最大で1格子幅、格子を平面に合わせれば半格子幅だけ内側になる)。
領域は平面で、法線が座標軸に沿っていなければならない。内側が流体の形状でだけ使える。
"""
function region_nodes(g::CADGeometry{T}, grid::Grid{3}, name::AbstractString;
                      solid = solid_mask(g, grid)) where {T}
    g.interior === :fluid ||
        throw(ArgumentError("region_nodes は内側が流体の形状(interior = \"fluid\")でだけ使えます"))
    r = region(g, name)
    r.plane === nothing && throw(ArgumentError("領域 \"$name\" は平面ではありません"))
    p, n = r.plane
    axis = findfirst(d -> abs(abs(n[d]) - 1) < 1e-6, 1:3)
    axis === nothing && throw(ArgumentError(
        "領域 \"$name\" の法線 $(Tuple(n)) が座標軸に沿っていません"))
    h = grid.spacing
    nodes = falses(size(grid))
    for I in CartesianIndices(size(grid))
        solid[I] && continue
        x = position(grid, I)
        depth = -sdot(x - p, n)               # 平面から内側へ測った距離
        (0 < depth <= h * (1 + 1e-6)) || continue
        ## 平面のうち、この領域が占める範囲だけ
        all(d -> d == axis || r.lo[d] <= x[d] <= r.hi[d], 1:3) && (nodes[I] = true)
    end
    return nodes
end

export CADGeometry, Region, read_geometry, region, region_nodes
