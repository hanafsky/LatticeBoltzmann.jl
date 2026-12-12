# 三角形メッシュ(STL)の読み書きと、格子へのボクセル化。
# 外部パッケージには頼らず、バイナリSTLとASCII STLを自前で読む。

"""
    TriangleMesh(vertices, faces)
    TriangleMesh(triangles)

三角形メッシュ。`vertices` は頂点座標、`faces` は頂点番号の3つ組で、外から見て反時計回りを表とする。
`triangles`(3頂点の組の配列)から作ると、座標が完全に一致する頂点を1つにまとめる。
辺の共有は頂点番号で判定するので、水密性の検査にはまとめた形が必要になる。
"""
struct TriangleMesh{T<:AbstractFloat}
    vertices::Vector{SVector{3,T}}
    faces::Vector{NTuple{3,Int}}

    function TriangleMesh{T}(vertices, faces) where {T<:AbstractFloat}
        vs = convert(Vector{SVector{3,T}}, vertices)
        fs = convert(Vector{NTuple{3,Int}}, faces)
        all(x -> all(isfinite, x), vs) ||
            throw(ArgumentError("頂点座標に NaN か Inf が含まれています"))
        nv = length(vs)
        all(f -> all(i -> 1 <= i <= nv, f), fs) ||
            throw(ArgumentError("面の頂点番号は 1 から $nv の範囲にしてください"))
        return new{T}(vs, fs)
    end
end

TriangleMesh(vertices::AbstractVector{SVector{3,T}}, faces) where {T<:AbstractFloat} =
    TriangleMesh{T}(vertices, faces)

function TriangleMesh(triangles::AbstractVector{NTuple{3,SVector{3,T}}}) where {T<:AbstractFloat}
    index = Dict{SVector{3,T},Int}()
    vertices = SVector{3,T}[]
    faces = NTuple{3,Int}[]
    sizehint!(faces, length(triangles))
    for tri in triangles
        push!(faces, map(tri) do x
            ## -0.0 と 0.0 を同じ頂点として扱う
            key = x .+ zero(T)
            get!(index, key) do
                push!(vertices, key)
                length(vertices)
            end
        end)
    end
    return TriangleMesh{T}(vertices, faces)
end

Base.show(io::IO, m::TriangleMesh{T}) where {T} =
    print(io, "TriangleMesh{$T}(頂点 $(length(m.vertices))、面 $(length(m.faces)))")

@inline _triangle(m::TriangleMesh, f::NTuple{3,Int}) =
    (m.vertices[f[1]], m.vertices[f[2]], m.vertices[f[3]])

@inline _cross(a::SVector{3}, b::SVector{3}) =
    SVector(a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])
@inline _dot(a::SVector{3}, b::SVector{3}) = a[1] * b[1] + a[2] * b[2] + a[3] * b[3]

# ---------------------------------------------------------------------------------------
# 読み込み
# ---------------------------------------------------------------------------------------

"""
    read_stl(path; T = Float64)

STLファイルを読んで [`TriangleMesh`](@ref) を返す。バイナリとASCIIを自動で判別する。
ファイルの大きさが `84 + 50n`(n はヘッダーの三角形数)に一致すればバイナリ、そうでなく
`solid` で始まるテキストならASCIIとする。`solid` で始まるバイナリも正しく読める。
座標が完全に一致する頂点は1つにまとめる。法線は読み捨て、面の向きは頂点の順序で決める。
"""
function read_stl(path::AbstractString; T::Type{<:AbstractFloat} = Float64)
    isfile(path) || throw(ArgumentError("STLファイルが見つかりません: $path"))
    data = read(path)
    len = length(data)
    n = len >= 84 ? Int(_u32(data, 81)) : -1
    triangles = if n >= 0 && len == 84 + 50n
        _read_binary_stl(data, n, path, T)
    elseif _looks_ascii(data)
        _read_ascii_stl(String(data), path, T)
    elseif len < 84
        throw(ArgumentError("STLとして読めません: $path ($len バイト。バイナリSTLには" *
                            "84バイト以上が必要で、ASCII STLなら `solid` で始まります)"))
    else
        throw(ArgumentError("STLとして読めません: $path (バイナリSTLとしてはヘッダーの三角形数 $n " *
                            "から $(84 + 50n) バイトのはずが $len バイトで、ASCII STLでもありません。" *
                            "ファイルが途中で切れている可能性があります)"))
    end
    return TriangleMesh(triangles)
end

# バイト順によらず little endian として読む
@inline _u32(data, o) = UInt32(data[o]) | UInt32(data[o+1]) << 8 | UInt32(data[o+2]) << 16 |
                        UInt32(data[o+3]) << 24
@inline _f32(data, o) = reinterpret(Float32, _u32(data, o))

function _looks_ascii(data)
    i = findfirst(b -> !(b in (0x20, 0x09, 0x0a, 0x0d)), data)
    i === nothing && return false
    length(data) >= i + 4 || return false
    lowercase(String(data[i:i+4])) == "solid" || return false
    return !any(iszero, data) && isvalid(String, data)
end

function _read_binary_stl(data, n, path, ::Type{T}) where {T}
    triangles = Vector{NTuple{3,SVector{3,T}}}(undef, n)
    for t in 1:n
        ## 三角形1つは 法線12 + 頂点36 + 属性2 バイト
        o = 84 + 50 * (t - 1) + 13
        tri = ntuple(3) do p
            x = SVector(_f32(data, o + 12 * (p - 1)), _f32(data, o + 12 * (p - 1) + 4),
                        _f32(data, o + 12 * (p - 1) + 8))
            all(isfinite, x) ||
                throw(ArgumentError("$path: $t 番目の三角形の座標に NaN か Inf があります"))
            SVector{3,T}(x)
        end
        triangles[t] = tri
    end
    return triangles
end

function _read_ascii_stl(text, path, ::Type{T}) where {T}
    triangles = NTuple{3,SVector{3,T}}[]
    corners = SVector{3,T}[]
    xyz = zeros(Float64, 3)
    need = 0            # 今の vertex で残っている数値の個数
    infacet = false
    closed = false      # endsolid で閉じているか
    fail(lineno, msg) = throw(ArgumentError("$path: $lineno 行目: $msg"))
    lineno = 0
    for line in eachline(IOBuffer(text))
        lineno += 1
        first_token = true
        for tok in eachsplit(line)
            if need > 0
                x = tryparse(Float64, tok)
                (x === nothing || !isfinite(x)) && fail(lineno, "座標として読めません: \"$tok\"")
                xyz[4-need] = x
                need -= 1
                need == 0 && push!(corners, SVector{3,T}(xyz[1], xyz[2], xyz[3]))
                first_token = false
                continue
            end
            key = lowercase(tok)
            if first_token && (key == "solid" || key == "endsolid")
                infacet && fail(lineno, "facet が endfacet で閉じられていません")
                closed = key == "endsolid"
                break   # 残りは名前なので読み飛ばす
            elseif key == "facet"
                infacet && fail(lineno, "facet が endfacet で閉じられていません")
                infacet = true
                empty!(corners)
            elseif key == "vertex"
                infacet || fail(lineno, "facet の外に vertex があります")
                need = 3
            elseif key == "endfacet"
                infacet || fail(lineno, "対応する facet のない endfacet です")
                length(corners) == 3 ||
                    fail(lineno, "facet の頂点が $(length(corners)) 個です(3個必要)")
                push!(triangles, (corners[1], corners[2], corners[3]))
                infacet = false
            end
            first_token = false
        end
    end
    (need > 0 || infacet) && fail(lineno, "facet の途中でファイルが終わっています")
    closed || fail(lineno, "endsolid がありません。ファイルが途中で切れている可能性があります")
    isempty(triangles) && throw(ArgumentError("$path: facet が1つもありません"))
    return triangles
end

# ---------------------------------------------------------------------------------------
# 書き出し
# ---------------------------------------------------------------------------------------

"""
    write_stl(path, mesh; ascii = false, header = "LatticeBoltzmann.jl")

メッシュをSTLに書き出す。既定はバイナリで、座標は `Float32` に丸められる。
`ascii = true` ならASCIIで、座標を元の精度のまま書く。
"""
function write_stl(path::AbstractString, mesh::TriangleMesh; ascii::Bool = false,
                   header::AbstractString = "LatticeBoltzmann.jl")
    io = IOBuffer()
    ascii ? _write_ascii_stl(io, mesh, header) : _write_binary_stl(io, mesh, header)
    write(path, take!(io))
    return path
end

function _unit_normal(a, b, c)
    n = _cross(b - a, c - a)
    len = sqrt(_dot(n, n))
    return len > 0 && isfinite(len) ? n / len : zero(n)
end

function _write_binary_stl(io, mesh, header)
    n = length(mesh.faces)
    n <= typemax(UInt32) || throw(ArgumentError("三角形が多すぎてバイナリSTLに書けません"))
    bytes = zeros(UInt8, 80)
    src = codeunits(header)
    copyto!(bytes, 1, src, 1, min(80, length(src)))
    write(io, bytes)
    write(io, htol(UInt32(n)))
    for f in mesh.faces
        tri = map(SVector{3,Float32}, _triangle(mesh, f))
        all(x -> all(isfinite, x), tri) ||
            throw(ArgumentError("座標が Float32 の範囲を超えています"))
        for x in (_unit_normal(tri...), tri...), c in x
            write(io, htol(c))
        end
        write(io, htol(UInt16(0)))
    end
    return nothing
end

function _write_ascii_stl(io, mesh, header)
    name = replace(header, r"\s+" => "_")
    println(io, "solid ", name)
    for f in mesh.faces
        a, b, c = _triangle(mesh, f)
        n = _unit_normal(a, b, c)
        println(io, "  facet normal ", n[1], " ", n[2], " ", n[3])
        println(io, "    outer loop")
        for x in (a, b, c)
            println(io, "      vertex ", x[1], " ", x[2], " ", x[3])
        end
        println(io, "    endloop")
        println(io, "  endfacet")
    end
    println(io, "endsolid ", name)
    return nothing
end

# ---------------------------------------------------------------------------------------
# メッシュの検査
# ---------------------------------------------------------------------------------------

"""
    iswatertight(mesh)

メッシュが閉じていて向きが揃っているか。すべての辺が、ちょうど2つの三角形に逆向きで
共有されていれば `true`。穴、向きが反転した面、3枚以上が集まる辺があれば `false`。
同じ頂点番号を2度使う、つぶれた面は無視する。自己交差は調べない。
"""
function iswatertight(mesh::TriangleMesh)
    edges = Set{Tuple{Int,Int}}()
    sizehint!(edges, 3 * length(mesh.faces))
    for (a, b, c) in mesh.faces
        (a == b || b == c || c == a) && continue
        for e in ((a, b), (b, c), (c, a))
            ## 同じ向きの辺が2度出るのは、向きの不揃いか3枚以上の共有
            e in edges && return false
            push!(edges, e)
        end
    end
    isempty(edges) && return false
    return all(e -> (e[2], e[1]) in edges, edges)
end

"""
    volume(mesh)

メッシュが囲む体積。面が外向きなら正、内向きなら負になる。閉じたメッシュでだけ意味を持つ。
"""
function volume(mesh::TriangleMesh{T}) where {T}
    isempty(mesh.faces) && return zero(T)
    ## 桁落ちを抑えるため、最初の頂点を基準にした四面体の和をとる
    o = mesh.vertices[mesh.faces[1][1]]
    s = zero(T)
    for f in mesh.faces
        a, b, c = _triangle(mesh, f)
        s += _dot(a - o, _cross(b - o, c - o))
    end
    return s / 6
end

"""
    bounding_box(mesh) -> (lo, hi)

メッシュを囲む、軸に沿った直方体の最小の角と最大の角。
"""
function bounding_box(mesh::TriangleMesh)
    isempty(mesh.vertices) && throw(ArgumentError("頂点のないメッシュです"))
    return reduce((a, b) -> min.(a, b), mesh.vertices), reduce((a, b) -> max.(a, b), mesh.vertices)
end

# ---------------------------------------------------------------------------------------
# ボクセル化
#
# 節点を通る軸方向の直線(列)とメッシュの交点を数え、節点より手前の交点が奇数個なら内側とする。
# 直線が頂点や辺を通る場合や、節点が面に乗る場合は、節点を
#
#     (x + ε, y + ε², z + ε³)   (ε は無限小の正の数)
#
# にずらしたものとして判定する。実際にずらすのではなく、比較の等号の扱いで同じ結果を得る。
# ずらし方が物理座標の軸で決まっているので、どの軸の直線で数えても同じ結果になる。
# 例えば節点に角を置いた直方体 [lo, hi] は、各軸で lo ≤ x < hi の節点が内側になる。
#
# 列に垂直な面を (u, v)、列の方向を w とする(u < v)。面への射影の中での内外判定は
# +u 方向への半直線と辺の交差の偶奇で行う。
#
#   - 辺 (a, b) が行 v = p_v をまたぐ ⇔ (a_v ≤ p_v) ≠ (b_v ≤ p_v)
#   - またぐ辺を a_v < b_v に並べ、(b_u - a_u)(p_v - a_v) - (p_u - a_u)(b_v - a_v) > 0 なら交差
#
# 辺ごとの判定は端点の座標だけで決まり、その辺を共有する2つの三角形で必ず同じになる。
# したがって水密なメッシュでは、丸め誤差があっても1つの列の交点は必ず偶数個になり、
# 列全体が誤って固体になることはない。
# ---------------------------------------------------------------------------------------

function solid_mask end

"""
    solid_mask(mesh::TriangleMesh, grid::Grid{3}; axis = 3, allow_open = false) -> Array{Bool,3}

メッシュの内側にある節点を `true` とする配列。節点は `position(grid, I)`(セルの中心)にある。
`axis` 方向の直線とメッシュの交点の偶奇で判定する。水密なメッシュなら結果は `axis` によらない。
面にちょうど乗る節点は、各軸の正の向きに無限小だけずらして判定する。

水密でないメッシュはエラーにする。`allow_open = true` で検査を省けるが、
穴を通る列では結果が `axis` に依存し、列の先まで固体になることがある。
"""
function solid_mask(mesh::TriangleMesh{Tm}, grid::Grid{3,Tg}; axis::Integer = 3,
                    allow_open::Bool = false) where {Tm,Tg}
    axis in 1:3 || throw(ArgumentError("axis は 1, 2, 3 のいずれかにしてください"))
    allow_open || iswatertight(mesh) ||
        throw(ArgumentError("メッシュが水密ではありません(穴があるか、面の向きが揃っていません)。" *
                            "そのままボクセル化するには allow_open = true を指定してください"))
    P = promote_type(Tm, Tg)
    w = Int(axis)
    u, v = w == 1 ? (2, 3) : w == 2 ? (1, 3) : (1, 2)
    mask = fill(false, grid.dims)
    _mark_crossings!(mask, mesh, SVector{3,P}(grid.origin), P(grid.spacing), u, v, w)
    ## 交点の印を列に沿って積算すると、手前の交点数の偶奇になる
    step = CartesianIndex(ntuple(d -> Int(d == w), 3))
    @inbounds for I in CartesianIndices(mask)
        I[w] > 1 && (mask[I] ⊻= mask[I-step])
    end
    return mask
end

# 節点の座標。`position(grid, I)` と同じ式
@inline _node(o::P, h::P, i::Int) where {P} = o + (P(i) - P(1) / 2) * h

# 実数の見積もりを 0:n の整数に丸める。NaN は 0 になる
@inline _guess(x, n::Int) = x >= n ? n : x > 0 ? floor(Int, x) : 0

# 1:n の節点のうち、座標が x より小さいものの個数
function _count_below(x::P, o::P, h::P, n::Int) where {P}
    c = _guess((x - o) / h + P(1) / 2, n)
    while c < n && _node(o, h, c + 1) < x
        c += 1
    end
    while c > 0 && !(_node(o, h, c) < x)
        c -= 1
    end
    return c
end

# 行 p_v をまたぐ辺 (a, b)(a_v < b_v)について、+u 方向の半直線が辺と交わる列の個数。
# 交わる列は 1:c で、判定は p_u について単調
function _count_crossing(au::P, av::P, bu::P, bv::P, pv::P, o::P, h::P, n::Int) where {P}
    du, dv, t = bu - au, bv - av, pv - av
    crosses(i) = du * t - (_node(o, h, i) - au) * dv > 0
    c = _guess((au + du * t / dv - o) / h + P(1) / 2, n)
    while c < n && crosses(c + 1)
        c += 1
    end
    while c > 0 && !crosses(c)
        c -= 1
    end
    return c
end

# 三角形と列の交点より手前(交点と同じか小さい w)にある節点の個数。
# `g` は節点から見た三角形の平面の符号付き距離に比例し、0 のときは `tie` で決める。
# 射影がつぶれた三角形でも交点が三角形の w の範囲から出ないようにしておく
function _count_before(base::P, nw::P, aw::P, wmin::P, wmax::P, tie::Bool, o::P, h::P,
                       n::Int) where {P}
    s = sign(nw)
    function after(k)
        wk = _node(o, h, k)
        wk > wmax && return true
        (wk < wmin || iszero(s)) && return false
        g = (base + nw * (wk - aw)) * s
        return g > 0 || (iszero(g) && tie)
    end
    c = _count_below(iszero(s) ? wmax : aw - base / nw, o, h, n)
    while c < n && !after(c + 1)
        c += 1
    end
    while c > 0 && after(c)
        c -= 1
    end
    return c
end

@inline _index(w::Int, i::Int, j::Int, k::Int) =
    w == 1 ? CartesianIndex(k, i, j) : w == 2 ? CartesianIndex(i, k, j) : CartesianIndex(i, j, k)

# 三角形ごとに、射影が覆う列だけをたどって交点の位置に印をつける。
function _mark_crossings!(mask::Array{Bool,3}, mesh::TriangleMesh, origin::SVector{3,P}, h::P,
                          u::Int, v::Int, w::Int) where {P}
    nu, nv, nw = size(mask, u), size(mask, v), size(mask, w)
    ou, ov, ow = origin[u], origin[v], origin[w]
    ## 頂点ごとに、それより下にある行の個数。行 j が辺をまたぐのは、両端でこの値が j の前後に分かれるとき
    rows = [_count_below(P(x[v]), ov, h, nv) for x in mesh.vertices]
    @inbounds for f in mesh.faces
        r = (rows[f[1]], rows[f[2]], rows[f[3]])
        jlo, jhi = min(r...) + 1, max(r...)
        jlo > jhi && continue
        x = map(SVector{3,P}, _triangle(mesh, f))
        a = x[1]
        normal = _cross(x[2] - a, x[3] - a)
        ## 節点が平面に乗るときは (ε, ε², ε³) だけずらした側にあるとみなす
        lead = !iszero(normal[1]) ? normal[1] : !iszero(normal[2]) ? normal[2] : normal[3]
        tie = lead * normal[w] > 0
        wmin, wmax = min(x[1][w], x[2][w], x[3][w]), max(x[1][w], x[2][w], x[3][w])
        for j in jlo:jhi
            pv = _node(ov, h, j)
            ## 行をまたぐ辺は必ず2本で、その間の列が三角形の中
            c1 = c2 = -1
            for e in 1:3
                p, q = e, e == 3 ? 1 : e + 1
                r[p] > r[q] && ((p, q) = (q, p))
                r[p] < j <= r[q] || continue
                c = _count_crossing(x[p][u], x[p][v], x[q][u], x[q][v], pv, ou, h, nu)
                c1 < 0 ? (c1 = c) : (c2 = c)
            end
            c2 < 0 && continue
            for i in min(c1, c2)+1:max(c1, c2)
                pu = _node(ou, h, i)
                base = normal[u] * (pu - a[u]) + normal[v] * (pv - a[v])
                k = _count_before(base, normal[w], a[w], wmin, wmax, tie, ow, h, nw) + 1
                k <= nw && (mask[_index(w, i, j, k)] ⊻= true)
            end
        end
    end
    return mask
end

export TriangleMesh, read_stl, write_stl, iswatertight, volume, bounding_box, solid_mask
