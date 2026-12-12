# 領域分割と halo 交換(issue #44)。MPI に依存しない部分。
#
# 全体の格子を直交するブロックに分け、各ランクは自分のブロックに1層の halo を足した「局所の窓」を
# ふつうの `Simulation` として持つ(ImplicitGlobalGrid.jl 風の暗黙の全体格子)。カーネルには手を
# 入れない:
#
# - 局所の `Simulation` は窓全体(halo を含む)を `ndrange` にして、既存のカーネルでそのまま進める。
#   カーネルは「領域の端は周期」で書かれているので、halo の節点は窓の反対側を読んで意味のない値を
#   計算する。内部の節点が読むのは隣までなので、窓の端で折り返すことはない。
# - 内部の節点が halo から読むのは、halo の節点から内部へ向かう分布(面を横切る分布)だけ。それを
#   各ステップの前に、その節点を内部に持つランクから受け取って上書きする。D2Q9 なら面あたり 3 本、
#   D3Q19 なら 5 本、D3Q27 なら 9 本。
# - 固体のフラグと固体節点の壁の速度は、全体の添字で与えた関数から halo の節点でも求まるので
#   交換しない。初期化(非平衡部分を与える中心差分)も、内部の節点は halo の速度とフラグしか
#   使わないので、全体で組んだ場合と同じ値になる。
# - 分割しない軸には halo を付けない。その軸ではカーネルの周期の折り返しが、全体の周期そのもの。
#
# 辺と角: 軸ごとに順に交換する。後の軸の面は、先に交換した軸の halo の層まで含めて送る。
# 斜めに横切る分布(D2Q9 の (+1, +1) など)は、1つ目の軸の交換で隣の halo に入り、2つ目の軸の交換で
# 対角のランクに届く。対角の隣接ランクと直接やり取りする方式(2D で 8、3D で 26 の相手)より
# メッセージの数が少なく(2D で 4、3D で 6)、相手が自分自身になる場合(周期で分割数 1)も同じ
# 手順で扱える。代わりに軸の数だけ同期が直列に入る。
#
# 送る分布の置き場所は streaming の方式で決まる(`halo_slot`):
# - `TwoGrid`: 節点 y の方向 q の衝突後の分布は `f[y, q]`。
# - `EsotericPull`: 直前のステップの偶奇 P によって置き場所が変わる(esoteric.jl の
#   `esoteric_store!`)。奇数の方向 o は `f[y, P ? o : o-1]`、偶数の方向 e は受け手の節点
#   `x = y + c_e` の `f[x, P ? e : e+1]`。置き場所が受け手の側にあっても、送るのは「送り手側の
#   節点が出した、面を横切る分布」で、二格子pullと同じ組になる。halo の節点はカーネルの中で
#   内部の置き場所にも意味のない値を書くが、どの置き場所も1ステップに1つの節点しか触らない
#   ので、その節点の正しい値を受け取って上書きすれば済む。出した節点が固体なら、その置き場所は
#   受け手の流体節点が bounce-back に使っている(自分で書いた値が入っている)ので、上書きしない。

"""
    Decomposition

直交するブロック分割の、1つのランクの情報。

- `dims`: 全体の格子の寸法
- `procs`: 各軸の分割数
- `coords`: このランクのブロックの位置(0始まり)
- `lo`: このランクの最初の節点の、全体の添字
- `n`: このランクの節点数
- `halo`: 各軸の halo の幅(0 か 1)。分割しない軸は 0

寸法が分割数で割り切れないときは、前のブロックから順に1節点ずつ多く持つ。
"""
struct Decomposition{D}
    dims::NTuple{D,Int}
    procs::NTuple{D,Int}
    coords::NTuple{D,Int}
    lo::NTuple{D,Int}
    n::NTuple{D,Int}
    halo::NTuple{D,Int}
end

"""
    block_range(N, P, c)

`N` 節点を `P` 個のブロックに分けたときの、`c` 番目(0始まり)のブロックの全体の添字の範囲。
"""
function block_range(N::Integer, P::Integer, c::Integer)
    base, extra = divrem(N, P)
    lo = c * base + min(c, extra) + 1
    return lo:(lo + base - 1 + (c < extra))
end

function Decomposition(dims::NTuple{D,Int}, procs::NTuple{D,Int}, coords::NTuple{D,Int};
                       halo::Symbol = :split) where {D}
    halo in (:split, :all) || throw(ArgumentError("halo は :split か :all にしてください: $halo"))
    for d in 1:D
        1 <= procs[d] <= dims[d] || throw(ArgumentError(
            "軸 $d の分割数 $(procs[d]) は 1 以上、寸法 $(dims[d]) 以下にしてください"))
        0 <= coords[d] < procs[d] || throw(ArgumentError("軸 $d のブロックの位置 $(coords[d]) が範囲外です"))
    end
    r = ntuple(d -> block_range(dims[d], procs[d], coords[d]), Val(D))
    h = ntuple(d -> Int(halo === :all || procs[d] > 1), Val(D))
    return Decomposition{D}(dims, procs, coords, map(first, r), map(length, r), h)
end

# 局所の窓(halo を含む)の寸法
window_size(dec::Decomposition) = dec.n .+ 2 .* dec.halo
# 窓の中の内部の範囲
interior(dec::Decomposition{D}) where {D} =
    CartesianIndices(ntuple(d -> (1 + dec.halo[d]):(dec.n[d] + dec.halo[d]), Val(D)))

"""
    global_index(dec, I)

局所の窓の添字 `I` に対応する全体の添字。全体の端は周期で折り返す。
"""
@inline global_index(dec::Decomposition{D}, I::NTuple{D,Int}) where {D} =
    ntuple(d -> mod1(dec.lo[d] - dec.halo[d] + I[d] - 1, dec.dims[d]), Val(D))

# 全体の添字で与えられた関数・配列を、局所の窓の添字で呼べるようにしたもの。
struct GlobalIndexed{F,D}
    f::F
    dec::Decomposition{D}
end
(g::GlobalIndexed{F,D})(I::Vararg{Int,D}) where {F,D} = _at(g.f, CartesianIndex(global_index(g.dec, I)))

_localize(::Nothing, dec) = nothing
_localize(x::Number, dec) = x
_localize(x, dec) = GlobalIndexed(x, dec)

# 全体ではスポンジ層があるのに、このランクの窓では倍率がすべて 1 の場合にも、`LocalViscosity` を
# 使わせる印(倍率 1 の `scale_viscosity` は丸めで元の緩和率と一致しないことがあり、全体で組んだ
# 計算とビット一致しなくなる)。sponge.jl の `_viscosity_scale` が見る。
struct KeepUnitScale{F}
    f::F
end
_at(k::KeepUnitScale, I) = _at(k.f, I)
_keep_unit_scale(::KeepUnitScale) = true

"""
    LocalExchange()

1つのプロセスの中で halo を交換する相手(すべての隣が自分自身)。MPI を使わずに分割の仕組みを
確かめるためのもので、`DistributedSimulation(...; comm = LocalExchange(), halo = :all)` とすると、
全体を1ブロックのまま、周期の折り返しを halo の交換で置き換えた計算になる。
"""
struct LocalExchange end

# ---------------------------------------------------------------------------------------
# pack / unpack
# ---------------------------------------------------------------------------------------

"""
    HaloBuffers

軸ごとの送受信のバッファと、面の範囲。`send_minus[d]` は軸 `d` の負の側の隣へ送るもの、
`recv_minus[d]` は負の側の隣から届くもの。バッファはバックエンドの配列(KernelAbstractions で
確保)で持つ。halo の無い軸のバッファは長さ 0。
"""
struct HaloBuffers{D,M,V<:AbstractVector}
    send_minus::NTuple{D,V}
    send_plus::NTuple{D,V}
    recv_minus::NTuple{D,V}
    recv_plus::NTuple{D,V}
    ## 軸 d の正の向き(c_q[d] = +1)と負の向き(-1)の方向の番号
    up::NTuple{D,NTuple{M,Int}}
    down::NTuple{D,NTuple{M,Int}}
    ## 面の範囲の始まりと大きさ(軸 d の成分は使わない・1)
    face_lo::NTuple{D,NTuple{D,Int}}
    face_size::NTuple{D,NTuple{D,Int}}
end

# 軸 d の向き s(±1)に動く方向の番号。格子の対称性から、どの軸・向きでも同じ数になる。
function crossing_directions(lat::AbstractLattice{D,Q}, d::Int, s::Int) where {D,Q}
    c = velocities(lat)
    M = count(q -> c[q][d] == 1, 1:Q)
    v = [q for q in 1:Q if c[q][d] == s]
    return ntuple(m -> v[m], M)
end

function HaloBuffers(backend, ::Type{T}, lat::AbstractLattice{D}, dec::Decomposition{D}) where {T,D}
    sz = window_size(dec)
    up = ntuple(d -> crossing_directions(lat, d, 1), Val(D))
    down = ntuple(d -> crossing_directions(lat, d, -1), Val(D))
    M = length(up[1])
    ## 先に交換する軸(e < d)は halo を含めた全体、後の軸(e > d)は内部だけ
    face_lo = ntuple(d -> ntuple(e -> e < d ? 1 : 1 + dec.halo[e], Val(D)), Val(D))
    face_size = ntuple(d -> ntuple(e -> e == d ? 1 : e < d ? sz[e] : dec.n[e], Val(D)), Val(D))
    len = ntuple(d -> dec.halo[d] == 0 ? 0 : prod(face_size[d]) * M, Val(D))
    buf() = ntuple(d -> KA.zeros(backend, T, len[d]), Val(D))
    return HaloBuffers(buf(), buf(), buf(), buf(), up, down, face_lo, face_size)
end

# 面の上の節点。軸 d は層 `layer`、他の軸は面の範囲から。
@inline face_node(I::CartesianIndex, d::Int, layer::Int, flo::NTuple{D,Int}) where {D} =
    CartesianIndex(ntuple(e -> e == d ? layer : flo[e] + I[e] - 1, Val(D)))

# バッファの中の位置(面の節点が速く、方向が遅く変わる並び)
@inline function buffer_index(I::CartesianIndex, fsz::NTuple{D,Int}) where {D}
    k = I[D+1] - 1
    for e in D:-1:1
        k = k * fsz[e] + (I[e] - 1)
    end
    return k + 1
end

"""
    halo_slot(streaming, lattice, y, q, sz, halo, P)

節点 `y` が出した方向 `q` の衝突後の分布が、分布の配列のどこにあるか。`(節点, 成分, 有効か)` を返す。
`P` は直前のステップが奇数だったか。置き場所が窓の外(halo のある軸で窓をはみ出す)なら無効。
halo の無い軸では、カーネルと同じく周期で折り返す。
"""
@inline halo_slot(::TwoGrid, lat, y::CartesianIndex, q::Int, sz, halo, P::Bool) = (y, q, true)

@inline function halo_slot(::EsotericPull, lat::AbstractLattice{D}, y::CartesianIndex{D}, q::Int,
                           sz::NTuple{D,Int}, halo::NTuple{D,Int}, P::Bool) where {D}
    if iseven(q)
        ## 偶数の方向は受け手の節点 x = y + c_q に置かれている
        c = @inbounds velocities(lat)[q]
        x = ntuple(Val(D)) do e
            @inline
            k = y[e] + c[e]
            halo[e] == 0 ? ifelse(k < 1, sz[e], ifelse(k > sz[e], 1, k)) : k
        end
        valid = all(ntuple(e -> 1 <= x[e] <= sz[e], Val(D)))
        return CartesianIndex(x), ifelse(P, q, q + 1), valid
    else
        return y, ifelse(P, q, q - 1), true
    end
end

@inline function halo_pack!(buf, f, storage, lat, P::Bool, dirs, d::Int, layer::Int, flo::NTuple{D,Int}, fsz,
                            sz, halo, I::CartesianIndex) where {D}
    y = face_node(I, d, layer, flo)
    K, slot, valid = halo_slot(storage, lat, y, @inbounds(dirs[I[D+1]]), sz, halo, P)
    @inbounds buf[buffer_index(I, fsz)] = valid ? f[K, slot] : zero(eltype(buf))
    return nothing
end

@inline function halo_unpack!(f, buf, flags, storage, lat, P::Bool, dirs, d::Int, layer::Int,
                              flo::NTuple{D,Int}, fsz, sz, halo, I::CartesianIndex) where {D}
    y = face_node(I, d, layer, flo)
    K, slot, valid = halo_slot(storage, lat, y, @inbounds(dirs[I[D+1]]), sz, halo, P)
    ## 出した節点が固体なら、その置き場所は受け手の bounce-back のもの
    @inbounds if valid && flags[y] != SOLID
        f[K, slot] = buf[buffer_index(I, fsz)]
    end
    return nothing
end

@kernel inbounds = true function halo_pack_kernel!(buf, @Const(f), storage, lat, P, dirs, d, layer, flo,
                                                   fsz, sz, halo)
    I = @index(Global, Cartesian)
    halo_pack!(buf, f, storage, lat, P, dirs, d, layer, flo, fsz, sz, halo, I)
end

@kernel inbounds = true function halo_unpack_kernel!(f, @Const(buf), @Const(flags), storage, lat, P, dirs,
                                                     d, layer, flo, fsz, sz, halo)
    I = @index(Global, Cartesian)
    halo_unpack!(f, buf, flags, storage, lat, P, dirs, d, layer, flo, fsz, sz, halo, I)
end

# 軸 d の送るバッファを詰める。正の側へは最後の内部の層から c_q[d] = +1 の方向を、負の側へは
# 最初の内部の層から -1 の方向を送る。
function pack_axis!(hb::HaloBuffers{D,M}, f, sim::Simulation, dec::Decomposition{D}, d::Int,
                    P::Bool) where {D,M}
    kernel! = halo_pack_kernel!(sim.backend)
    sz, h = size(sim.flags), dec.halo
    nd = (hb.face_size[d]..., M)
    kernel!(hb.send_plus[d], f, sim.streaming, sim.lattice, P, hb.up[d], d, dec.n[d] + h[d],
            hb.face_lo[d], hb.face_size[d], sz, h; ndrange = nd)
    kernel!(hb.send_minus[d], f, sim.streaming, sim.lattice, P, hb.down[d], d, 1 + h[d],
            hb.face_lo[d], hb.face_size[d], sz, h; ndrange = nd)
    KA.synchronize(sim.backend)
    return nothing
end

# 届いたバッファを halo に書く。負の側の隣から届くのは、その隣が正の側へ送ったもの(+1 の方向)で、
# 出した節点は負の側の halo の層にある。
function unpack_axis!(hb::HaloBuffers{D,M}, f, sim::Simulation, dec::Decomposition{D}, d::Int,
                      P::Bool) where {D,M}
    kernel! = halo_unpack_kernel!(sim.backend)
    sz, h = size(sim.flags), dec.halo
    nd = (hb.face_size[d]..., M)
    kernel!(f, hb.recv_minus[d], sim.flags, sim.streaming, sim.lattice, P, hb.up[d], d, 1,
            hb.face_lo[d], hb.face_size[d], sz, h; ndrange = nd)
    kernel!(f, hb.recv_plus[d], sim.flags, sim.streaming, sim.lattice, P, hb.down[d], d, sz[d],
            hb.face_lo[d], hb.face_size[d], sz, h; ndrange = nd)
    KA.synchronize(sim.backend)
    return nothing
end

"""
    exchange!(comm, hb, d)

軸 `d` の送るバッファを隣へ送り、受けるバッファに受け取る。通信の方式ごとに定義する
(`LocalExchange` は本体、MPI は拡張 `LatticeBoltzmannMPIExt`)。
"""
function exchange!(::LocalExchange, hb::HaloBuffers, d::Int)
    copyto!(hb.recv_minus[d], hb.send_plus[d])
    copyto!(hb.recv_plus[d], hb.send_minus[d])
    return nothing
end

# 全ランクでの論理和(構築時だけ使う)
global_any(::LocalExchange, x::Bool) = x

# 通信の方式がバックエンドに対応しているか
check_backend(comm, backend) = nothing

# ---------------------------------------------------------------------------------------
# DistributedSimulation
# ---------------------------------------------------------------------------------------

"""
    DistributedSimulation(lattice, dims; comm, procs, collision, kwargs...)

全体の寸法 `dims` の計算を、直交するブロックに分けて複数のプロセスで進める。各ランクは自分の
ブロックに1層の halo を足した局所の `Simulation`(`dsim.sim`)を持ち、`step!` の各ステップの前に、
面を横切る分布だけを隣のランクと交換する。

MPI で使うには MPI.jl を読み込む(パッケージ拡張 `LatticeBoltzmannMPIExt`):

```julia
using MPI, LatticeBoltzmann
MPI.Init()
dsim = DistributedSimulation(D2Q9(), (256, 128); collision = TRT(ν = 0.02),
                             solid = (i, j) -> j == 1 || j == 128, force = (1e-6, 0))
step!(dsim, 1000)
u = gather(velocity, dsim)   # ランク 0 では全体の配列、他のランクでは nothing
```

```
mpiexec -n 4 julia --project script.jl
```

# キーワード引数
- `comm`: 通信の相手。MPI.jl を読み込んでいれば既定は `MPI.COMM_WORLD`。`LocalExchange()` は
  1プロセスの中での交換(確認用)
- `procs`: 各軸の分割数。既定は `MPI.Dims_create` で決める。積がランク数と一致すること
- `halo = :split`: halo を付ける軸。`:split` は分割する軸だけ、`:all` はすべての軸
  (分割数 1 の軸では自分自身と交換する。確認用)
- その他は `Simulation` と同じ: `collision`、`T`、`backend`、`streaming`、`force`、`solid`、
  `wall_velocity`、`density`、`velocity`、`nonequilibrium`、`sponge`

`solid`、`velocity`、`density`、`wall_velocity`、`sponge` の関数は**全体の添字**で呼ばれる。配列で
与える場合は全体の寸法の配列を各ランクに渡す。

対応していないもの(`ArgumentError` になる): 開境界(`velocity_bc`、`density_bc`)、形状と補間
bounce-back(`shape`、`grid`、`interpolated`)、乱流モデル `WALE`(隣の節点の速度を読むので、速度の
halo の交換が要る)、多孔度(`brinkman`)、上に挙げていない引数。CPU 以外のバックエンドと MPI の
組み合わせ(issue #45)。

`TwoGrid` と `EsotericPull` のどちらでも、全体を1つの `Simulation` で進めた計算とビット単位で
一致する(同じ節点では同じ値から同じ順に計算するため)。
"""
mutable struct DistributedSimulation{D,S<:Simulation,X,H<:HaloBuffers}
    const sim::S
    const decomposition::Decomposition{D}
    const comm::X
    const buffers::H
end

# MPI.jl を読み込むと、拡張が `MPI.COMM_WORLD` を入れる
const DEFAULT_COMM = Ref{Any}(nothing)

# 通信の方式ごとに、分割数とこのランクの位置を決めて、交換の相手を組み立てる。
# `(相手, procs, coords)` を返す。MPI の版は拡張にある。
function distributed_comm(c::LocalExchange, ::Val{D}, procs) where {D}
    procs === nothing || all(==(1), procs) ||
        throw(ArgumentError("LocalExchange は分割数 1(procs = (1, 1, ...))でだけ使えます"))
    return c, ntuple(_ -> 1, Val(D)), ntuple(_ -> 0, Val(D))
end

function DistributedSimulation(lattice::AbstractLattice{D,Q}, dims; comm = nothing, procs = nothing,
                               halo::Symbol = :split, collision::AbstractCollision,
                               solid = nothing, velocity = nothing, density = 1, wall_velocity = nothing,
                               sponge = nothing, velocity_bc = nothing, density_bc = nothing,
                               shape = nothing, grid = nothing, interpolated::Bool = false,
                               T::Type{<:AbstractFloat} = Float32, backend = CPU(),
                               streaming::AbstractStreaming = TwoGrid(), force = ntuple(_ -> 0, Val(D)),
                               nonequilibrium::Bool = true, kwargs...) where {D,Q}
    length(dims) == D || throw(ArgumentError("dims の長さは格子の次元 $D と一致させてください"))
    ## 局所の `Simulation` にそのまま渡すのは、添字を受ける関数を含まないと確かめた引数だけ。
    ## 他の引数(`brinkman` など)を渡すと、関数が窓の添字で呼ばれて黙って違う計算になるので受け付けない
    isempty(kwargs) || throw(ArgumentError(
        "DistributedSimulation は引数 $(join(keys(kwargs), "、")) にまだ対応していません"))
    gdims = ntuple(d -> Int(dims[d]), Val(D))
    velocity_bc === nothing && density_bc === nothing || throw(ArgumentError(
        "DistributedSimulation は開境界(velocity_bc、density_bc)にまだ対応していません"))
    shape === nothing && grid === nothing && !interpolated || throw(ArgumentError(
        "DistributedSimulation は形状と補間bounce-back(shape、grid、interpolated)にまだ対応していません"))
    turbulence_model(collision) isa WALE && throw(ArgumentError(
        "DistributedSimulation は WALE にまだ対応していません(隣の節点の速度の交換が要ります)。" *
        "Smagorinsky は使えます"))
    for (name, x) in (("solid", solid), ("density", density), ("sponge", sponge))
        x isa AbstractArray && size(x) != gdims &&
            throw(ArgumentError("$name の大きさ $(size(x)) が dims $gdims と一致しません"))
    end
    comm = comm === nothing ? DEFAULT_COMM[] : comm
    comm === nothing && throw(ArgumentError(
        "通信の相手がありません。MPI.jl を読み込む(using MPI)か、comm = LocalExchange() を指定してください"))
    if procs !== nothing
        length(procs) == D && all(d -> 1 <= procs[d] <= gdims[d], 1:D) || throw(ArgumentError(
            "procs = $procs は長さ $D で、各軸の分割数は 1 以上、寸法 $gdims 以下にしてください"))
        procs = ntuple(d -> Int(procs[d]), Val(D))
    end
    xcomm, P, coords = distributed_comm(comm, Val(D), procs)
    dec = Decomposition(gdims, P, coords; halo)
    return _distributed(lattice, dec, xcomm; collision, solid, velocity, density, wall_velocity, sponge,
                        T, backend, streaming, force, nonequilibrium)
end

# ランクごとの処理 `f` を実行する。どこかのランクで例外が起きたら、すべてのランクで例外を投げる
# (一部のランクだけが抜けると、残りのランクが次の集団通信で待ち続けてしまう)。
function collectively(f, xcomm)
    result, err = try
        f(), nothing
    catch e
        nothing, e
    end
    if global_any(xcomm, err !== nothing)
        err === nothing && throw(ArgumentError("他のランクで失敗しました(そのランクの例外を見てください)"))
        throw(err)
    end
    return result
end

function _distributed(lattice::AbstractLattice{D}, dec::Decomposition{D}, xcomm; collision, solid, velocity,
                      density, wall_velocity, sponge, kwargs...) where {D}
    check_backend(xcomm, get(kwargs, :backend, CPU()))
    T = get(kwargs, :T, Float32)
    ## スポンジ層は、全体のどこかで倍率が 1 でなければ、すべてのランクで LocalViscosity にする。
    ## 判定は `Simulation` と同じく精度 `T` に丸めてから行う
    lsponge = if sponge === nothing
        nothing
    else
        g = _localize(sponge, dec)
        local_has = collectively(xcomm) do
            any(I -> (s = _at(g, I); s !== nothing && T(s) != one(T)), interior(dec))
        end
        global_any(xcomm, local_has::Bool) ? KeepUnitScale(g) : nothing
    end
    sim = collectively(xcomm) do
        Simulation(lattice, window_size(dec); collision, solid = _localize(solid, dec),
                   velocity = _localize(velocity, dec), density = _localize(density, dec),
                   wall_velocity = _localize(wall_velocity, dec), sponge = lsponge, kwargs...)
    end
    return _distributed(sim::Simulation, dec, xcomm)
end

# 関数バリア: ここから先は型が確定している
function _distributed(sim::Simulation{D}, dec::Decomposition{D}, xcomm) where {D}
    ## 動く壁があるかは全体で揃える(カーネルの形が揃い、全体で組んだ計算と同じになる)
    sim.moving_walls = global_any(xcomm, sim.moving_walls)
    hb = HaloBuffers(sim.backend, eltype(sim), sim.lattice, dec)
    return DistributedSimulation{D,typeof(sim),typeof(xcomm),typeof(hb)}(sim, dec, xcomm, hb)
end

Base.size(dsim::DistributedSimulation) = dsim.decomposition.dims
Base.eltype(dsim::DistributedSimulation) = eltype(dsim.sim)

function Base.show(io::IO, dsim::DistributedSimulation)
    dec = dsim.decomposition
    print(io, "DistributedSimulation(", join(dec.dims, "×"), " を ", join(dec.procs, "×"),
          " に分割, このランク ", join(dec.n, "×"), " (位置 ", dec.coords, "), ", dsim.sim, ")")
end

"""
    exchange_halos!(dsim)

halo を交換する。`step!` が各ステップの前に呼ぶ。`EsotericPull` では、置き場所を直前のステップの
偶奇から決める。
"""
function exchange_halos!(dsim::DistributedSimulation{D}) where {D}
    sim, dec, hb = dsim.sim, dsim.decomposition, dsim.buffers
    ## 直前のステップが奇数か(構築直後は、奇数のステップを終えた並びになっている: esoteric.jl)
    P = iseven(sim.nsteps)
    for d in 1:D
        dec.halo[d] == 0 && continue
        pack_axis!(hb, sim.f, sim, dec, d, P)
        exchange!(dsim.comm, hb, d)
        unpack_axis!(hb, sim.f, sim, dec, d, P)
    end
    return nothing
end

"""
    step!(dsim::DistributedSimulation, n = 1)

`n` ステップ進める。各ステップの前に halo を交換する。すべてのランクで同じ回数呼ぶこと。
"""
function step!(dsim::DistributedSimulation, n::Integer = 1)
    n >= 0 || throw(ArgumentError("ステップ数は0以上にしてください: $n"))
    for _ in 1:n
        exchange_halos!(dsim)
        step!(dsim.sim, 1)
    end
    return dsim
end

"""
    local_field(field, dsim)

このランクの内部(halo を除く)の場をホストの `Array` で返す。`field` は `density`、`velocity`、
`issolid` など、`Simulation` を受けて配列を返す関数。全体の添字での範囲は
`dsim.decomposition`(`lo` と `n`)にある。
"""
function local_field(field, dsim::DistributedSimulation{D}) where {D}
    A = field(dsim.sim)
    R = interior(dsim.decomposition)
    return ndims(A) == D ? A[R] : A[R, ntuple(_ -> Colon(), ndims(A) - D)...]
end

"""
    gather(field, dsim; root = 0)

全体の場を1つのランク(`root`)に集める。`field` は `density`、`velocity`、`issolid` など。
`root` では全体の寸法の `Array`、他のランクでは `nothing` を返す。すべてのランクで呼ぶこと。
"""
function gather(field, dsim::DistributedSimulation{D,S,LocalExchange}; root::Integer = 0) where {D,S}
    return local_field(field, dsim)
end

"""
    set_wall_velocity!(dsim::DistributedSimulation, wall_velocity)

固体節点の壁の速度を入れ直す。`wall_velocity` は全体の添字で呼ばれる。すべてのランクで呼ぶこと。
"""
function set_wall_velocity!(dsim::DistributedSimulation, wall_velocity)
    sim = dsim.sim
    g = _localize(wall_velocity, dsim.decomposition)
    ## 先にすべてのランクで値を検査してから書き込む(一部のランクだけが更新されないように)
    collectively(dsim.comm) do
        flags = Array(sim.flags)
        for I in CartesianIndices(flags)
            flags[I] == SOLID || continue
            v = g(Tuple(I)...)
            v === nothing || all(isfinite, v) ||
                throw(ArgumentError("壁の速度が有限ではありません: 全体の節点 $(global_index(dsim.decomposition, Tuple(I)))"))
        end
    end
    set_wall_velocity!(sim, g)
    sim.moving_walls = global_any(dsim.comm, sim.moving_walls)
    return dsim
end
