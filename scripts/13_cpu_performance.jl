# # CPU の性能の癖を調べる(issue #59)
#
# `benchmark/README.md` に「分かっていること」として書いた2件の原因を調べる。
#
# 1. 寸法が2の冪(1024²、128³)だと、CPU の `TwoGrid` が約半分の速度になる
# 2. CPU の Float64 + BGK で、`EsotericPull` が `TwoGrid` より遅い
#
# 計測は Apple M2(性能コア4スレッド)、KernelAbstractions 0.10 の CPU バックエンド(PoCL)。
# 単位は MLUPS(百万節点更新/秒)。同じマシンで他の仕事も走っていたので、どの数字も数回計った
# 最良値で、日によって全体が2〜3割上下する。比べるのは同じ表の中の数字どうしだけにする。
#
# このファイルの前半は道具の定義で、計測は末尾の「計測」の節がまとめて行う(全部で数十分かかる)。
# `CPU_PERF_NO_AUTORUN = true` を先に定義してから `include` すると、定義だけを読み込む。
#
# ## 結論
#
# 1. **2の冪の寸法**: 原因は、方向ごとの読み書きの流れがキャッシュの同じセットに重なること。
#    分布の配列は `f[節点..., q]` なので、方向 `q` の面どうしは「節点数 × 要素のバイト数」だけ離れている。
#    これが 16 KiB(M2 の L1 データキャッシュの1ウェイ)の倍数だと、Q 本の書き込みの流れが
#    全部同じセットに入り、8ウェイに収まらない。面の大きさが 1 MiB の倍数でもあると、さらに落ちる
#    (ページ番号で引く何かの構造が溢れているとみられるが、何であるかは特定していない)。
#    2の冪でなくても起こる: 96³ や 1000×1024 も遅い。
#    直し方: 分布の配列の空間方向に数要素の余白を付けて、面の大きさをずらす(`src/simulation.jl`
#    の `_storage_padding`)。`TwoGrid` は 1024² で 1.4〜1.8 倍、128³ で 1.9 倍前後になり、
#    1000² や 120³ と同じ速度になる。
# 2. **Float64 の EsotericPull**: 原因は `esoteric_store!` の書き込み。固体節点の書き込みを
#    捨てるために、書き込み先のアドレスを節点のフラグから選んでいる。節点のループをベクトル化するには
#    scatter が要る形で、Float64 の BGK では、ベクトル化されない形(分岐で書き込みを飛ばす変種)と
#    同じ速度しか出ていない。アドレスを固定して値のほうを選ぶ変種(`:writeback`)は 1.7 倍速い。
#    ただしこの変種は、Metal で 5〜8% 遅く、固体節点が「隣の流体節点が読む場所に同じ値を書き戻す」
#    ので読み書きが節点間で重ならないという今の保証を崩す。ライブラリには入れていない。

using LatticeBoltzmann
using KernelAbstractions
using StaticArrays
using BenchmarkTools
using Printf

const LB = LatticeBoltzmann
const KA = KernelAbstractions

# ## 道具
#
# ライブラリそのものの MLUPS。`benchmark/mlups.jl` の `measure_mlups` と同じ約束事で測る。

function lib_mlups(lattice, dims; collision = BGK(ν = 0.05), T = Float32, streaming = TwoGrid(),
                   steps = 20, reps = 5, padding = true, kwargs...)
    sim = Simulation(lattice, dims; collision, T, streaming, kwargs...)
    padding || strip_padding!(sim)
    step!(sim, 4)
    best = @belapsed step!($sim, $steps) samples = reps evals = 1 seconds = 3600
    isfinite(sum(density(sim))) || error("計算が発散した")
    return prod(dims) * steps / best / 1e6
end

# ライブラリは分布の配列に余白を付けることがある(この調査の結果として入れた。下の節を参照)。
# 余白を取り除いた配列に差し替えれば、余白なしの速度を同じコードで測れる。
function strip_padding!(sim)
    inner(a) = isempty(a) ? a : a[axes(sim.flags)..., :]
    sim.f, sim.ftmp = inner(sim.f), inner(sim.ftmp)
    return sim
end

# 寸法を振って表にする。
function sweep_dims(lattice, dimslist; Ts = (Float32, Float64),
                    streamings = (TwoGrid(), EsotericPull()), io = stdout, kwargs...)
    @printf(io, "%-16s %-8s %-13s %8s  %s\n", "dims", "T", "streaming", "MLUPS", "(セット, ページ)")
    out = NamedTuple[]
    for dims in dimslist, T in Ts, s in streamings
        m = lib_mlups(lattice, dims; T, streaming = s, kwargs...)
        push!(out, (; dims, T, streaming = string(nameof(typeof(s))), mlups = m))
        @printf(io, "%-16s %-8s %-13s %8.1f  %s\n", join(dims, "x"), string(T), string(nameof(typeof(s))), m,
                LB._stream_crowding(lattice, dims, sizeof(T)))
    end
    return out
end

# ## 実験用の独立カーネル: 分布の配列の並びを変える
#
# ライブラリの二格子pull(`stream_collide!` の `StaticWalls`)と同じ計算を、分布の配列の
# 並びだけを差し替えられる形で書く。節点の演算(`moments`、`collide`)はライブラリのものを使う。
#
# - `SoA()`: ライブラリと同じ `f[i, j, q]`。配列の空間方向の寸法を計算領域より大きく取れば
#   (`pad`)、方向 `q` ごとの面の間隔を変えられる
# - `AoS()`: `f[q, i, j]`(方向を先頭の次元に)
# - `FlatPad(stride, roff, woff)`: 1次元の配列に面を `stride` 要素おきに並べる(節点数より
#   大きくすれば面の間に詰め物が入る)。`roff` と `woff` は読む配列と書く配列の先頭をずらす量で、
#   読み込みと書き込みのアドレスの下位ビットの関係だけを変えられる

struct SoA end
struct AoS end
struct FlatPad
    stride::Int      # 面の間隔(要素数) = 節点数 + 詰め物
    roff::Int        # 読む配列の先頭のずれ(要素数)
    woff::Int        # 書く配列の先頭のずれ(要素数)
end
FlatPad(stride) = FlatPad(stride, 0, 0)
swapped(l) = l
swapped(l::FlatPad) = FlatPad(l.stride, l.woff, l.roff)   # 配列の役割が入れ替わるステップ用

@inline getf(::SoA, f, sz, I, q) = @inbounds f[I, q]
@inline getf(::AoS, f, sz, I, q) = @inbounds f[q, I]
@inline getf(l::FlatPad, f, sz, I, q) = @inbounds f[l.roff+(q-1)*l.stride+LinearIndices(sz)[I]]
@inline setf!(::SoA, f, sz, I, q, v) = (@inbounds f[I, q] = v; nothing)
@inline setf!(::AoS, f, sz, I, q, v) = (@inbounds f[q, I] = v; nothing)
@inline setf!(l::FlatPad, f, sz, I, q, v) =
    (@inbounds f[l.woff+(q-1)*l.stride+LinearIndices(sz)[I]] = v; nothing)

@inline function layout_step!(fnew, f, flags, lat::LB.AbstractLattice{D,Q}, op, F, layout,
                              I::CartesianIndex{D}) where {D,Q}
    c = LB.velocities(lat)
    sz = size(flags)
    fl = ntuple(Val(Q)) do q
        J = LB.upstream(I, c[q], sz)
        ifelse(@inbounds(flags[J]) != LB.SOLID, getf(layout, f, sz, J, q),
               getf(layout, f, sz, I, LB.opposite(q)))
    end
    δρ, v = LB.moments(fl, lat, F)
    fo = LB.collide(op, fl, δρ, v, lat, F)
    fluid = @inbounds(flags[I]) == LB.FLUID
    ntuple(q -> setf!(layout, fnew, sz, I, q, ifelse(fluid, fo[q], zero(fo[q]))), Val(Q))
    return nothing
end

@kernel inbounds = true function layout_kernel!(fnew, @Const(f), @Const(flags), lat, op, F, layout)
    I = @index(Global, Cartesian)
    layout_step!(fnew, f, flags, lat, op, F, layout, I)
end

function layout_arrays(::SoA, ::Type{T}, dims, Q, pad) where {T}
    return ntuple(_ -> T(1e-3) .* rand(T, (dims .+ pad)..., Q), 2)
end
layout_arrays(::AoS, ::Type{T}, dims, Q, pad) where {T} = ntuple(_ -> T(1e-3) .* rand(T, Q, dims...), 2)
layout_arrays(l::FlatPad, ::Type{T}, dims, Q, pad) where {T} = 
    ntuple(_ -> T(1e-3) .* rand(T, Q * l.stride + max(l.roff, l.woff)), 2)

"""
    layout_mlups(layout, lattice, dims; T, pad, steps, reps)

実験用カーネルの MLUPS。`pad` は `SoA` の配列の各空間方向に足す余白。
"""
function layout_mlups(layout, lat::LB.AbstractLattice{D,Q}, dims; T = Float32, pad = ntuple(_ -> 0, D),
                      steps = 20, reps = 5, collision = BGK(ν = 0.05)) where {D,Q}
    f, ftmp = layout_arrays(layout, T, dims, Q, pad)
    flags = fill(LB.FLUID, dims)
    op = LB.with_precision(T, collision)
    F = zero(SVector{D,T})
    kernel! = layout_kernel!(CPU())
    run! = function (n)
        a, b, la, lb = f, ftmp, layout, swapped(layout)
        for _ in 1:n
            kernel!(b, a, flags, lat, op, F, la; ndrange = dims)
            a, b, la, lb = b, a, lb, la
        end
        KA.synchronize(CPU())
    end
    run!(4)
    best = @belapsed $run!($steps) samples = reps evals = 1 seconds = 3600
    return prod(dims) * steps / best / 1e6
end

# 並びの変種をまとめて測る。`variants` は `(名前, layout, pad)` の組。
function sweep_layouts(lat, dimslist, variants; io = stdout, kwargs...)
    for dims in dimslist, (name, l, pad) in variants
        l = l isa Function ? l(dims) : l
        m = layout_mlups(l, lat, dims; pad, kwargs...)
        crowding = l isa SoA ? string(LB._stream_crowding(lat, dims .+ pad, sizeof(get(kwargs, :T, Float32)))) : ""
        @printf(io, "%-14s %-22s %7.1f  %s\n", join(dims, "x"), name, m, crowding)
    end
end

# ## 実験用の独立カーネル: Esoteric pull の読み書きの形を変える
#
# ライブラリの `esoteric_pull` は、読むスロットの番号を上流のフラグから決める
# (`f[K, ifelse(swap, r, q)]`)。`esoteric_store!` も、書く場所を節点のフラグから決める。
# どちらもアドレスがデータに依存する読み書きで、節点のループをベクトル化するには
# gather / scatter が要る(NEON には無い)。これが効いているかを、変種で切り分ける。
#
# - 読み込み `:select`(ライブラリと同じ。アドレスを選んでから1回読む)、
#   `:both`(2つのスロットを両方読んでから値を選ぶ。壁のない領域でだけ正しい実験用の形:
#   使わない側のスロットは、同じステップで隣の節点が書き換える場所なので、本物の計算では
#   読んではいけない)、`:fixed`(フラグを見ない。壁のない領域でだけ正しい)
# - 書き込み `:redirect`(ライブラリと同じ。固体節点の書き込み先を `(I, 1)` に逃がす)、
#   `:fixed`(フラグを見ない。壁のない領域でだけ正しい)、
#   `:writeback`(書く場所は固定にして、固体節点ではそこに今ある値を読んで書き戻す。
#   アドレスではなく値を選ぶので scatter が要らない。どの節点も書くのは自分の場所だけで、
#   固体節点は中身を変えないので、壁があっても結果は同じになるはずだが、固体節点が書き戻す
#   場所を隣の流体節点が同じステップで読むので、形式上はデータ競合になる)、
#   `:branch`(流体節点のときだけ書く。競合はないが、分岐が入る)

@inline function eso_read(::Val{:select}, f, flags, lat::LB.AbstractLattice{D,Q}, I, ::Val{P}) where {D,Q,P}
    return LB.esoteric_pull(LB.StaticWalls(), f, flags, nothing, lat, I, Val(P))
end

@inline function eso_read(::Val{M}, f, flags, lat::LB.AbstractLattice{D,Q}, I, ::Val{P}) where {M,D,Q,P}
    c = LB.velocities(lat)
    sz = size(flags)
    return ntuple(Val(Q)) do q
        if q == 1
            @inbounds f[I, 1]
        else
            J = LB.upstream(I, c[q], sz)
            K = iseven(q) ? I : J
            r = iseven(q) ? q + 1 : q - 1
            if M === :both
                swap = P ⊻ (@inbounds(flags[J]) == LB.SOLID)
                @inbounds ifelse(swap, f[K, r], f[K, q])
            else
                @inbounds f[K, P ? r : q]
            end
        end
    end
end

## ライブラリの `esoteric_store!` と同じ形
@inline function eso_write!(::Val{:redirect}, f, flags, lat::LB.AbstractLattice{D,Q}, I, fo, ::Val{P}) where {D,Q,P}
    c = LB.velocities(lat)
    sz = size(flags)
    active = @inbounds(flags[I]) == LB.FLUID
    ntuple(Val(Q)) do q
        if q == 1
            @inbounds f[I, 1] = fo[1]
        elseif iseven(q)
            @inbounds f[I, ifelse(active, P ? q + 1 : q, 1)] = fo[q+1]
        else
            J = LB.upstream(I, c[q], sz)
            K = CartesianIndex(ntuple(d -> ifelse(active, J[d], I[d]), Val(D)))
            @inbounds f[K, ifelse(active, P ? q - 1 : q, 1)] = fo[q-1]
        end
        nothing
    end
    return nothing
end

@inline function eso_write!(::Val{:fixed}, f, flags, lat::LB.AbstractLattice{D,Q}, I, fo, ::Val{P}) where {D,Q,P}
    c = LB.velocities(lat)
    sz = size(flags)
    ntuple(Val(Q)) do q
        if q == 1
            @inbounds f[I, 1] = fo[1]
        elseif iseven(q)
            @inbounds f[I, P ? q + 1 : q] = fo[q+1]
        else
            @inbounds f[LB.upstream(I, c[q], sz), P ? q - 1 : q] = fo[q-1]
        end
        nothing
    end
    return nothing
end

@inline function eso_write!(::Val{:writeback}, f, flags, lat::LB.AbstractLattice{D,Q}, I, fo, ::Val{P}) where {D,Q,P}
    c = LB.velocities(lat)
    sz = size(flags)
    active = @inbounds(flags[I]) == LB.FLUID
    ntuple(Val(Q)) do q
        if q == 1
            @inbounds f[I, 1] = ifelse(active, fo[1], f[I, 1])
        elseif iseven(q)
            s = P ? q + 1 : q
            @inbounds f[I, s] = ifelse(active, fo[q+1], f[I, s])
        else
            J = LB.upstream(I, c[q], sz)
            s = P ? q - 1 : q
            @inbounds f[J, s] = ifelse(active, fo[q-1], f[J, s])
        end
        nothing
    end
    return nothing
end

@inline function eso_write!(::Val{:branch}, f, flags, lat, I, fo, par)
    if @inbounds(flags[I]) == LB.FLUID
        eso_write!(Val(:fixed), f, flags, lat, I, fo, par)
    end
    return nothing
end

@kernel inbounds = true function eso_kernel!(f, @Const(flags), lat, op, F, rd, wr, par)
    I = @index(Global, Cartesian)
    fl = eso_read(rd, f, flags, lat, I, par)
    δρ, v = LB.moments(fl, lat, F)
    eso_write!(wr, f, flags, lat, I, LB.collide(op, fl, δρ, v, lat, F), par)
end

"""
    eso_mlups(lattice, dims; read, write, T, collision, steps, reps)

実験用の Esoteric pull カーネルの MLUPS。壁のない周期領域。
"""
function eso_mlups(lat::LB.AbstractLattice{D,Q}, dims; read = :select, write = :redirect, T = Float64,
                   collision = BGK(ν = 0.05), steps = 20, reps = 5, backend = CPU()) where {D,Q}
    f = KA.allocate(backend, T, dims..., Q)
    copyto!(f, T(1e-3) .* rand(T, dims..., Q))
    flags = KA.allocate(backend, UInt8, dims...)
    copyto!(flags, fill(LB.FLUID, dims))
    op = LB.with_precision(T, collision)
    F = zero(SVector{D,T})
    kernel! = eso_kernel!(backend)
    run! = function (n)
        for k in 1:n
            if isodd(k)
                kernel!(f, flags, lat, op, F, Val(read), Val(write), Val(false); ndrange = dims)
            else
                kernel!(f, flags, lat, op, F, Val(read), Val(write), Val(true); ndrange = dims)
            end
        end
        KA.synchronize(backend)
    end
    run!(4)
    best = @belapsed $run!($steps) samples = reps evals = 1 seconds = 3600
    return prod(dims) * steps / best / 1e6
end

function sweep_esoteric(lat, dims; Ts = (Float32, Float64), collisions = (BGK(ν = 0.05), TRT(ν = 0.05)),
                        io = stdout, backend = CPU(),
                        variants = ((:select, :redirect), (:select, :branch), (:select, :writeback),
                                    (:select, :fixed), (:both, :fixed), (:fixed, :fixed)), kwargs...)
    @printf(io, "%-8s %-5s %-9s %-9s %8s\n", "T", "op", "read", "write", "MLUPS")
    for T in Ts, op in collisions
        if backend isa typeof(CPU())
            m = layout_mlups(SoA(), lat, dims; T, collision = op, kwargs...)
            @printf(io, "%-8s %-5s %-19s %8.1f\n", string(T), string(nameof(typeof(op))), "(TwoGrid)", m)
        end
        for (rd, wr) in variants
            m = eso_mlups(lat, dims; read = rd, write = wr, T, collision = op, backend, kwargs...)
            @printf(io, "%-8s %-5s %-9s %-9s %8.1f\n", string(T), string(nameof(typeof(op))), rd, wr, m)
        end
    end
end

# ## 読み書きの流れの重なりを数える
#
# 1ステップのカーネルは、方向ごとに読む流れ1本と書く流れ1本(二格子pullで合計 2Q 本)を
# 同時に進める。流れどうしのアドレスの差は進んでも変わらないので、差だけから
# 「L1キャッシュの同じセットに入る流れの数」と「ページ番号の下位が同じになる流れの数」が数えられる。
# ライブラリの `LatticeBoltzmann._stream_crowding(lattice, 配列の空間方向の寸法, 要素のバイト数)` が
# この2つを返す。`sweep_dims` と `sweep_layouts` は MLUPS の横にこれを出す。

# 余白の有無を交互に測って比べる(同じマシンの他の仕事の影響を均すため)。
function compare_padding(lattice, dimslist; Ts = (Float32, Float64),
                         streamings = (TwoGrid(), EsotericPull()), io = stdout, rounds = 2, kwargs...)
    @printf(io, "%-14s %-8s %-13s %-10s %9s %9s\n", "dims", "T", "streaming", "余白", "余白なし", "余白あり")
    for dims in dimslist, T in Ts, s in streamings
        pad = LB._storage_padding(lattice, dims, sizeof(T))
        off = on = 0.0
        for _ in 1:rounds
            off = max(off, lib_mlups(lattice, dims; T, streaming = s, padding = false, kwargs...))
            on = max(on, lib_mlups(lattice, dims; T, streaming = s, kwargs...))
        end
        @printf(io, "%-14s %-8s %-13s %-10s %9.1f %9.1f\n", join(dims, "x"), string(T),
                string(nameof(typeof(s))), join(pad, ","), off, on)
    end
end

# ## 計測
#
# ### 1. 寸法を振る(余白なしの `TwoGrid`、D2Q9、Float32)
#
# 右の2列は `_stream_crowding` の値で、L1 の同じセットに入る流れの数と、ページ番号の下位が
# 同じになる流れの数。
#
# | 寸法 | MLUPS | セット | ページ |
# |---|---|---|---|
# | 1000×1000 | 345 | 2 | 2 |
# | 1016×1016 | 313 | 2 | 2 |
# | 1024×1024 | 158 | 12 | 18 |
# | 1032×1032 | 298 | 2 | 2 |
# | 1000×1024 | 256 | 12 | 2 |
# | 1024×1000 | 246 | 12 | 2 |
# | 1024×1001 | 316 | 6 | 2 |
# | 1023×1024 | 239 | 5 | 9 |
# | 2040×2040 | 318 | 2 | 4 |
# | 2048×2048 | 187 | 12 | 15 |
#
# 遅いのは2の冪そのものではなく、面のバイト数(節点数 × 4)が 16 KiB の倍数になる寸法で、
# 1000×1024 も 1024×1000 も遅い。1024² と 2048² は面が 1 MiB の倍数でもあり、もう一段遅い。

function measure_dims(; io = stdout)
    println(io, "\n# 1. 寸法を振る(余白なし)")
    sweep_dims(D2Q9(), [(1000, 1000), (1016, 1016), (1024, 1024), (1032, 1032), (1000, 1024), (1024, 1000),
                        (1024, 1001), (1023, 1024), (2040, 2040), (2048, 2048)];
               Ts = (Float32,), streamings = (TwoGrid(),), padding = false, io)
end

# ### 2. 配列の並びを変える(実験用カーネル、D2Q9、Float32、BGK)
#
# | 並び | 1000² | 1024² |
# |---|---|---|
# | `f[i, j, q]`(ライブラリと同じ) | 341 | 165 |
# | `f[q, i, j]`(方向を先頭に) | 105 | 105 |
# | 面の間に詰め物 16 要素(64 B) | 343 | 207〜220 |
# | 面の間に詰め物 272 要素(1088 B) | 343 | 226〜234 |
# | 面の間に詰め物 784 要素(3136 B) | | 295 |
# | 面の間に詰め物 1040 要素(4160 B) | | 312〜334 |
# | 面の間に詰め物 4096 要素(16 KiB ちょうど) | | 255 |
# | 面の間に詰め物 4112 要素(16 KiB + 64 B) | | 313 |
# | 配列の寸法を 1025×1024 に(余白 1,0) | 337 | 287 |
# | 配列の寸法を 1028×1025 に(余白 4,1) | | 340 |
# | 配列の寸法を 1040×1025 に(余白 16,1) | 329 | 345 |
# | 配列の寸法を 1040×1024 に(余白 16,0) | | 256 |
#
# 読み取れること:
#
# - 方向を先頭の次元にすると、寸法によらず 1/3 の速度になる。1方向分の読み書きが連続した
#   メモリにならず、節点のループのベクトル化が効かなくなるためと考えられる。採用しない。
# - 面の間隔を 16 KiB の倍数からずらせば回復する。ずれが 64 B(1行)で L1 のセットは分かれるが、
#   それだけでは 220 止まりで、ずれが 4 KiB 程度になって全体が数ページに広がるまで回復しきらない。
#   逆に、16 KiB ちょうどずらすと(ページは分かれるがセットは同じ)255 で止まる。
#   つまり「L1 のセットの重なり」と「同じページに流れが集まること」の2つが別々に効いている。
# - 余白 (16,0) は面が 16 KiB の倍数のままなので効かない。寸法の選び方で決まる。
#
# 面の間隔をページ単位で振る(1000²、16 KiB = 1ページの倍数なのでセットは常に重なっている):
#
# | 面の間隔(ページ) | 245 | 246 | 248 | 252 | 256 | 264 | 272 | 288 | 320 | 384 | 512 |
# |---|---|---|---|---|---|---|---|---|---|---|---|
# | MLUPS | 260 | 216 | 209 | 219 | 148 | 228 | 211 | 203 | 168 | 166 | 157 |
#
# 64ページ(1 MiB)の倍数で底を打つ。周期が 1 MiB の、ページ番号で引く構造がある。
# L2キャッシュ(16 MiB)のセットか、データTLBのどちらかだろうが、面を 1088 B ずらしただけでは
# 回復しないこと(L2 の行は 128 B なので、L2 のセットなら分かれるはず)から、TLB の側だと
# 推測している。性能カウンタでは確かめていない。

function measure_layouts(; io = stdout)
    println(io, "\n# 2. 配列の並びを変える")
    flat(k) = ("詰め物 $k", d -> FlatPad(prod(d) + k), (0, 0))
    sweep_layouts(D2Q9(), [(1000, 1000), (1024, 1024)],
                  [("f[i,j,q]", SoA(), (0, 0)), ("f[q,i,j]", AoS(), (0, 0)), flat(16), flat(272),
                   ("余白 (1,0)", SoA(), (1, 0)), ("余白 (16,1)", SoA(), (16, 1))]; io)
    sweep_layouts(D2Q9(), [(1024, 1024)],
                  [flat(784), flat(1040), flat(4096), flat(4112), ("余白 (4,1)", SoA(), (4, 1)),
                   ("余白 (16,0)", SoA(), (16, 0))]; io)
    sweep_layouts(D2Q9(), [(1000, 1000)],
                  [("面の間隔 $(P) ページ", d -> FlatPad(P * 4096), (0, 0))
                   for P in (245, 246, 248, 252, 256, 264, 272, 288, 320, 384, 512)]; io)
end

# ### 3. 余白の効果(ライブラリ、BGK)
#
# 余白ありと余白なし(`strip_padding!`)を交互に測った。「余白」の列は `_storage_padding` が選んだ値。
#
# | 格子 | 寸法 | 精度 | streaming | 余白 | 余白なし | 余白あり |
# |---|---|---|---|---|---|---|
# | D2Q9 | 1000² | Float32 | TwoGrid | 0,0 | 238 | 238 |
# | D2Q9 | 1000² | Float64 | TwoGrid | 0,0 | 130 | 130 |
# | D2Q9 | 1024² | Float32 | TwoGrid | 4,1 | 169 | 238 |
# | D2Q9 | 1024² | Float32 | EsotericPull | 4,1 | 196 | 227 |
# | D2Q9 | 1024² | Float64 | TwoGrid | 2,2 | 104 | 134 |
# | D2Q9 | 1024² | Float64 | EsotericPull | 2,2 | 98 | 106 |
# | D2Q9 | 1000×1024 | Float32 | TwoGrid | 0,1 | 196 | 227 |
# | D2Q9 | 2048² | Float32 | TwoGrid | 4,2 | 174 | 300 |
# | D2Q9 | 2048² | Float64 | TwoGrid | 3,2 | 83 | 132 |
# | D3Q19 | 120³ | Float32 | TwoGrid | 0,0,0 | 103 | 99 |
# | D3Q19 | 120³ | Float64 | TwoGrid | 1,0,0 | 64 | 67 |
# | D3Q19 | 128³ | Float32 | TwoGrid | 1,1,0 | 59 | 109 |
# | D3Q19 | 128³ | Float32 | EsotericPull | 1,1,0 | 84 | 119 |
# | D3Q19 | 128³ | Float64 | TwoGrid | 1,1,1 | 33 | 71 |
# | D3Q19 | 128³ | Float64 | EsotericPull | 1,1,1 | 39 | 57 |
# | D3Q19 | 96³ | Float32 | TwoGrid | 1,1,0 | 65 | 109 |
# | D3Q19 | 96³ | Float64 | TwoGrid | 1,1,0 | 50 | 69 |
#
# 2次元の行は、マシンが混んでいる時間に測ったので全体に低い(1000² の Float32 は空いていれば 345)。
# 同じ行の中の比だけを見る。余白を付けた 1024² や 128³ は、1000² や 120³ と同じ速度になる。

function measure_padding(; io = stdout)
    println(io, "\n# 3. 余白の効果")
    compare_padding(D2Q9(), [(1000, 1000), (1024, 1024), (1000, 1024), (2048, 2048)]; io)
    compare_padding(D3Q19(), [(120, 120, 120), (128, 128, 128), (96, 96, 96)]; steps = 10, io)
end

# ### 4. Esoteric pull の読み書きの形(実験用カーネル、壁のない領域)
#
# D2Q9 1000²:
#
# | 精度 | 衝突 | TwoGrid | 読み `:select` 書き `:redirect`(ライブラリ) | `:select` `:branch` | `:select` `:writeback` | `:select` `:fixed` | `:fixed` `:fixed` |
# |---|---|---|---|---|---|---|---|
# | Float32 | BGK | 337〜345 | 245〜284 | 117 | 261〜323 | 324〜334 | 471〜478 |
# | Float32 | TRT | 286〜291 | 242〜263 | 118 | 281 | 302〜306 | 330〜403 |
# | Float64 | BGK | 160〜162 | 127〜131 | 131 | 218〜222 | 236 | 235〜258 |
# | Float64 | TRT | 142〜146 | 153〜176 | 113 | 178〜195 | 164〜194 | 180〜214 |
#
# D3Q19 120³(1回だけ測った):
#
# | 精度 | 衝突 | TwoGrid | `:select` `:redirect`(ライブラリ) | `:select` `:writeback` | `:select` `:fixed` | `:fixed` `:fixed` |
# |---|---|---|---|---|---|---|
# | Float32 | BGK | 93 | 108 | 118 | 134 | 194 |
# | Float32 | TRT | 88 | 102 | 107 | 107 | 170 |
# | Float64 | BGK | 65 | 58 | 98 | 96 | 116 |
# | Float64 | TRT | 58 | 75 | 80 | 81 | 93 |
#
# 読み取れること:
#
# - `:branch`(分岐で書き込みを飛ばす)は 110〜130 で、これがベクトル化されないときの速度とみてよい。
#   Float64 の BGK では、ライブラリの形(`:redirect`)がそれと同じ速度しか出ていない。ほかの3つの
#   組み合わせでは `:redirect` が `:branch` より 1.5〜2.4 倍速い。つまり Float64 + BGK のときだけ、
#   PoCL が `:redirect` の形をベクトル化していないと考えられる(生成されたコードは見ていない。
#   なぜこの組み合わせだけなのかも分かっていない)。
# - 書き込み先のアドレスを固定する(`:writeback`、`:fixed`)と、Float64 の BGK は 1.7 倍になり、
#   `TwoGrid` を上回る。ほかの組み合わせでも遅くはならない。
# - 読み込みもフラグを見ない形(`:fixed` `:fixed`)にすると Float32 でさらに 1.4〜1.6 倍になる。
#   読むスロットをフラグから選ぶ読み込み(gather 相当)にも大きな費用がある。ただし壁のない
#   計算でしか使えない。
# - 2つのスロットを両方読んでから値を選ぶ読み込み(`:both`、表には載せていない)は、Float32 で
#   `:select` と同じ、Float64 の BGK では半分の速度だった(110〜116)。しかも、使わない側は
#   隣の節点が同じステップで書く場所なので、本物の計算では使えない。
#
# Metal(Float32)では `:writeback` のほうが遅い。3回ずつ測った範囲:
#
# | 格子 | 寸法 | 衝突 | `:redirect` | `:writeback` |
# |---|---|---|---|---|
# | D2Q9 | 1000² | BGK | 1098〜1210 | 1075〜1156 |
# | D2Q9 | 1000² | TRT | 1167〜1208 | 1137〜1145 |
# | D3Q19 | 120³ | BGK | 561〜586 | 519〜531 |
# | D3Q19 | 120³ | TRT | 573〜578 | 541〜545 |
#
# `:writeback` をライブラリに入れなかった理由:
#
# - Metal で 3 次元が 5〜8% 遅くなる(読み込みが方向ごとに1回増える)。
# - 固体節点が書き戻す場所を、隣の流体節点が同じステップで読む。書くのは読んだのと同じ
#   ビット列なので実機で値が変わることはないはずだが、形式上はデータ競合で、
#   「ある節点が書く場所を別の節点は読まない」という今の保証(test/runtests.jl が確かめている)を
#   崩すことになる。
#
# 入れるなら、CPU バックエンドでだけ `:writeback` の形を選ぶ(カーネルに渡す型で切り替える)
# ことになる。

function measure_esoteric(; io = stdout)
    println(io, "\n# 4. Esoteric pull の読み書きの形")
    sweep_esoteric(D2Q9(), (1000, 1000); io)
    sweep_esoteric(D3Q19(), (120, 120, 120); steps = 10, io)
end

# Metal での `:redirect` と `:writeback` の比較。Metal の入った環境で、バックエンドを渡して呼ぶ:
# `measure_esoteric_gpu(Metal.MetalBackend())`
function measure_esoteric_gpu(backend; io = stdout)
    for (lat, dims, steps) in ((D2Q9(), (1000, 1000), 250), (D3Q19(), (120, 120, 120), 100))
        println(io, nameof(typeof(lat)), " ", join(dims, "x"))
        sweep_esoteric(lat, dims; Ts = (Float32,), backend, steps,
                       variants = ((:select, :redirect), (:select, :writeback)), io)
    end
end

# ## 試していないこと
#
# - スレッド数を変えた計測(計測に使った Julia のセッションは4スレッド固定だった)
# - 性能カウンタでの確認(L1 のミス数、TLB のミス数)。上の説明は、アドレスの関係を変えたときの
#   速度の変わり方からの推定
# - PoCL が生成したコードの確認
# - Apple M2 以外の CPU。`_stream_crowding` の定数(16 KiB、1 MiB)は M2 のもので、x86 では
#   L1 の1ウェイが 4 KiB なので、最適な余白は違うはず

if !@isdefined(CPU_PERF_NO_AUTORUN)
    measure_dims()
    measure_layouts()
    measure_padding()
    measure_esoteric()
end
