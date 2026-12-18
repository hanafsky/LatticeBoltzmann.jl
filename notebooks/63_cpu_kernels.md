```@meta
EditURL = "../scripts/63_cpu_kernels.jl"
```

# 63. CPU 専用のカーネルを書く価値があるか(issue #119、#59)

CPU の実効帯域は Apple M2 でコピーの 18〜32%(GPU は 85〜100%)。その原因を調べ、x を最内側にした
Julia の素直なループ(LLVM の自動ベクトル化、スレッドは外側の添字)で、今のカーネルとビット単位で同じ結果の
まま速くできるかを試作で確かめた。試作はこのスクリプトの中だけにあり、ライブラリ(`src/`)は変えていない。

## 結論

**ビット単位で同じ結果のままでは、CPU 専用のカーネルを入れる価値は小さい。** 速くなるのは D2Q9 Float32 で
1.24〜1.38 倍、D3Q19 Float32 で 0.96〜1.47 倍、D2Q9 Float64 で 1.07〜1.30 倍で、D3Q19 Float64 はかえって
遅くなる(0.72〜0.99 倍)。issue の目標(2〜4 倍)には遠く、判断の基準(1.3 倍に届かなければ止める)に
おおむね当たる。大きく効くのは、体積力がゼロのときに Guo の力の項を省くこと(noforce)だけで、
D2Q9 BGK Float32 で KA の 1.6〜1.9 倍になる(省くことだけの効果は select の 1.25〜1.49 倍)。ただしゼロの符号が変わりうるので、ビット単位の一致はやめることになる。
これは入れるかどうかの判断が要る。

数字はすべて `benchmark/results/cpu-kernels-t{1,4,8}-*.json` から取り、ばらつき(四分位の幅 / 中央値、
JSON の `spread`)が 10% を超える組は使わない。

- **原因**: KA の CPU バックエンド(PoCL)のカーネルは、計算は 4 節点ずつベクトル化されている。ただし
  上流の分布とフラグはレーンごとに 1 つずつ読んで組み立てている(D2Q9 Float32 で 1 回のループに
  `ld1.s` 27 個と `ld1.b` 36 個、D3Q19 で 57 個と 76 個。1 節、JSON の `pocl_instructions`)。上流の位置が
  周期境界の折り返しを含むので、連続していることが PoCL に分からないため。レジスタも足りず、スタックへの
  退避が多い。
- **1 コアの速さは計算で決まる**: 1 スレッドの KA は D2Q9 Float32 BGK で 102 MLUPS、同じ読み書きの形で
  計算だけを抜いた shift の 535 MLUPS の 1/5。x を最内側にした素直なループ(select)にすると上流の読み込みが
  16 バイトのベクトルになるが、キャッシュに収まる小さな格子(D2Q9 256×64、BGK、1 スレッド)でも KA 96、
  select 114 MLUPS(Float32)で、残りは浮動小数点の演算の数で決まる(D2Q9 BGK で 4 節点あたりベクトル演算が
  約 220。そのおよそ半分は Guo の力の項で、力がゼロでも計算している)。
- **帯域の上限はコピーより低い**: 分布の配列 `f[x, y, (z,) q]` を上流から読んで書く形では、2Q 本の流れを
  同時に進める。流れが多いとコピーの帯域が落ち(1 スレッドで 1 本 74、9 本 48、19 本 27 GB/s。3 節)、
  計算をしない shift でも 4 スレッドで D2Q9 Float32 627 MLUPS(46 GB/s、コピーの 59%)、D3Q19 Float32
  221〜231 MLUPS(34〜35 GB/s、44〜46%)が上限(BGK)。今の KA は 4 スレッドでその 54%(D2Q9)と 43〜49%(D3Q19)なので、
  計算が無料になっても D3Q19 で 2 倍強が限度。
- **試作の速さ**(このプロセスの中で KA と交互に測った中央値の比、6 節の表):

  | スレッド | D2Q9 Float32 | D2Q9 Float64 | D3Q19 Float32 | D3Q19 Float64 |
  |---|---|---|---|---|
  | 1 | 1.24〜1.29 | 1.09〜1.14 | 1.20〜1.28 | 0.97〜0.99 |
  | 4 | 1.29〜1.38 | 1.19〜1.30 | 1.10〜1.47 | 0.72〜0.87 |
  | 8 | 1.25〜1.29 | 1.07〜1.11 | 0.96〜1.14 | 0.91 |

  8 スレッドで伸びが小さいのは、試作の `Threads.@threads` がスレッド数と同じ数の塊に分けるので、
  高効率コアに当たった塊が遅れ、高性能コアが待つためだろう(コアごとには測っていない。PoCL は
  ワークグループを細かく分けて配る)。D3Q19 の 4、8 スレッドには、ばらつきが 10% を超える組がいくつか
  残った(測り直しても、サンプルの速さが 2 つの値の間を行き来する)。
- **力の項を省く(noforce)**: 体積力がゼロなら、Guo の力の項はゼロを足すだけなので、省いても値は
  変わらない。変わりうるのはゼロの符号(`-0.0 + 0.0 = +0.0`)と、発散した後の NaN / Inf だけで、
  確かめた組ではすべて `isequal` まで一致した(5 節)が、保証はない。速さは KA の 1.6〜1.9 倍(D2Q9 BGK
  Float32。4 スレッドで 611 MLUPS、shift の 97%)、Float64 で 1.3〜1.6 倍。D2Q9 の TRT では 1.15〜1.37 倍、
  D3Q19 Float32 では 1.05〜1.52 倍(スレッドが多いほど小さい)、D3Q19 Float64 は 4 スレッドで KA より遅い
  (0.76〜0.90 倍)。同じ省略は CPU 専用のカーネルでなくても、力の場を持たないシミュレーションとして
  共通のカーネルでもできる(こちらは測っていない)。
- **結果は同じ**: 試作の select、interleave2、reload は D2Q9 と D3Q19、Float32 と Float64、BGK と TRT、
  周期の箱と静止壁 + 体積力の流路の 16 組すべてで、20 ステップ後の分布が `step!` と `isequal` で一致した
  (5 節。初期の速度は x、y、z のすべてに依存させ、格子の大きさに奇数も使う。上流の x の向きを逆にした
  誤った試作は違いが出る)。Julia の LLVM と PoCL の LLVM で、FMA の融合や並べ替えの違いは出なかった。
- **試して入れなかったもの**(4 節):
  - clean(固体の無い行でフラグと逆向きの値を読まない): KA の 0.84〜1.48 倍。キャッシュに収まる格子と
    Float32 の TRT では select より速いが、大きな格子の BGK では select より遅い。理由は分からない。
  - interleave2(離れた 2 節点を 1 回の繰り返しで計算する): 変わらないか少し遅い。依存の鎖の長さは律速でない。
  - reload(衝突の前に分布を読み直してスタックへの退避を減らす): D2Q9 BGK Float32 では KA の 1.45〜1.61 倍
    だが、TRT では select より遅く、D3Q19 では LLVM がベクトル化しない(コストモデルが「得にならない」と判断する)。
  - ソフトウェアのプリフェッチ: ベクトル化が崩れて半分の速さになった(このスクリプトには残していない)。
- **ストリーミング書き込み(non-temporal store)**: LLVM の `!nontemporal` はループの中では消えて普通の
  `str q` になる。インラインアセンブリで `STNP` を書くと、9 本の流れのコピーは 48 → 66 GB/s
  (1 スレッド)、42 → 68 GB/s(4 スレッド)になるが、19 本では 27 → 32(1 スレッド)、43 → 33 GB/s
  (4 スレッド、遅くなる)。カーネルは帯域の上限から遠いうえ、インラインアセンブリと手書きの
  ベクトル化が要るので、カーネルには入れて試していない。
- **2 の冪の寸法(#59)**: 原因(L1 キャッシュのセットの衝突)と対策(分布の配列の余白、#61)は前に
  確かめた。今の KA のカーネルを `benchmark/mlups.jl` で測り直すと(`mlups-CPU-t4-20261218-072241.json`、
  `mlups-CPU-t8-20261218-073331.json`)、4 スレッドの TwoGrid、BGK、Float32 で 1000² 339、1024² 330、
  2000² 300、2048² 289 MLUPS、8 スレッドで 365、357、379、379。余白なしの 2048² は以前 174 だったので、
  2 の冪でも半分になる現象は出ていない。この試作も同じ余白つきの配列を使い、1024² と 1000² は同じ速さ。
  余白の定数は M2 のキャッシュに合わせたもので、x86 では測っていない。
- **スレッド数(高性能コアと高効率コア)**: M2 の Julia 1.12 では `-t auto` が 4(高性能コアだけ)になる。
  今の KA のカーネルは `-t 8`(高効率コア 4 つも使う)にすると、D2Q9 の TwoGrid が 1.08〜1.42 倍、
  EsotericPull が 1.31〜1.49 倍、D3Q19 の EsotericPull が 1.25〜1.44 倍、TwoGrid が 1.30〜1.36 倍になる
  (`mlups.jl` の中央値の比。D3Q19 は `mlups-CPU-D3Q19-t{4,8}-*.json` で測り直した。D3Q19 の TwoGrid の
  8 組のうち 5 組はばらつきが 10% を超え、128³ BGK Float64 は 2 回とも 8 スレッドのほうが遅かった)。
  PoCL はワークグループを細かく分けて空いたスレッドに配るので、遅いコアが全体を待たせない。
  コードを変えずに得られるので、まずこちらを勧める。

## 使い方

Apple silicon の macOS 専用(PoCL のオブジェクトを `otool` で読み、AArch64 の `STNP` 命令を使う)。

計測は 1 スレッドから始めて、スレッド数ごとに別のプロセスで行う(KernelAbstractions の CPU バックエンドの
スレッド数は起動時の Julia のスレッド数で決まる):

    julia -t 1 --project=scripts scripts/63_cpu_kernels.jl
    LBM_CPU63_STEPS_SCALE=2 julia -t 4 --project=scripts scripts/63_cpu_kernels.jl

4、8 スレッドの結果は `LBM_CPU63_STEPS_SCALE=2`(1 サンプルのステップ数を 2 倍)で測った。速い形
(shift、noforce)のサンプルが PROTOCOL.md の 0.1 秒を超えるように。1 スレッドの D2Q9 Float32 の shift は
1 サンプル 0.09 秒。

`benchmark/results/cpu-kernels-t<N>-<時刻>.json` に結果を書く。`CPU63_NO_AUTORUN = true` を定義してから
`include` すると関数だけを読み込む。環境変数 `LBM_CPU63_QUICK=1` で小さな格子の短い確認になる
(ファイルは一時ディレクトリへ)。

````@example 63_cpu_kernels
using LatticeBoltzmann, KernelAbstractions, Printf, Statistics
using LatticeBoltzmann: AbstractLattice, velocities
const LB = LatticeBoltzmann

const MLUPS_NO_AUTORUN = true
include(joinpath(@__DIR__, "..", "benchmark", "mlups.jl"))    # benchmark_simulation, common.jl

const RUN = !(@isdefined(CPU63_NO_AUTORUN) && CPU63_NO_AUTORUN)
const QUICK = get(ENV, "LBM_CPU63_QUICK", "") == "1"
````

## 1. KA(PoCL)が作ったコードを見る

KernelAbstractions 0.10 の CPU バックエンドは、カーネルを SPIR-V にして PoCL に渡し、PoCL が自分の LLVM で
機械語にする。PoCL はワークグループ(節点の塊)を 1 つのスレッドで回し、ワークアイテム(節点)のループを
第 1 次元(x)の方向にベクトル化する。スレッドは PoCL 自身のスレッドで、数は Julia のスレッド数に合わせられる
(KA はワークグループの大きさを、スレッドあたり 4 個を超えるように選ぶ)。Julia のプロファイラや
`@code_native` からはこの中が見えないが、PoCL はできた共有ライブラリをキャッシュのディレクトリに
ワークグループの大きさごとに残すので、`otool` で逆アセンブルして命令を数える。

流れのカーネル(静止壁、BGK)の 1 つのオブジェクトの命令の数(`inspect_pocl` の出力。D2Q9 は 1000² で
ワークグループ 1000×4、D3Q19 は 120³ で 120×30):

| 命令 | D2Q9 Float32 | D2Q9 Float64 | D3Q19 Float32 | 意味 |
|---|---:|---:|---:|---|
| `fmul.4s`、`fadd.2d` などベクトルの浮動小数点命令 | 216 | 216 | 482 | 計算は節点をまとめてベクトル化されている |
| `ld1.s` / `ld1.d`(レーンごとの読み込み) | 27 | 9 | 57 | 上流の分布をレーンごとに読んで組み立てている(gather) |
| `ld1.b`(レーンごとの 1 バイトの読み込み) | 36 | 18 | 76 | 上流のフラグも同じ |
| `ldr q`(16 バイトのベクトルの読み込み) | 9 | 9 | 19 | 自分の節点の逆向きの値だけが連続した読み込み |
| `str q`(16 バイトのベクトルの書き込み) | 9 | 9 | 19 | 書き込みは連続 |
| `[sp]`(スタックへの退避と読み戻し) | 165 | 129 | 594 | レジスタが足りない |

つまり **計算はベクトル化されているが、上流の読み込みは 1 レーンずつ**(Float32 では 4 レーンのうち 3 つを
`ld1` で差し込む。Float64 は 2 レーンなので 1 つ)。上流の位置は周期境界の折り返し
(`ifelse(s < 1, n, ifelse(s > n, 1, s))`)を含むので、PoCL のベクトル化器には連続していることが分からない。

PoCL のキャッシュを、このプロセスだけの空のディレクトリにする(PoCL が初めて使われる前に設定する)。
こうすると、そこにあるオブジェクトはすべてこの実行でできたもの

````@example 63_cpu_kernels
if RUN && !haskey(ENV, "POCL_CACHE_DIR")
    ENV["POCL_CACHE_DIR"] = mktempdir()
end
pocl_cache() = get(ENV, "POCL_CACHE_DIR", joinpath(homedir(), ".cache", "pocl", "kcache"))
````

キャッシュの中で、名前に `pattern` を含むカーネルのオブジェクトのうち、`since`(`time()` の秒)より後に
できたもの

````@example 63_cpu_kernels
function pocl_kernel_objects(pattern; since = 0.0)
    found = String[]
    isdir(pocl_cache()) || return found
    for (root, _, files) in walkdir(pocl_cache()), f in files
        endswith(f, ".so.o") && occursin(pattern, f) && mtime(joinpath(root, f)) >= since &&
            push!(found, joinpath(root, f))
    end
    return found
end
````

逆アセンブルした命令を種類ごとに数える

````@example 63_cpu_kernels
function count_instructions(obj)
    lines = split(read(`otool -tvV $obj`, String), '\n')
    has(r) = count(l -> occursin(r, l), lines)
    return (; vector_fp = has(r"\bf(add|sub|mul|div|mla|mls|neg)\.(4s|2d)\b"),
            lane_loads_f = has(r"\bld1\.[sd]\b"), lane_loads_flags = has(r"\bld1\.b\b"),
            vector_loads = has(r"\b(ldr|ldur)\s+q\d+, \[x") + 2 * has(r"\bldp\s+q\d+, q\d+, \[x"),
            vector_stores = has(r"\b(str|stur)\s+q\d+, \[x") + 2 * has(r"\bstp\s+q\d+, q\d+, \[x"),
            stack = has(r"\[sp"))
end
````

`sim` の流れのカーネルを 1 回動かし、そのときにできたオブジェクトを数える

````@example 63_cpu_kernels
function inspect_pocl(sim)
    t = time()
    step!(sim, 1)
    return [(basename(dirname(o)), count_instructions(o)) for o in pocl_kernel_objects("stream_col"; since = t)]
end
````

## 2. 試作: x を最内側にした素直なループ

行(x 以外の添字)ごとに 1 本のループを回し、行をスレッドに分ける(`Threads.@threads`)。x = 1 と x = nx の
節点は周期境界の折り返しがあるので、今の節点関数(`stream_collide!`)をそのまま呼ぶ。その間の節点では上流の
x を折り返さずに `x - c_x` とし、y と z の折り返しは行ごとに 1 回だけ計算する。こうすると上流の読み込みが
連続したアドレスになり、LLVM が 16 バイトのベクトルの読み込みにできる。節点の計算(`moments`、`collide`)は
今のカーネルと同じ関数を呼ぶ。

上流の読み方は 2 通り試す:
- **select**: 今の CPU の形(`pull` の `Val(false)`)。フラグと自分の逆向きの値も読んで `ifelse` で選ぶ。
  静止壁があってもそのまま使える。
- **clean**: フラグも逆向きの値も読まない形。行とその上流の行に固体の節点が無いときだけ使える。

````@example 63_cpu_kernels
@inline wrapindex(s, n) = ifelse(s < 1, n, ifelse(s > n, 1, s))
````

行 `R`(x 以外の添字)の、方向ごとの上流の行

````@example 63_cpu_kernels
@inline function upstream_rows(c, R::CartesianIndex{E}, rsz::NTuple{E,Int}) where {E}
    return map(c) do cq
        @inline
        CartesianIndex(ntuple(@inline(d -> wrapindex(R[d] - cq[d+1], rsz[d])), Val(E)))
    end
end
````

行の内側の 1 節点。`rows` は `upstream_rows` の結果

````@example 63_cpu_kernels
@inline function node_update!(fnew, f, flags, lat::AbstractLattice{D,Q}, op, F, rows, x, R,
                              ::Val{Clean}) where {D,Q,Clean}
    c = velocities(lat)
    I = CartesianIndex(x, Tuple(R)...)
    fl = ntuple(Val(Q)) do q
        @inline
        J = CartesianIndex(x - c[q][1], Tuple(rows[q])...)
        @inbounds Clean ? f[J, q] : ifelse(flags[J] != LB.SOLID, f[J, q], f[I, LB.opposite(q)])
    end
    FI = LB.node_force(F, I)
    δρ, v = LB.moments(fl, lat, FI)
    fo = LB.collide(LB.local_collision(op, I), fl, δρ, v, lat, FI)
    fluid = Clean || @inbounds(flags[I]) == LB.FLUID
    LB.store!(fnew, I, ntuple(@inline(q -> ifelse(fluid, fo[q], zero(fo[q]))), Val(Q)))
    return nothing
end
````

試作の 1 ステップ(TwoGrid、静止壁)。`row!(fnew, f, flags, lat, op, F, rows, R, nx)` が行の内側を計算する
(`row!` の型を型引数にして、行ごとの呼び出しを静的にする)

````@example 63_cpu_kernels
function proto_step!(row!::R!, sim; threads = true) where {R!}
    f, fnew, flags = sim.f, sim.ftmp, sim.flags
    lat, op, F = sim.lattice, sim.collision, sim.force
    nx = size(flags, 1)
    body = R -> begin
        for x in (1, nx)
            LB.stream_collide!(fnew, f, flags, sim.ρ, sim.u, lat, op, F, LB.StaticWalls(), CartesianIndex(x, Tuple(R)...))
        end
        row!(fnew, f, flags, lat, op, F, upstream_rows(velocities(lat), R, Base.tail(size(flags))), R, nx)
    end
    rows = CartesianIndices(Base.tail(size(flags)))
    if threads
        Threads.@threads for R in rows
            body(R)
        end
    else
        foreach(body, rows)
    end
    sim.f, sim.ftmp = fnew, f
    sim.nsteps += 1
    return sim
end

function row_simd!(fnew, f, flags, lat, op, F, rows, R, nx, clean::Val)
    @inbounds @simd ivdep for x in 2:nx-1
        node_update!(fnew, f, flags, lat, op, F, rows, x, R, clean)
    end
end
row_select!(args...) = row_simd!(args..., Val(false))
row_clean!(args...) = row_simd!(args..., Val(true))
````

## 3. 上限の目安

**計算をしない版(shift)**: 同じ読み書きの形(上流から読み、自分の位置に書く)で値を写すだけ。この形の
データの動きだけでどこまで出るかの上限。

````@example 63_cpu_kernels
function row_shift!(fnew, f, flags, lat::AbstractLattice{D,Q}, op, F, rows, R, nx) where {D,Q}
    c = velocities(lat)
    @inbounds @simd ivdep for x in 2:nx-1
        I = CartesianIndex(x, Tuple(R)...)
        LB.store!(fnew, I, ntuple(@inline(q -> @inbounds(f[CartesianIndex(x - c[q][1], Tuple(rows[q])...), q])), Val(Q)))
    end
end
````

**流れの数とコピーの帯域**: LBM のカーネルは Q 本の読みと Q 本の書きの流れを同時に進める。`nstreams` 本の
流れを同時に写すコピーで、流れの数が帯域をどれだけ下げるかを見る。`NT = true` は書き込みに
ストリーミング書き込み(`STNP`、書き込み先の行をキャッシュに読み込まないことを示す命令)を使う。

LLVM の `!nontemporal` の付いたストアは、関数 1 つなら `STNP` になるが、ループの中では消えて普通の `str q`
になった。そこでインラインアセンブリで `STNP` を直接書く(16 バイトのベクトル 2 つを続けて書く)。

````@example 63_cpu_kernels
const Vec4 = NTuple{4,VecElement{Float32}}

@inline vload4(p::Ptr{Float32}) = Base.llvmcall(("""
    define <4 x float> @entry(ptr %p) #0 {
      %v = load <4 x float>, ptr %p, align 4
      ret <4 x float> %v
    }
    attributes #0 = { alwaysinline }""", "entry"), Vec4, Tuple{Ptr{Float32}}, p)

@inline vstore4(p::Ptr{Float32}, v::Vec4) = Base.llvmcall(("""
    define void @entry(ptr %p, <4 x float> %v) #0 {
      store <4 x float> %v, ptr %p, align 4
      ret void
    }
    attributes #0 = { alwaysinline }""", "entry"), Cvoid, Tuple{Ptr{Float32},Vec4}, p, v)

@inline stnp8(p::Ptr{Float32}, a::Vec4, b::Vec4) = Base.llvmcall(("""
    define void @entry(ptr %p, <4 x float> %a, <4 x float> %b) #0 {
      call void asm sideeffect "stnp \${1:q}, \${2:q}, [\$0]", "r,w,w,~{memory}"(ptr %p, <4 x float> %a, <4 x float> %b)
      ret void
    }
    attributes #0 = { alwaysinline }""", "entry"), Cvoid, Tuple{Ptr{Float32},Vec4,Vec4}, p, a, b)
````

`nstreams` 本の流れの、それぞれ先頭の `chunks × 4096` 要素を写す。写した要素の数を返す

````@example 63_cpu_kernels
function copy_streams!(dst::Vector{Float32}, src::Vector{Float32}, nstreams, ::Val{NT}) where {NT}
    n = length(src) ÷ nstreams
    chunk = 4096
    GC.@preserve dst src begin
        pd, ps = pointer(dst), pointer(src)
        Threads.@threads for k in 1:n÷chunk
            for i in 0:8:chunk-8, s in 0:nstreams-1
                j = s * n + (k - 1) * chunk + i
                a, b = vload4(ps + 4 * j), vload4(ps + 4 * j + 16)
                if NT
                    stnp8(pd + 4 * j, a, b)
                else
                    vstore4(pd + 4 * j, a)
                    vstore4(pd + 4 * j + 16, b)
                end
            end
        end
    end
    return nstreams * (n ÷ chunk) * chunk
end
````

読みと書きを数えた GB/s(中央値と最大)

````@example 63_cpu_kernels
function stream_bandwidth(nstreams, nt::Bool; bytes = QUICK ? 2^22 : 2^28, samples = 10)
    src = rand(Float32, bytes ÷ 4)
    dst = similar(src)
    fill!(dst, 0)
    m = copy_streams!(dst, src, nstreams, Val(nt))
    n = length(src) ÷ nstreams
    all(s -> view(dst, s*n+1:s*n+m÷nstreams) == view(src, s*n+1:s*n+m÷nstreams), 0:nstreams-1) ||
        error("copy_streams! is wrong")
    ts = [@elapsed(copy_streams!(dst, src, nstreams, Val(nt))) for _ in 1:samples]
    return (; median = 8m / median(ts) / 1e9, best = 8m / minimum(ts) / 1e9)
end
````

## 4. 試して入れなかったもの

**離れた 2 節点を 1 回の繰り返しで計算する(interleave2)**: 節点 1 つの計算は長い依存の鎖(δρ の和 → 速度の
割り算 → 平衡分布 → 衝突)なので、`x` と `x + h` を同じ繰り返しで計算して鎖を重ねる。

**衝突の前に分布を読み直す(reload)**: ベクトル化したループの命令の約 1/4 がスタックへの退避と読み戻し
だった。δρ と速度を出すには Q 個の分布が全部要り、そのあと衝突の計算でもう一度全部使うので、Q 個の値と
定数がレジスタに収まらない。衝突では分布を配列から読み直し、方向 `q` の値を `collide(...)[q]` で求めて
すぐ書く(使わない方向の計算は LLVM が消す)。

````@example 63_cpu_kernels
function row_interleave2!(fnew, f, flags, lat, op, F, rows, R, nx)
    h = (nx - 2) ÷ 2
    @inbounds @simd ivdep for x in 2:h+1
        node_update!(fnew, f, flags, lat, op, F, rows, x, R, Val(false))
        node_update!(fnew, f, flags, lat, op, F, rows, x + h, R, Val(false))
    end
    for x in 2h+2:nx-1
        node_update!(fnew, f, flags, lat, op, F, rows, x, R, Val(false))
    end
end

@inline function node_update_reload!(fnew, f, flags, lat::AbstractLattice{D,Q}, op, F, rows, x, R) where {D,Q}
    c = velocities(lat)
    I = CartesianIndex(x, Tuple(R)...)
    gather = @inline () -> ntuple(Val(Q)) do q
        @inline
        J = CartesianIndex(x - c[q][1], Tuple(rows[q])...)
        @inbounds ifelse(flags[J] != LB.SOLID, f[J, q], f[I, LB.opposite(q)])
    end
    FI = LB.node_force(F, I)
    δρ, v = LB.moments(gather(), lat, FI)
    fluid = @inbounds(flags[I]) == LB.FLUID
    ntuple(Val(Q)) do q
        @inline
        fo = LB.collide(LB.local_collision(op, I), gather(), δρ, v, lat, FI)[q]
        @inbounds fnew[I, q] = ifelse(fluid, fo, zero(fo))
        nothing
    end
    return nothing
end

function row_reload!(fnew, f, flags, lat, op, F, rows, R, nx)
    @inbounds @simd ivdep for x in 2:nx-1
        node_update_reload!(fnew, f, flags, lat, op, F, rows, x, R)
    end
end
````

**力の項を省く(noforce)**: ビット単位の一致をやめると何が得られるかを見るための形。体積力がゼロのとき、
Guo の力の項(`moments` の `+ F/2` と `collide` の `(1 - ω/2)(S⁺ + S⁻)`)はゼロを足すだけなので、省いても
値は変わらない。ただしゼロの符号だけは変わりうる(`-0.0 + 0.0 = +0.0`)。体積力がゼロの周期の箱でだけ使える。

````@example 63_cpu_kernels
@inline function collide_noforce(op::BGK{T}, fl::NTuple{Q,T}, δρ::T, u, lat) where {Q,T}
    ω = op.ω
    return ntuple(@inline(q -> fl[q] - ω * (fl[q] - LB.equilibrium(δρ, u, lat, q))), Val(Q))
end

@inline function collide_noforce(op::TRT{T}, fl::NTuple{Q,T}, δρ::T, u, lat) where {Q,T}
    ωp, ωm = op.ωp, op.ωm
    return ntuple(Val(Q)) do q
        @inline
        qb = LB.opposite(q)
        feq, feqb = LB.equilibrium(δρ, u, lat, q), LB.equilibrium(δρ, u, lat, qb)
        np = (fl[q] + fl[qb]) / 2 - (feq + feqb) / 2
        nm = (fl[q] - fl[qb]) / 2 - (feq - feqb) / 2
        fl[q] - ωp * np - ωm * nm
    end
end

function row_noforce!(fnew, f, flags, lat::AbstractLattice{D,Q}, op, F, rows, R, nx) where {D,Q}
    c = velocities(lat)
    @inbounds @simd ivdep for x in 2:nx-1
        I = CartesianIndex(x, Tuple(R)...)
        fl = ntuple(Val(Q)) do q
            @inline
            J = CartesianIndex(x - c[q][1], Tuple(rows[q])...)
            @inbounds ifelse(flags[J] != LB.SOLID, f[J, q], f[I, LB.opposite(q)])
        end
        δρ = LB.tuplesum(fl)
        v = LB.tuplesum(ntuple(@inline(q -> fl[q] * c[q]), Val(Q))) / (1 + δρ)
        fo = collide_noforce(op, fl, δρ, v, lat)
        fluid = @inbounds(flags[I]) == LB.FLUID
        LB.store!(fnew, I, ntuple(@inline(q -> ifelse(fluid, fo[q], zero(fo[q]))), Val(Q)))
    end
end
````

## 5. 結果が同じことの確認

試作の各形で 20 ステップ進めた分布が、`step!`(KA のカーネル)の結果と `isequal` で一致するか
(`isequal` は +0.0 と -0.0 を区別する)。周期の箱と、静止壁のある流路(体積力つき)で確かめる。
計算をしない shift は比べない。

初期の速度は x、y、z のすべてに依存し、向きも方向ごとに違う(x 方向の添字の誤りも結果に出るように)。
格子の大きさは奇数と偶数を混ぜる。`walls` は z(2 次元では y)の両端を固体にし、x 方向に体積力をかける

````@example 63_cpu_kernels
function check_sim(lat, dims, T, op; walls)
    D = length(dims)
    solid = walls ? (I...) -> I[D] == 1 || I[D] == dims[D] : nothing
    force = walls ? ntuple(d -> d == 1 ? 1e-6 : 0.0, D) : ntuple(_ -> 0, D)
    vel(I...) = ntuple(D) do d
        0.02 * sinpi(2 * (I[mod1(d + 1, D)] - 0.3d) / dims[mod1(d + 1, D)]) +
            0.01 * cospi(2 * (I[d] + 0.7) / dims[d]) * (1 + 0.1 * I[1] / dims[1])
    end
    return Simulation(lat, dims; collision = op, T, solid, force, velocity = vel)
end
````

試作 `row!` で 20 ステップ進めた分布が、`step!` で 20 ステップ進めたものと `cmp`(既定は `isequal`)で
一致するか

````@example 63_cpu_kernels
function same_as_step(row!, lat, dims, T, op; walls, cmp = isequal)
    ref = Array(step!(check_sim(lat, dims, T, op; walls), 20).f)
    sim = check_sim(lat, dims, T, op; walls)
    for _ in 1:20
        proto_step!(row!, sim)
    end
    return cmp(Array(sim.f), ref)
end

const VARIANTS_CHECKED = ("select" => row_select!, "interleave2" => row_interleave2!, "reload" => row_reload!)

function equality_report(io = stdout)
    println(io, "\n## 結果が同じか(20 ステップ後の分布、`isequal`)\n")
    for (lat, dims) in ((D2Q9(), (41, 24)), (D3Q19(), (21, 12, 9))), T in (Float32, Float64),
        op in (BGK(ν = 0.05), TRT(ν = 0.05)), walls in (false, true)
        # clean は固体の節点が無いときだけ使える
        variants = walls ? VARIANTS_CHECKED : (VARIANTS_CHECKED..., "clean" => row_clean!)
        r = [name => same_as_step(row!, lat, dims, T, op; walls) for (name, row!) in variants]
        println(io, "- ", nameof(typeof(lat)), " ", T, " ", nameof(typeof(op)), walls ? " walls+force" : " periodic", ": ",
                join(("$(k) $(v ? "same" : "DIFFERENT")" for (k, v) in r), ", "))
        all(last, r) || error("a prototype does not reproduce step!")
    end
    # noforce は体積力がゼロのときだけ値が同じ(`==`)。ゼロの符号まで同じか(`isequal`)も見る
    for (lat, dims) in ((D2Q9(), (41, 24)), (D3Q19(), (21, 12, 9))), T in (Float32, Float64), op in (BGK(ν = 0.05), TRT(ν = 0.05))
        eq = same_as_step(row_noforce!, lat, dims, T, op; walls = false, cmp = ==)
        ieq = same_as_step(row_noforce!, lat, dims, T, op; walls = false)
        println(io, "- noforce, ", nameof(typeof(lat)), " ", T, " ", nameof(typeof(op)), " periodic: ",
                eq ? "same values (==)" : "DIFFERENT values", ", ", ieq ? "same bits (isequal)" : "differs in the sign of zeros")
        eq || error("noforce changes values")
    end
    # 確認の確認: 上流の x の向きを逆にした(`x + c_x` から読む)誤った試作は、この初期値で違いが出る
    for (lat, dims) in ((D2Q9(), (41, 24)), (D3Q19(), (21, 12, 9)))
        println(io, "- (check of the check) ", nameof(typeof(lat)), ", upstream x reversed: ",
                same_as_step(row_wrong_x!, lat, dims, Float32, BGK(ν = 0.05); walls = false) ?
                "same (the check is blind)" : "different (good)")
    end
end

function row_wrong_x!(fnew, f, flags, lat::AbstractLattice{D,Q}, op, F, rows, R, nx) where {D,Q}
    c = velocities(lat)
    for x in 2:nx-1
        I = CartesianIndex(x, Tuple(R)...)
        fl = ntuple(q -> @inbounds(f[CartesianIndex(x + c[q][1], Tuple(rows[q])...), q]), Val(Q))
        FI = LB.node_force(F, I)
        δρ, v = LB.moments(fl, lat, FI)
        LB.store!(fnew, I, LB.collide(LB.local_collision(op, I), fl, δρ, v, lat, FI))
    end
end

RUN && equality_report()
````

## 6. 速さ

PROTOCOL.md の速さの条件(周期の箱、ν = 0.05 のせん断波から開始、10 ステップの予備、3 回の交互の
ラウンド × 5 サンプル、中央値と最大)で、KA のカーネル(`step!`)と試作を同じプロセスの中で交互に測る。
1 サンプルは CPU の既定(D2Q9 は 50 ステップ、D3Q19 は 20 ステップ)の `LBM_CPU63_STEPS_SCALE` 倍。
試作の 1 ステップは `proto_step!` を呼ぶ(同期は要らない)。KA は 1 ステップずつ `step!(sim, 1)` を呼ぶ。
CPU の PoCL は起動のたびに終わりを待つので同期の回数は効かず、KA は `mlups.jl`(1 回で D2Q9 は 50、
D3Q19 は 20 ステップ)の値と、ばらつきが 10% 以下の組で 4 スレッドでは 1.4% 以内、8 スレッドでは
4% 以内で一致した。

````@example 63_cpu_kernels
const ALL_CASES = QUICK ? ((D2Q9(), (128, 128), 20), (D3Q19(), (24, 24, 24), 10)) :
                  ((D2Q9(), (1000, 1000), 50), (D2Q9(), (1024, 1024), 50),
                   (D3Q19(), (120, 120, 120), 20), (D3Q19(), (128, 128, 128), 20))
````

環境変数で絞る: `LBM_CPU63_LATTICES=D3Q19`、`LBM_CPU63_TYPES=Float32`(どちらもカンマ区切り。既定はすべて)

````@example 63_cpu_kernels
_only(var) = filter(!isempty, strip.(split(get(ENV, var, ""), ",")))
const CASES = Tuple(c for c in ALL_CASES
                    if isempty(_only("LBM_CPU63_LATTICES")) || string(nameof(typeof(c[1]))) in _only("LBM_CPU63_LATTICES"))
const TYPES = Tuple(T for T in (Float32, Float64) if isempty(_only("LBM_CPU63_TYPES")) || string(T) in _only("LBM_CPU63_TYPES"))
````

`LBM_CPU63_STEPS_SCALE=2` で 1 サンプルのステップ数を 2 倍にする(速い形でもサンプルが 0.1 秒を超えるように)

````@example 63_cpu_kernels
const STEPS_SCALE = parse(Int, get(ENV, "LBM_CPU63_STEPS_SCALE", "1"))
STEPS_SCALE >= 1 || error("LBM_CPU63_STEPS_SCALE must be a positive integer")
````

形ごとの 1 ステップ。reload は D3Q19 ではベクトル化されない(LLVM のコストモデルが「得にならない」と判断する)
ので D2Q9 だけ、clean と interleave2 も D2Q9 だけ測る

````@example 63_cpu_kernels
variants(lat) = (("KA", sim -> step!(sim, 1)), ("select", sim -> proto_step!(row_select!, sim)),
                 ("shift", sim -> proto_step!(row_shift!, sim)), ("noforce", sim -> proto_step!(row_noforce!, sim)),
                 (lat isa D2Q9 ? (("clean", sim -> proto_step!(row_clean!, sim)),
                                  ("interleave2", sim -> proto_step!(row_interleave2!, sim)),
                                  ("reload", sim -> proto_step!(row_reload!, sim))) : ())...)

function time_variant(stepfun, lat, dims, T, op, steps; warmup = 10, samples = 5)
    sim = benchmark_simulation(lat, dims; collision = op, T)
    for _ in 1:warmup
        stepfun(sim)
    end
    return [@elapsed(for _ in 1:steps
                         stepfun(sim)
                     end) for _ in 1:samples]
end

function speed(; rounds = 3, samples = 5)
    configs = [(; lat, dims, steps = STEPS_SCALE * steps, T, op, name, stepfun) for (lat, dims, steps) in CASES for T in TYPES
               for op in (BGK(ν = 0.05), TRT(ν = 0.05)) for (name, stepfun) in variants(lat)]
    times = [Float64[] for _ in configs]
    loads = [Float64[] for _ in configs]
    for round in 1:rounds
        for k in (isodd(round) ? eachindex(configs) : reverse(eachindex(configs)))
            c = configs[k]
            push!(loads[k], Sys.loadavg()[1])
            append!(times[k], time_variant(c.stepfun, c.lat, c.dims, c.T, c.op, c.steps; samples))
            GC.gc()
        end
    end
    rows = Dict{String,Any}[]
    for (k, c) in enumerate(configs)
        s = sample_stats(times[k], prod(c.dims) * c.steps)
        push!(rows, Dict{String,Any}("test" => "speed", "variant" => c.name,
                                     "lattice" => string(nameof(typeof(c.lat))), "dims" => collect(c.dims),
                                     "T" => string(c.T), "collision" => string(nameof(typeof(c.op))),
                                     "streaming" => "TwoGrid", "boundary" => "periodic", "steps_per_sample" => c.steps,
                                     "rounds" => rounds, "samples_per_round" => samples,
                                     "mlups" => Dict("median" => s.median, "best" => s.best, "q1" => s.q1, "q3" => s.q3,
                                                     "spread" => s.spread, "nsamples" => s.nsamples),
                                     "traffic_bytes_per_update" => nominal_traffic(c.lat, c.T, nothing),
                                     "sample_times_s" => s.times, "loadavg_1min_per_round" => loads[k]))
    end
    return rows
end
````

表: 形ごとの中央値 MLUPS と KA との比

````@example 63_cpu_kernels
function speed_table(io, rows, ceiling)
    println(io, "\n## 速さ(MLUPS の中央値 / 最大、$(Threads.nthreads()) スレッド、周期の箱、TwoGrid)\n")
    names = unique(r["variant"] for r in rows)
    println(io, "| case | ", join(names, " | "), " | select / KA | KA % copy | select % copy |")
    println(io, "|---|", repeat("---:|", length(names) + 3))
    keyof(r) = (r["lattice"], r["dims"], r["T"], r["collision"])
    for key in unique(keyof.(rows))
        rs = Dict(r["variant"] => r for r in rows if keyof(r) == key)
        med(n) = rs[n]["mlups"]["median"]
        frac(n) = med(n) * rs[n]["traffic_bytes_per_update"] / 1e3 / ceiling
        cells = [haskey(rs, n) ? @sprintf("%.0f / %.0f", med(n), rs[n]["mlups"]["best"]) : "" for n in names]
        @printf(io, "| %s %s %s %s | %s | %.2f | %.0f%% | %.0f%% |\n", key[1], join(key[2], "×"), key[3], key[4],
                join(cells, " | "), med("select") / med("KA"), 100frac("KA"), 100frac("select"))
    end
end

function run_all(io = stdout)
    env = environment()
    print_environment(io, env)
    bw = copy_bandwidth(CPU(); bytes = QUICK ? 2^22 : 2^28)
    ceiling = max(bw.kernel.best, bw.copyto.best)
    @printf(io, "copy bandwidth (GB/s, median / best): kernel %.1f / %.1f, copyto! %.1f / %.1f\n",
            bw.kernel.median, bw.kernel.best, bw.copyto.median, bw.copyto.best)
    rows = Dict{String,Any}[]
    # PoCL の生成コード(この実行の PoCL のキャッシュは空のディレクトリなので、そこにできたものを数える)
    for (lat, T) in ((D2Q9(), Float32), (D2Q9(), Float64), (D3Q19(), Float32), (D3Q19(), Float64))
        dims = QUICK ? ntuple(_ -> 24, spacedim(lat)) : (lat isa D2Q9 ? (1000, 1000) : (120, 120, 120))
        for (wg, n) in inspect_pocl(benchmark_simulation(lat, dims; collision = BGK(ν = 0.05), T))
            println(io, "PoCL ", nameof(typeof(lat)), " ", T, " BGK (workgroup ", wg, "): ", n)
            push!(rows, Dict{String,Any}("test" => "pocl_instructions", "lattice" => string(nameof(typeof(lat))),
                                         "dims" => collect(dims), "T" => string(T), "collision" => "BGK",
                                         "workgroup" => wg, "counts" => Dict(pairs(n))))
        end
    end
    # 流れの数ごとのコピー
    println(io, "\n## 流れの数とコピーの帯域(GB/s、中央値 / 最大)\n")
    for ns in (1, 9, 19), nt in (false, true)
        b = stream_bandwidth(ns, nt)
        @printf(io, "- %2d streams, %s: %.1f / %.1f\n", ns, nt ? "STNP" : "str q", b.median, b.best)
        push!(rows, Dict{String,Any}("test" => "copy_streams", "streams" => ns, "nontemporal" => nt,
                                     "GBps" => Dict("median" => b.median, "best" => b.best)))
    end
    speed_rows = speed(; rounds = QUICK ? 1 : 3, samples = QUICK ? 2 : 5)
    speed_table(io, speed_rows, ceiling)
    append!(rows, speed_rows)
    # キャッシュに収まる格子(D2Q9 256×64、2 つの配列で 1.2 MB)での 1 スレッドあたりの速さ: 計算だけの上限
    if Threads.nthreads() == 1 && (isempty(CASES) || any(c -> c[1] isa D2Q9, CASES))
        println(io, "\n## キャッシュに収まる格子(D2Q9 256×64、BGK、MLUPS の中央値)\n")
        for T in TYPES, (name, stepfun) in variants(D2Q9())
            name in ("KA", "select", "clean", "noforce", "reload") || continue
            ts = time_variant(stepfun, D2Q9(), (256, 64), T, BGK(ν = 0.05), 1000; samples = 5)
            s = sample_stats(ts, 256 * 64 * 1000)
            @printf(io, "- %s %s: %.0f\n", T, name, s.median)
            push!(rows, Dict{String,Any}("test" => "in_cache", "variant" => name, "lattice" => "D2Q9",
                                         "dims" => [256, 64], "T" => string(T), "collision" => "BGK",
                                         "steps_per_sample" => 1000,
                                         "mlups" => Dict("median" => s.median, "best" => s.best, "spread" => s.spread),
                                         "sample_times_s" => s.times))
        end
    end
    settings = Dict{String,Any}("quick" => QUICK, "lattices" => [string(nameof(typeof(c[1]))) for c in CASES],
                                "types" => string.(collect(TYPES)), "steps_scale" => STEPS_SCALE, "copy_bandwidth_GBps" => Dict("kernel" => Dict(pairs(bw.kernel)),
                                                                              "copyto" => Dict(pairs(bw.copyto))))
    dir = QUICK ? mktempdir() : get(ENV, "LBM_BENCH_OUTDIR", joinpath(@__DIR__, "..", "benchmark", "results"))
    path = write_results(default_result_path("cpu-kernels"; tag = "t$(Threads.nthreads())", dir), "cpu-kernels", env,
                         rows; settings)
    println(io, "\nwrote ", path)
    return rows
end

RUN && run_all();
nothing #hide
````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

