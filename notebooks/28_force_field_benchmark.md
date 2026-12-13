# 一様な外力の経路の速さ(issue #101)

外力を節点ごとの配列でも受け付けるようにした変更で、一様な外力(タプル)の計算が遅くなって
いないかを確かめる。変更前の `src/`(main の版)を別のモジュール `Base0` として同じプロセスに
読み込み、同じ条件の計算を交互に複数回測る(他の計算が同じマシンで走っているので、雑音を
両方に均等にかける)。各回は `@belapsed` の最良値。

変更前の `src/` は `git archive origin/main src` で取り出したものを `BASE_SRC` に置く
(環境変数 `LBM_BASE_SRC` で場所を指定する)。scripts 環境は Adapt を直接の依存に持たないので、
取り出した版の `import Adapt` は `const Adapt = Main.LatticeBoltzmann.Adapt` に、
geometry/cad.jl の `import JSON` は `const JSON = Main.JSON` に書き換えておく。

````julia
using LatticeBoltzmann
using BenchmarkTools
using Printf
using Statistics: median
import JSON

const BASE_SRC = get(ENV, "LBM_BASE_SRC", "")
isfile(joinpath(BASE_SRC, "LatticeBoltzmann.jl")) || error("set LBM_BASE_SRC to the src/ of main")

module Base0
include(joinpath(Main.BASE_SRC, "LatticeBoltzmann.jl"))
end
const Old = Base0.LatticeBoltzmann
````

## 測るケース

静止壁の流路(上下が固体)に一様な外力。二格子と esoteric pull、2次元と3次元、小さな格子。

````julia
cases() = (
    (name = "D2Q9 1000² TRT TwoGrid", lat = :D2Q9, dims = (1000, 1000), streaming = :TwoGrid, steps = 40),
    (name = "D2Q9 1000² TRT Esoteric", lat = :D2Q9, dims = (1000, 1000), streaming = :EsotericPull, steps = 40),
    (name = "D3Q19 120³ TRT TwoGrid", lat = :D3Q19, dims = (120, 120, 120), streaming = :TwoGrid, steps = 15),
    # 小さな格子: 1ステップあたりの固定費(カーネルの起動、`force_pending` の書き込み)が目立つ
    (name = "D2Q9 64² TRT TwoGrid", lat = :D2Q9, dims = (64, 64), streaming = :TwoGrid, steps = 2000),
)

function build(M, c; force = nothing)
    lat = getfield(M, c.lat)()
    D = length(c.dims)
    n = c.dims[end]
    F = force === nothing ? ntuple(d -> d == 1 ? 1e-6 : 0.0, D) : force
    return M.Simulation(lat, c.dims; collision = M.TRT(ν = 0.05), T = Float32,
                        streaming = getfield(M, c.streaming)(), force = F,
                        solid = (I...) -> I[end] == 1 || I[end] == n)
end

mlups(sim, c) = prod(c.dims) * c.steps / (@belapsed LatticeBoltzmann.step!($sim, $(c.steps)) samples = 3 evals = 1) / 1e6
mlups_old(sim, c) = prod(c.dims) * c.steps / (@belapsed $(Old.step!)($sim, $(c.steps)) samples = 3 evals = 1) / 1e6
````

## 交互に測る

1回の測定で「変更前の一様」「変更後の一様」「変更後の配列(同じ値の一様な外力を配列で与えたもの)」を
順に測り、それを `rounds` 回繰り返す。

````julia
function compare(; rounds = 4, only = nothing)
    results = Dict{String,Vector{NTuple{3,Float64}}}()
    for c in cases()
        only === nothing || occursin(only, c.name) || continue
        old, new = build(Old, c), build(LatticeBoltzmann, c)
        D = length(c.dims)
        Farr = zeros(Float32, c.dims..., D)
        Farr[ntuple(_ -> Colon(), D)..., 1] .= 1f-6
        arr = build(LatticeBoltzmann, c; force = Farr)
        Old.step!(old, 5); LatticeBoltzmann.step!(new, 5); LatticeBoltzmann.step!(arr, 5)
        r = NTuple{3,Float64}[]
        for _ in 1:rounds
            push!(r, (mlups_old(old, c), mlups(new, c), mlups(arr, c)))
        end
        results[c.name] = r
        old = new = arr = nothing
        GC.gc()
    end
    return results
end

function report(results)
    println("Julia threads: ", Threads.nthreads())
    for c in cases()
        haskey(results, c.name) || continue
        r = results[c.name]
        @printf("%-28s  old %s\n", c.name, join((@sprintf("%6.1f", x[1]) for x in r), " "))
        @printf("%-28s  new %s\n", "", join((@sprintf("%6.1f", x[2]) for x in r), " "))
        @printf("%-28s  arr %s\n", "", join((@sprintf("%6.1f", x[3]) for x in r), " "))
        # The best (noise only slows a run down, as in benchmark/mlups.jl) and the median
        for (label, stat) in (("best", maximum), ("median", median))
            m = ntuple(k -> stat(getindex.(r, k)), 3)
            @printf("%-28s  %-6s: old %.1f, new %.1f (%+.1f%%), array %.1f (%+.1f%%)\n", "", label,
                    m[1], m[2], 100 * (m[2] / m[1] - 1), m[3], 100 * (m[3] / m[1] - 1))
        end
    end
end
````

## 雑音のない比較: 節点更新の LLVM IR

時間の測定は他の計算の影響を受けるので、カーネルの中身(節点1つ分の更新。カーネルに inline される)の
LLVM IR を変更前と変更後で比べる。関数名の通し番号などは取り除いてから比べる。比較が差を
見分けられることは、節点ごとの外力(`NodeForce`)の版と比べて確かめる(こちらは一致しない)。

````julia
using InteractiveUtils

function node_ir(M, walls, latname, T; esoteric = false, force = nothing)
    lat = getfield(M, latname)()
    D, Q = M.spacedim(lat), M.nq(lat)
    dims = ntuple(_ -> 8, D)
    f = zeros(T, dims..., Q); fnew = similar(f); flags = zeros(UInt8, dims)
    ρ = ones(T, dims); u = zeros(T, dims..., D)
    op = M.with_precision(T, M.TRT(ν = 0.05))
    F = force === nothing ? M.SVector{D,T}(ntuple(_ -> T(1e-6), D)) : force
    I = CartesianIndex(ntuple(_ -> 2, D))
    w = getfield(M, walls)()
    s = esoteric ?
        sprint(io -> code_llvm(io, M.esoteric_step!, typeof.((f, flags, ρ, u, lat, op, F, w, I, Val(false)));
                               debuginfo = :none)) :
        sprint(io -> code_llvm(io, M.stream_collide!, typeof.((fnew, f, flags, ρ, u, lat, op, F, w, I));
                               debuginfo = :none))
    return replace(s, r"julia_[A-Za-z_!0-9]+_\d+" => "julia_X", r"#\d+" => "#N", r"jl_global_\d+" => "jl_global_N",
                   r"@\"[^\"]*\"" => "@SYM", r";.*" => "")
end

function compare_ir()
    for (walls, esoteric) in ((:StaticWalls, false), (:MovingWalls, false), (:OpenBoundaries, false),
                              (:StaticWalls, true), (:MovingWalls, true)),
        lat in (:D2Q9, :D3Q19), T in (Float32, Float64)

        a = node_ir(Old, walls, lat, T; esoteric)
        b = node_ir(LatticeBoltzmann, walls, lat, T; esoteric)
        println(rpad("$walls esoteric=$esoteric $lat $T", 42), "identical IR: ", a == b)
    end
    nf = LatticeBoltzmann.NodeForce{2,Float32}(zeros(Float32, 8, 8, 2))
    println("sanity (NodeForce differs): ",
            node_ir(LatticeBoltzmann, :StaticWalls, :D2Q9, Float32; force = nf) !=
            node_ir(LatticeBoltzmann, :StaticWalls, :D2Q9, Float32))
end
````

実行例:

    ENV["LBM_BASE_SRC"] = "<main の src>"; include("scripts/28_force_field_benchmark.jl")
    compare_ir()
    report(compare(rounds = 6))

## 結果(Apple M2、Julia 1.12.5、4 スレッド、Float32、他の計算も走っている状態)

節点更新の LLVM IR は、壁の扱い 3 種類 × streaming 2 種類(esoteric は静止壁と動く壁)× D2Q9・D3Q19 ×
Float32・Float64 のすべてで、変更前と一致した(NodeForce の版とは一致しない)。

MLUPS(6 回交互に測った、最良値 / 中央値):

| ケース | 変更前 | 変更後(一様) | 変更後(同じ値の配列) |
|---|---|---|---|
| D2Q9 1000² TwoGrid | 259.1 / 245.4 | 281.5 / 246.0 (+8.7% / +0.2%) | 238.8 / 227.0 (-7.8% / -7.5%) |
| D2Q9 1000² EsotericPull | 233.2 / 221.0 | 237.6 / 229.8 (+1.9% / +4.0%) | 224.9 / 211.2 (-3.5% / -4.5%) |
| D3Q19 120³ TwoGrid | 102.2 / 83.8 | 101.0 / 84.7 (-1.2% / +1.1%) | 83.8 / 75.3 (-18.0% / -10.2%) |
| D2Q9 64² TwoGrid | 145.5 / 112.2 | 126.7 / 116.5 (-12.9% / +3.8%) | 139.4 / 108.4 (-4.2% / -3.4%) |

64² の最良値の差(-12.9%)は、変更前の1回目だけが 145.5 と外れていたため(変更前の2番目は 122.3 で、
変更後の最良値 126.7 より小さい)。64² だけ 10 回測り直すと、最良値は変更前 123.3、変更後 161.0(+30.6%)、
配列 134.0、中央値は 110.0、110.7(+0.6%)、106.0(-3.7%)で、小さな格子の最良値は外れ値で上下どちらにも
大きく振れる。1ステップあたりに増えたホスト側の処理は `Bool` のフィールドへの書き込み1つだけで、
節点更新の IR は同じ。

一様な外力の経路は雑音の範囲で変わらない。節点ごとの外力は、1節点あたり D 個の読み込みが増える分
(D2Q9 の Float32 で 1 節点 72 バイトの読み書きに 8 バイト、D3Q19 で 152 バイトに 12 バイト)遅くなる。

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

