```@meta
EditURL = "../scripts/64_no_force.jl"
```

# 64. 体積力がないときに力の項を省く(issue #119)

63 の結論で、ビット単位の一致を保ったままでは CPU 専用のカーネルの得は小さく、大きく効くのは
「体積力がゼロのとき Guo の力の項を省く」ことだけだった。これを共通のカーネル(CPU と GPU)に入れた:
一様な力がゼロのシミュレーションでは、`step!` がカーネルに力の代わりに `NoForce{D,T}()` を渡し、
`moments` と BGK、TRT の衝突が力の項を計算しない(型で選ぶので、ループの中に分岐はない)。
他の衝突演算子にはゼロの力を渡すので、今までと同じ計算になる。結果が変わりうるのはゼロの符号と、
発散した後の NaN / Inf だけ(`test/no_force.jl` で、確かめたすべての組で `isequal` まで一致)。

このスクリプトは、同じプロセスの中で 2 つの経路を交互に測る:

- force: 力の項を計算する今までの経路。内部の関数 `_step_gather!(sim, gather, n, sim.force)` に
  ゼロの力をそのまま渡す
- noforce: `step!`(`NoForce` を渡す新しい経路)

条件は PROTOCOL.md の速さの測り方(周期の箱、ν = 0.05 のせん断波から開始、10 ステップの予備、
3 回の交互のラウンド × 5 サンプル、中央値と最大、ばらつきが 10% を超える組は使わない)。

## 結論

**CPU では速くなる組と大きく遅くなる組がある。Metal では変わらない。** 結果は
`benchmark/results/no-force-*.json`(ばらつきが 10% を超える組は使わない)。

- Metal: noforce / force は 24 組すべてで 0.99〜1.03。もともとコピーの 94〜97% の帯域で動いているので、
  計算を減らしても変わらない。
- CPU(4、8 スレッド): 格子、ストリーミング、精度、衝突の 16 の組み合わせのうち 7 で 1.09〜1.70 倍、
  5 で 0.57〜0.86 倍(遅くなる)、残りの 4 は 0.92〜1.15 倍。遅くなるのは EsotericPull の Float32 BGK、
  EsotericPull の Float64 TRT、D3Q19 TwoGrid の Float64 BGK など。
- 原因は PoCL のベクトル化(4 節、`no-force-pocl-CPU-*.json`): 遅くなる組はすべて、力の項があるときは
  ベクトル化されていたカーネルが、力の項を省くとスカラーのループのままになる(ベクトルの浮動小数点の命令が
  0)。PoCL はワークアイテムのループをベクトル化するかをカーネルごとに判断し、計算が減ると
  スカラーを選ぶことが増える。大きく速くなるのは、ベクトル化されたままの組か、もともとスカラーだった組:
  EsotericPull の Float64 BGK(#59 の遅い組)は力の項の有無にかかわらずベクトル化されておらず
  (#59 で速さから推測したことが逆アセンブルで確かめられた)、力の項を省くとスカラーの演算が減る
  (D2Q9 で 239 → 146)。
- 63 の試作で同じ省略が 1.6〜1.9 倍だったのは、Julia の LLVM がどの組もベクトル化したため。共通の
  カーネルでは PoCL の判断しだいになる。

## 使い方

    julia -t 4 --project=scripts scripts/64_no_force.jl
    LBM_NF_BACKEND=Metal julia --project=scripts scripts/64_no_force.jl
    LBM_NF_INSPECT=1 julia -t 4 --project=scripts scripts/64_no_force.jl

`benchmark/results/no-force-<backend>-t<N>-<時刻>.json`(`LBM_NF_INSPECT=1` では
`no-force-pocl-CPU-<時刻>.json`)に結果を書く。`NF64_NO_AUTORUN = true` を
定義してから `include` すると関数だけを読み込む。`LBM_NF_QUICK=1` で小さな格子の短い確認になる
(ファイルは一時ディレクトリへ)。`LBM_NF_STEPS_SCALE` で 1 サンプルのステップ数を何倍かにする。

````@example 64_no_force
using LatticeBoltzmann, KernelAbstractions, Printf, Statistics
const LB = LatticeBoltzmann

const MLUPS_NO_AUTORUN = true
include(joinpath(@__DIR__, "..", "benchmark", "mlups.jl"))    # benchmark_simulation, common.jl

const RUN = !(@isdefined(NF64_NO_AUTORUN) && NF64_NO_AUTORUN)
const QUICK = get(ENV, "LBM_NF_QUICK", "") == "1"
const STEPS_SCALE = parse(Int, get(ENV, "LBM_NF_STEPS_SCALE", "1"))
STEPS_SCALE >= 1 || error("LBM_NF_STEPS_SCALE must be a positive integer")
````

## 1. 測る経路と組

2 つの経路の 1 回の呼び出しは、どちらも最後にデバイスの終わりを待つ(`_step!` の `KA.synchronize`)。

````@example 64_no_force
force_path!(sim, n) = LB._step_gather!(sim, LB._branch_gather(sim.backend), n, sim.force)
noforce_path!(sim, n) = step!(sim, n)
const PATHS = (("force", force_path!), ("noforce", noforce_path!))

function backend_choice()
    name = get(ENV, "LBM_NF_BACKEND", "CPU")
    name == "CPU" && return ("CPU", CPU(), (Float32, Float64), 1)
    name == "Metal" || error("LBM_NF_BACKEND must be CPU or Metal")
    mb = metal_backend()
    mb === nothing && error("Metal is not functional in this session")
    return ("Metal", mb, (Float32,), 5)       # GPUs: 5 times as many steps per sample (PROTOCOL.md)
end

const CASES = QUICK ? ((D2Q9(), (128, 128), 20), (D3Q19(), (24, 24, 24), 10)) :
              ((D2Q9(), (1000, 1000), 50), (D2Q9(), (1024, 1024), 50), (D2Q9(), (2000, 2000), 50),
               (D2Q9(), (2048, 2048), 50), (D3Q19(), (120, 120, 120), 20), (D3Q19(), (128, 128, 128), 20))

function time_path(path!, lat, dims, T, op, streaming, backend, steps; warmup = 10, samples = 5)
    sim = benchmark_simulation(lat, dims; collision = op, T, backend, streaming)
    @assert LB._kernel_force(sim) isa LB.NoForce
    path!(sim, warmup)
    times = [@elapsed(path!(sim, steps)) for _ in 1:samples]
    ρ, u = density(sim), velocity(sim)
    (all(isfinite, ρ) && all(isfinite, u) && maximum(abs, u) < 0.1) || error("diverged")
    return times
end
````

## 2. 交互に測る

````@example 64_no_force
function measure(; rounds = 3, samples = 5)
    bname, backend, types, gscale = backend_choice()
    configs = [(; lat, dims, steps = gscale * STEPS_SCALE * steps, T, op, streaming, name, path!)
               for (lat, dims, steps) in CASES for T in types for op in (BGK(ν = 0.05), TRT(ν = 0.05))
               for streaming in (TwoGrid(), EsotericPull()) for (name, path!) in PATHS]
    times = [Float64[] for _ in configs]
    loads = [Float64[] for _ in configs]
    for round in 1:rounds
        for k in (isodd(round) ? eachindex(configs) : reverse(eachindex(configs)))
            c = configs[k]
            push!(loads[k], Sys.loadavg()[1])
            append!(times[k], time_path(c.path!, c.lat, c.dims, c.T, c.op, c.streaming, backend, c.steps; samples))
            GC.gc()
        end
    end
    rows = Dict{String,Any}[]
    for (k, c) in enumerate(configs)
        s = sample_stats(times[k], prod(c.dims) * c.steps)
        push!(rows, Dict{String,Any}("test" => "speed", "path" => c.name, "backend" => bname,
                                     "lattice" => string(nameof(typeof(c.lat))), "dims" => collect(c.dims),
                                     "T" => string(c.T), "collision" => string(nameof(typeof(c.op))),
                                     "streaming" => string(nameof(typeof(c.streaming))), "boundary" => "periodic",
                                     "steps_per_sample" => c.steps, "rounds" => rounds, "samples_per_round" => samples,
                                     "mlups" => Dict("median" => s.median, "best" => s.best, "q1" => s.q1, "q3" => s.q3,
                                                     "spread" => s.spread, "nsamples" => s.nsamples),
                                     "traffic_bytes_per_update" => nominal_traffic(c.lat, c.T, nothing),
                                     "sample_times_s" => s.times, "loadavg_1min_per_round" => loads[k]))
    end
    return bname, backend, rows
end
````

## 3. 表と結果のファイル

表は中央値の MLUPS と noforce / force の比。ばらつきが 10% を超える組には † を付ける。

````@example 64_no_force
function table(io, rows, ceiling)
    keyof(r) = (r["lattice"], r["dims"], r["T"], r["collision"], r["streaming"])
    println(io, "| case | force | noforce | noforce / force | noforce: GB/s, % of copy |")
    println(io, "|---|---:|---:|---:|---:|")
    for key in unique(keyof.(rows))
        rs = Dict(r["path"] => r for r in rows if keyof(r) == key)
        f, n = rs["force"], rs["noforce"]
        mark(r) = r["mlups"]["spread"] > 0.10 ? " †" : ""
        gb = n["mlups"]["median"] * n["traffic_bytes_per_update"] / 1e3
        @printf(io, "| %s %s %s %s %s | %.0f%s | %.0f%s | %.2f | %.0f, %.0f%% |\n", key[1], join(key[2], "×"), key[3],
                key[4], key[5], f["mlups"]["median"], mark(f), n["mlups"]["median"], mark(n),
                n["mlups"]["median"] / f["mlups"]["median"], gb, 100gb / ceiling)
    end
end

function run_all(io = stdout)
    env = environment()
    print_environment(io, env)
    bname, backend, _, _ = backend_choice()
    bw = copy_bandwidth(backend; bytes = QUICK ? 2^22 : 2^28)
    ceiling = max(bw.kernel.best, bw.copyto.best)
    @printf(io, "copy bandwidth (GB/s, median / best): kernel %.1f / %.1f, copyto! %.1f / %.1f\n",
            bw.kernel.median, bw.kernel.best, bw.copyto.median, bw.copyto.best)
    bname, _, rows = measure(; rounds = QUICK ? 1 : 3, samples = QUICK ? 2 : 5)
    println(io, "\n## $(bname)、$(Threads.nthreads()) スレッド、周期の箱(MLUPS の中央値)\n")
    table(io, rows, ceiling)
    settings = Dict{String,Any}("quick" => QUICK, "steps_scale" => STEPS_SCALE, "backend" => bname,
                                "copy_bandwidth_GBps" => Dict("kernel" => Dict(pairs(bw.kernel)),
                                                              "copyto" => Dict(pairs(bw.copyto))))
    dir = QUICK ? mktempdir() : get(ENV, "LBM_BENCH_OUTDIR", joinpath(@__DIR__, "..", "benchmark", "results"))
    tag = bname == "CPU" ? "CPU-t$(Threads.nthreads())" : bname
    path = write_results(default_result_path("no-force"; tag, dir), "no-force", env, rows; settings)
    println(io, "\nwrote ", path)
    return rows
end
````

## 4. PoCL が作ったコード

63 の 1 節と同じく、PoCL がキャッシュしたカーネルのオブジェクトを `otool` で逆アセンブルし、命令を数える。
空のキャッシュのディレクトリ(`POCL_CACHE_DIR`)で始めたプロセスで、経路ごとに 1 ステップ進め、その後に
できたオブジェクトを数える。`LBM_NF_INSPECT=1` で、速さの代わりにこれを行う。

````@example 64_no_force
const INSPECT = get(ENV, "LBM_NF_INSPECT", "") == "1"
INSPECT && !haskey(ENV, "POCL_CACHE_DIR") && (ENV["POCL_CACHE_DIR"] = mktempdir())

pocl_cache() = get(ENV, "POCL_CACHE_DIR", joinpath(homedir(), ".cache", "pocl", "kcache"))
function pocl_objects(; since)
    found = String[]
    isdir(pocl_cache()) || return found
    for (root, _, files) in walkdir(pocl_cache()), f in files
        endswith(f, ".so.o") && mtime(joinpath(root, f)) >= since && push!(found, joinpath(root, f))
    end
    return found
end
function count_instructions(obj)
    lines = split(read(`otool -tvV $obj`, String), '\n')
    has(r) = count(l -> occursin(r, l), lines)
    return (; vector_fp = has(r"\bf(add|sub|mul|div|mla|mls|neg)\.(4s|2d)\b"),
            scalar_fp = has(r"\bf(add|sub|mul|div|madd|msub|nmul)\s+[sd]\d+"),
            lane_loads = has(r"\bld1\.[sdb]\b"), lane_stores = has(r"\bst1\.[sd]\b"),
            vector_loads = has(r"\b(ldr|ldur)\s+q\d+, \[x") + 2 * has(r"\bldp\s+q\d+, q\d+, \[x"),
            vector_stores = has(r"\b(str|stur)\s+q\d+, \[x") + 2 * has(r"\bstp\s+q\d+, q\d+, \[x"),
            stack = has(r"\[sp"), lines = length(lines))
end

function inspect_paths(; dims2 = (1000, 1000), dims3 = (120, 120, 120))
    rows = Dict{String,Any}[]
    for (lat, dims) in ((D2Q9(), dims2), (D3Q19(), dims3)), T in (Float32, Float64),
        op in (BGK(ν = 0.05), TRT(ν = 0.05)), streaming in (TwoGrid(), EsotericPull()), (name, path!) in PATHS

        sim = benchmark_simulation(lat, dims; collision = op, T, streaming)
        sleep(1.1)        # mtime has a resolution of one second on some file systems
        t = time()
        path!(sim, 2)     # both parities of EsotericPull
        objs = filter(o -> !occursin("macroscopic", o), pocl_objects(; since = t))
        for o in objs
            n = count_instructions(o)
            @printf("%-5s %-6s %-7s %-3s %-12s %-7s %s\n", nameof(typeof(lat)), T, nameof(typeof(op)), "",
                    nameof(typeof(streaming)), name, n)
            push!(rows, Dict{String,Any}("test" => "pocl_instructions", "path" => name,
                                         "lattice" => string(nameof(typeof(lat))), "T" => string(T),
                                         "collision" => string(nameof(typeof(op))),
                                         "streaming" => string(nameof(typeof(streaming))),
                                         "workgroup" => basename(dirname(o)), "counts" => Dict(pairs(n))))
        end
    end
    return rows
end

function write_inspection(rows = inspect_paths())
    env = environment()
    settings = Dict{String,Any}("dims" => Dict("D2Q9" => [1000, 1000], "D3Q19" => [120, 120, 120]))
    path = write_results(default_result_path("no-force-pocl"; tag = "CPU"), "no-force-pocl", env, rows; settings)
    println("wrote ", path)
    return rows
end

RUN && (INSPECT ? write_inspection() : run_all());
nothing #hide
````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

