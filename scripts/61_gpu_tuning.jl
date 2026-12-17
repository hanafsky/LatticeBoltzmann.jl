# # 61. GPU の細かい調整(issue #121)
#
# 流れのカーネル(`step!` が起動するもの)について、次の 3 つを試し、結果がビット単位で変わらない
# ことと速さを確かめる。
#
# 1. **添字の 32 ビット化**: 配列の中の位置(オフセット)と周期境界の折り返しを `Int32` で計算する。
# 2. **ワークグループの大きさ**: KernelAbstractions(KA)の自動の選び方と、固定の大きさ。
# 3. **流体の節点での読み込みを減らす**: 上流が固体のときに使う「自分の逆向きの値」を、
#    `ifelse` で毎回読む(今まで)か、分岐で必要なときだけ読むか。あわせて、フラグを一切読まない版も試す。
#
# 3 つとも `LatticeBoltzmann.set_kernel_tuning!` で切り替えられる(内部の設定、`src/tuning.jl`)。
#
# ## 結論(Apple M2、Metal、Float32)
#
# 数字は末尾の「計測」の節の出力から。M2 のデバイス内コピーは約 89 GB/s。どの設定でも、CPU と Metal の
# 両方で、分布・密度・速度は既定の設定とビット単位で一致した(静止壁・動く壁・開境界・補間
# バウンスバック・開口部、TwoGrid と EsotericPull)。
#
# - **読み込みを減らす(`gather`)**: 今までの `ifelse` の形(`:select`)は、上流が流体でも
#   自分の逆向きの値 `f[I, opposite(q)]` を毎回読む。分岐の形(`:branch`)にすると、同じ `Simulation`
#   の上で交互に測って D3Q19 が +3%(555 → 570 MLUPS、コピーの 97%)、D3Q27 Cumulant が +2〜8%、
#   D2Q9 が +0.3〜0.8%。D3Q27 BGK は 120³ で +5%(380 → 399)。128³ では `select` が約 376 MLUPS の
#   ときと 190〜265 MLUPS に落ちるときがあり(下の「寸法が 2 の冪のときの揺れ」)、`branch` は
#   どちらのときも 370〜401 MLUPS だったので、最大で 1.5 倍になる。CPU では分岐の形にすると
#   節点のループがベクトル化されなくなる(kernels.jl のコメント)ので、既定(`gather = :auto`)は
#   「GPU では分岐、CPU では `ifelse`」にした。同じ値を読むだけなので結果は変わらない。
# - **添字の 32 ビット化(`index32`)**: LLVM IR の 64 ビット整数演算は D3Q19 BGK で 84 個から 0 個に
#   なり、Metal のカーネルあたりの最大スレッド数(レジスタの使用量の目安)は 512 → 768 に増えた。
#   速さは D3Q27 Cumulant で +12〜16%(305 → 349、分岐の形の上で 312 → 361)と一貫して良いが、
#   D2Q9・D3Q19 の BGK・TRT では ±1% で差が無く、D3Q27 BGK は測るたびに −11%〜±0% と定まらない。
#   一様には速くならないので既定は `Int` のまま(`index32 = false`)にして、選べるようにだけした。
#   要素数が `typemax(Int32)` 以上の配列(D3Q19 で約 1.13 億節点、484³ 以上)では、設定しても
#   黙って `Int` に戻る(ArgumentError にはしない。RTX 4090 の 24 GB には D3Q19 TwoGrid で約 1.5 億節点が
#   載るので、エラーにすると動く大きさを壊す)。
# - **ワークグループの大きさ**: KA の既定は、Metal ではカーネルが許す最大(D2Q9 で 1024、D3Q19 で
#   512〜704)を x 方向から埋める。固定の大きさ((32, 4)、(128, 1)、(256, 1) など)は D2Q9 で 5% 遅く、
#   D3Q19 では ±1%。既定(`workgroupsize = nothing`)は変えない。CUDA では KA は占有率の API で選ぶ。
# - **フラグを読まない版**: 全節点が流体のときにフラグも自分の逆向きの値も読まない版を試作した。
#   分岐の形に対して D2Q9 +2%、D3Q19 +0.5%、D3Q27 −11% で、固体の無い計算にしか使えないので入れない。
# - **寸法が 2 の冪のときの揺れ**: 128³ の D3Q27 BGK の `select` は、`Simulation` を作り直すたびに
#   約 376 MLUPS か約 190〜210 MLUPS のどちらかになった(5 回の確保のうち、遅い方が 2 回、0 回、5 回と
#   計測の回ごとに違う)。120³ では起きなかった。`branch` の揺れは 370〜401 MLUPS に収まる。GPU の
#   配列には CPU のような余白(`_storage_padding`)を付けていないことと関係するかもしれないが、
#   他のアプリ(ブラウザ、画面の描画)の GPU の使用とも区別できておらず、原因は確かめていない。
#
# CUDA(RTX 4090)での計測はこのスクリプトをそのまま使う(下の「使い方」)。
#
# ## 使い方
#
# バックエンドは環境変数 `LBM_TUNE_BACKEND`(`Metal` か `CUDA`、既定は macOS で Metal、他で CUDA)で
# 選ぶ。環境には LatticeBoltzmann(この checkout)、GPU のパッケージ、KernelAbstractions、JSON が要る。
# Mac では `scripts`、NVIDIA GPU の機械では `benchmark/README.md`(How to run on an NVIDIA GPU machine)の
# `test/gpu` を使う。リポジトリの根から
#
#     julia --project=scripts scripts/61_gpu_tuning.jl                              # Mac(Metal)
#     LBM_TUNE_BACKEND=CUDA julia --project=test/gpu scripts/61_gpu_tuning.jl      # NVIDIA GPU
#
# とすると、ビット一致の確認、MLUPS の計測(いくつかの表)、生成コードの確認を順に行い、
# 表を出力して `benchmark/results/gpu-tuning-<backend>-<日時>.json` に書く(`LBM_BENCH_OUTDIR` で
# 置き場所を変えられる)。`LBM_TUNE_QUICK=1` で計測を 1 周・ワークグループは既定だけに減らす。
# `LBM_TUNE_NO_AUTORUN=1` で関数の定義だけを読み込む。

using LatticeBoltzmann, KernelAbstractions
using Printf
const LBM = LatticeBoltzmann

const BACKEND_NAME = get(ENV, "LBM_TUNE_BACKEND", Sys.isapple() ? "Metal" : "CUDA")
BACKEND_NAME in ("Metal", "CUDA") || error("LBM_TUNE_BACKEND must be Metal or CUDA, got $(repr(BACKEND_NAME))")
@eval using $(Symbol(BACKEND_NAME))
const GPUPKG = getfield(@__MODULE__, Symbol(BACKEND_NAME))
const GPU = getfield(@__MODULE__, Symbol(BACKEND_NAME, "Backend"))()   # as test/gpu/runtests.jl

# 計測は `benchmark/mlups.jl` の `measure_mlups` を使う(同じ約束事: 構築は測らない、ウォームアップ、
# 標本ごとに MLUPS に直して中央値)。

MLUPS_NO_AUTORUN = true
include(joinpath(@__DIR__, "..", "benchmark", "mlups.jl"))

# 設定を一時的に変えて `f()` を実行する。

function with_tuning(f; kwargs...)
    old = LBM.set_kernel_tuning!(; kwargs...)
    try
        return f()
    finally
        LBM.set_kernel_tuning!(old)
    end
end

# ## 1. 生成コード
#
# 流れのカーネルの LLVM IR に残る整数演算(加減乗算・比較・選択)を、64 ビットと 32 ビットに分けて数える。
# `@device_code_llvm` は Metal と CUDA の両方にある(CUDA では PTX の前の段階)。合わせて、
# カーネルが起動できる最大のワークグループ(Metal ではレジスタの使用量で決まる)を、大きさを
# 32 ずつ下げながら起動して調べる。

function count_int_ops(ir::AbstractString)
    c(pat) = count(_ -> true, eachmatch(pat, ir))
    op = "(?:add|sub|mul|shl|icmp \\w+|select i1 [^,]+,) (?:nuw |nsw )*"
    return (; i64 = c(Regex("= " * op * "i64")), i32 = c(Regex("= " * op * "i32")), loads = c(r"= load "),
            stores = c(r"store "))
end

# マクロは実行時に組み立てる(CUDA.jl の版によって名前の置き場所が違っても、読み込みは止めない)
function kernel_ir(sim; kwargs...)
    return with_tuning(; kwargs...) do
        sprint() do io
            ex = Expr(:macrocall, GlobalRef(GPUPKG, Symbol("@device_code_llvm")), LineNumberNode(@__LINE__),
                      :(io = $io), :(step!($sim, 1)))
            Core.eval(@__MODULE__, ex)
        end
    end
end

function max_workgroup(sim; kwargs...)
    for n in 1024:-32:32
        ok = with_tuning(; workgroupsize = n, kwargs...) do
            try
                step!(sim, 1)
                true
            catch
                false
            end
        end
        ok && return n
    end
    return 0
end

function code_report(io = stdout)
    println(io, "\n## 生成コード($(BACKEND_NAME)、TwoGrid、静止壁の流れのカーネル)\n")
    println(io, "| case | index32 | gather | i64 ops | i32 ops | loads | stores | max workgroup |")
    println(io, "|---|---|---|---:|---:|---:|---:|---:|")
    for (lat, op) in ((D2Q9(), BGK(ν = 0.05)), (D3Q19(), BGK(ν = 0.05)), (D3Q19(), TRT(ν = 0.05)),
                      (D3Q27(), BGK(ν = 0.05)), (D3Q27(), Cumulant(ν = 0.05)))
        sim = Simulation(lat, ntuple(_ -> 16, spacedim(lat)); collision = op, T = Float32, backend = GPU)
        for index32 in (false, true), gather in (:select, :branch)
            n = count_int_ops(kernel_ir(sim; index32, gather))
            wg = max_workgroup(sim; index32, gather)
            @printf(io, "| %s %s | %s | %s | %d | %d | %d | %d | %d |\n", nameof(typeof(lat)), nameof(typeof(op)),
                    index32, gather, n.i64, n.i32, n.loads, n.stores, wg)
        end
    end
end

# ## 2. ビット一致
#
# どの設定でも、分布・密度・速度が既定の設定とビット単位で一致することを確かめる(`isequal`)。
# 静止壁・動く壁・開境界・補間バウンスバック・開口部、TwoGrid と EsotericPull、BGK・TRT・Cumulant。
# CPU は `Int32` の添字を `step!` では使わないので、内部の `_step_tuned!` で直接起動して比べる。

function bit_channel(lat, op, streaming, backend; moving = false)
    D = spacedim(lat)
    dims = ntuple(d -> d == D ? 18 : (d == 1 ? 20 : 12), D)
    lid(I...) = I[D] == dims[D] ? ntuple(d -> d == 1 ? 0.05 : 0.0, D) : nothing
    return Simulation(lat, dims; T = Float32, backend, collision = op, streaming,
                      force = ntuple(d -> d == 1 ? 1e-5 : 0, D), solid = (I...) -> I[D] == 1 || I[D] == dims[D],
                      wall_velocity = moving ? lid : nothing,
                      velocity = (I...) -> ntuple(d -> d == 1 ? 0.01 * sinpi(2 * I[D] / dims[D]) : 0.0, D))
end

function bit_open(lat, op, backend; shape = true, openings = nothing)
    D = spacedim(lat)
    nx, n = 32, 14
    dims = ntuple(d -> d == 1 ? nx : d == D ? n : 8, D)
    wall(I...) = I[D] == 1 || I[D] == n
    y(I) = (I[D] - 1.5) / (n - 2)
    inflow(I...) = ntuple(d -> d == 1 ? 0.08 * y(I) * (1 - y(I)) : 0.0, D)
    return Simulation(lat, dims; T = Float32, backend, collision = op, solid = wall,
                      shape = shape ? Sphere(ntuple(d -> d == 1 ? 9.3 : d == D ? n / 2 + 0.2 : 4.2, D), 2.6) : nothing,
                      velocity_bc = (I...) -> I[1] == 1 && !wall(I...) ? inflow(I...) : nothing,
                      density_bc = (I...) -> I[1] == nx && !wall(I...) ? 1.0 : nothing, openings)
end

bit_cases() = [
    "D2Q9 BGK TwoGrid" => b -> bit_channel(D2Q9(), BGK(ν = 0.05), TwoGrid(), b),
    "D2Q9 TRT EsotericPull" => b -> bit_channel(D2Q9(), TRT(ν = 0.05), EsotericPull(), b),
    "D3Q19 BGK TwoGrid" => b -> bit_channel(D3Q19(), BGK(ν = 0.05), TwoGrid(), b),
    "D3Q19 TRT TwoGrid" => b -> bit_channel(D3Q19(), TRT(ν = 0.05), TwoGrid(), b),
    "D3Q19 BGK EsotericPull" => b -> bit_channel(D3Q19(), BGK(ν = 0.05), EsotericPull(), b),
    "D3Q19 TRT EsotericPull" => b -> bit_channel(D3Q19(), TRT(ν = 0.05), EsotericPull(), b),
    "D3Q27 Cumulant TwoGrid" => b -> bit_channel(D3Q27(), Cumulant(ν = 0.05), TwoGrid(), b),
    "D2Q9 TRT TwoGrid moving wall" => b -> bit_channel(D2Q9(), TRT(ν = 0.05), TwoGrid(), b; moving = true),
    "D3Q19 BGK EsotericPull moving wall" => b -> bit_channel(D3Q19(), BGK(ν = 0.05), EsotericPull(), b; moving = true),
    "D2Q9 TRT open" => b -> bit_open(D2Q9(), TRT(ν = 0.05), b; shape = false),
    "D3Q19 BGK open" => b -> bit_open(D3Q19(), BGK(ν = 0.05), b; shape = false),
    "D2Q9 TRT open + interpolated" => b -> bit_open(D2Q9(), TRT(ν = 0.05), b),
    "D3Q19 TRT open + interpolated" => b -> bit_open(D3Q19(), TRT(ν = 0.05), b),
    "D2Q9 TRT open + openings" => b -> bit_open(D2Q9(), TRT(ν = 0.05), b;
                                                openings = ((x -> x[1] < 9.3) => VelocityOpening((-0.01, 0.0)),)),
]

bit_settings() = [(index32 = false, workgroupsize = nothing, gather = :select),
                  (index32 = false, workgroupsize = nothing, gather = :branch),
                  (index32 = true, workgroupsize = nothing, gather = :select),
                  (index32 = true, workgroupsize = nothing, gather = :branch),
                  (index32 = true, workgroupsize = 32, gather = :auto)]

# `isequal` は `==` と違って +0.0 と -0.0 を区別する(NaN どうしは等しいとする)
state(sim) = (Array(sim.f), density(sim), velocity(sim))

function bit_report(io = stdout; steps = 40)
    println(io, "\n## ビット一致(既定の設定との `isequal`、$(steps) ステップ)\n")
    println(io, "| case | backend | ", join(("idx32=$(s.index32) $(s.gather) wg=$(s.workgroupsize)" for s in bit_settings()), " | "),
            " | CPU Int32 direct |")
    println(io, "|---|---|", repeat("---|", length(bit_settings()) + 1))
    allok = true
    for (name, make) in bit_cases(), (bname, backend) in (("CPU", CPU()), (BACKEND_NAME, GPU))
        ref = state(step!(make(backend), steps))
        marks = map(bit_settings()) do s
            ok = with_tuning(() -> isequal(state(step!(make(backend), steps)), ref); s...)
            allok &= ok
            ok ? "yes" : "**NO**"
        end
        direct = if backend isa CPU
            sim = make(backend)
            foreach(_ -> LBM._step_tuned!(sim, Val(true), true, nothing, 1), 1:steps)
            ok = isequal(state(sim), ref)
            allok &= ok
            ok ? "yes" : "**NO**"
        else
            "-"
        end
        println(io, "| $name | $bname | ", join(marks, " | "), " | $direct |")
    end
    println(io, "\nall equal: ", allok)
    return allok
end

# ## 3. MLUPS
#
# #111 の条件(`benchmark/PROTOCOL.md`): 周期境界の箱、Float32、D2Q9 1024² と D3Q19 128³、BGK と TRT、
# TwoGrid と EsotericPull。添字の幅 × 読み込みの形 × ワークグループの大きさの組み合わせを、
# 周回ごとに順番を入れ替えて測る(`run_mlups` と同じ)。EsotericPull の静止壁は自分の逆向きの値を
# 読まない(1 か所しか読まない)ので、読み込みの形の軸は TwoGrid だけ。
# 参考に、帯域から離れていた D3Q27 の BGK と Cumulant(128³、TwoGrid)も、ワークグループは既定だけで測る。
#
# 表の「vs default」は、新しい既定(`Int`、GPU では `gather = :branch`、KA のワークグループ)に対する比。
# 今までの既定は `Int`・`select`・auto の行。
#
# 1 標本の長さが 0.1 秒を下回らないように、標本あたりのステップ数は既定の設定での予備の計測から決める
# (目安 0.25 秒)。

const QUICK = get(ENV, "LBM_TUNE_QUICK", "0") == "1"

workgroup_choices(D) = QUICK ? (nothing,) :
    D == 2 ? (nothing, (32, 4), (128, 1), (256, 1)) : (nothing, (32, 4, 1), (128, 1, 1), (256, 1, 1))

function tuning_configs()
    configs = Any[]
    for (lat, dims) in ((D2Q9(), (1024, 1024)), (D3Q19(), (128, 128, 128))), op in (BGK(ν = 0.05), TRT(ν = 0.05)),
        streaming in (TwoGrid(), EsotericPull())

        gathers = streaming isa TwoGrid ? (:select, :branch) : (:auto,)
        for index32 in (false, true), gather in gathers, wg in workgroup_choices(length(dims))
            push!(configs, (; lat, dims, op, streaming, index32, gather, wg))
        end
    end
    for op in (BGK(ν = 0.05), Cumulant(ν = 0.05)), index32 in (false, true), gather in (:select, :branch)
        push!(configs, (; lat = D3Q27(), dims = (128, 128, 128), op, streaming = TwoGrid(), index32, gather, wg = nothing))
    end
    return configs
end

case_key(c) = (nameof(typeof(c.lat)), c.dims, nameof(typeof(c.op)), nameof(typeof(c.streaming)))
case_name(c) = join((nameof(typeof(c.lat)), join(c.dims, "x"), nameof(typeof(c.op)), nameof(typeof(c.streaming))), " ")

# 予備の計測: 既定の設定で 20 ステップを測り(2 回目)、`target` 秒になるステップ数を返す

function probe_steps(c; target = 0.25)
    sim = benchmark_simulation(c.lat, c.dims; collision = c.op, T = Float32, backend = GPU, streaming = c.streaming)
    step!(sim, 20)
    t = @elapsed step!(sim, 20)
    return clamp(round(Int, target / (t / 20)), 20, 20_000)
end

function run_tuning(; io = stdout, rounds = QUICK ? 1 : 3, samples = 5, warmup = 10,
                    output = default_result_path("gpu-tuning-$BACKEND_NAME"))
    env = environment(; note = "scripts/61_gpu_tuning.jl")
    print_environment(io, env)
    bw = copy_bandwidth(GPU)
    ceiling = max(bw.kernel.best, bw.copyto.best)
    @printf(io, "%s copy bandwidth (GB/s, best): kernel %.1f, copyto! %.1f\n", BACKEND_NAME, bw.kernel.best,
            bw.copyto.best)

    configs = tuning_configs()
    steps = Dict(k => probe_steps(c) for (k, c) in Dict(case_key(c) => c for c in configs))
    times = [Float64[] for _ in configs]
    extra = Vector{Any}(undef, length(configs))
    for round in 1:rounds
        order = isodd(round) ? eachindex(configs) : reverse(eachindex(configs))
        for k in order
            c = configs[k]
            m = with_tuning(; index32 = c.index32, gather = c.gather, workgroupsize = c.wg) do
                measure_mlups(c.lat, c.dims; collision = c.op, T = Float32, backend = GPU, streaming = c.streaming,
                              warmup, steps = steps[case_key(c)], samples)
            end
            append!(times[k], m.times)
            extra[k] = m
            GC.gc()
        end
    end

    rows = Dict{String,Any}[]
    println(io, "\n## MLUPS ($BACKEND_NAME, Float32, median of $(rounds * samples) samples)\n")
    println(io, "| case | index | gather | workgroup | MLUPS | spread | GB/s | % copy | vs default |")
    println(io, "|---|---|---|---|---:|---:|---:|---:|---:|")
    stats = [sample_stats(times[k], prod(c.dims) * steps[case_key(c)]) for (k, c) in enumerate(configs)]
    isdefault(c) = !c.index32 && c.wg === nothing && c.gather in (:auto, :branch)
    for (k, c) in enumerate(configs)
        s = stats[k]
        base = findfirst(j -> case_key(configs[j]) == case_key(c) && isdefault(configs[j]), eachindex(configs))
        gbs = s.median * 1e6 * extra[k].traffic_per_update / 1e9
        @printf(io, "| %s | %s | %s | %s | %.1f | %.1f%% | %.1f | %.0f%% | %.3f |\n", case_name(c),
                c.index32 ? "Int32" : "Int", c.gather, c.wg === nothing ? "auto" : string(c.wg), s.median, 100s.spread,
                gbs, 100gbs / ceiling, s.median / stats[base].median)
        push!(rows, Dict{String,Any}("lattice" => string(nameof(typeof(c.lat))), "dims" => collect(c.dims),
                                     "collision" => string(nameof(typeof(c.op))),
                                     "streaming" => string(nameof(typeof(c.streaming))), "index32" => c.index32,
                                     "gather" => string(c.gather),
                                     "workgroupsize" => c.wg === nothing ? nothing : collect(c.wg),
                                     "steps_per_sample" => steps[case_key(c)],
                                     "mlups" => Dict("median" => s.median, "best" => s.best, "q1" => s.q1, "q3" => s.q3,
                                                     "spread" => s.spread, "nsamples" => s.nsamples),
                                     "sample_times_s" => s.times, "bandwidth_GBps_median" => gbs,
                                     "fraction_of_copy_median" => gbs / ceiling,
                                     "ratio_to_default" => s.median / stats[base].median))
    end
    if output !== nothing
        settings = Dict{String,Any}("rounds" => rounds, "samples" => samples, "warmup" => warmup,
                                    "backend" => BACKEND_NAME,
                                    "copy_bandwidth_GBps" => Dict("kernel" => Dict(pairs(bw.kernel)),
                                                                  "copyto" => Dict(pairs(bw.copyto))))
        write_results(output, "gpu-tuning", env, rows; settings)
        println(io, "\nwrote ", output)
    end
    return rows
end

# ## 3b. 同じ `Simulation` で設定だけを切り替える計測
#
# 3 の表は設定ごとに `Simulation` を作り直す。M2 では他のアプリ(ブラウザ、画面の描画)も GPU を使うので、
# 周回ごとに速さが 1〜2 割揺れることがあり、`select` の形はその揺れを受けやすかった。ここでは
# 1 つの `Simulation` の上で、添字の幅と読み込みの形の 4 通りを周回ごとに順番を入れ替えながら
# 交互に測る(ワークグループは既定)。

function same_sim_report(io = stdout; rounds = 4, reps = 3)
    println(io, "\n## 同じ Simulation で切り替え($(BACKEND_NAME)、TwoGrid、128³、MLUPS の中央値(最小–最大))\n")
    sets = [(false, :select), (false, :branch), (true, :select), (true, :branch)]
    println(io, "| case | ", join(("$(i ? "Int32" : "Int") $g" for (i, g) in sets), " | "), " |")
    println(io, "|---|", repeat("---:|", length(sets)))
    for (lat, op) in ((D3Q19(), BGK(ν = 0.05)), (D3Q19(), TRT(ν = 0.05)), (D3Q27(), BGK(ν = 0.05)),
                      (D3Q27(), Cumulant(ν = 0.05)))
        dims = (128, 128, 128)
        steps = probe_steps((; lat, dims, op, streaming = TwoGrid()))
        sim = benchmark_simulation(lat, dims; collision = op, T = Float32, backend = GPU)
        for (i, g) in sets
            with_tuning(() -> step!(sim, 10); index32 = i, gather = g)
        end
        r = Dict(s => Float64[] for s in sets)
        for k in 1:rounds, s in (isodd(k) ? sets : reverse(sets))
            with_tuning(; index32 = s[1], gather = s[2]) do
                for _ in 1:reps
                    push!(r[s], prod(dims) * steps / @elapsed(step!(sim, steps)) / 1e6)
                end
            end
        end
        cell(x) = @sprintf("%.1f (%.1f–%.1f)", sort(x)[(end + 1) ÷ 2], minimum(x), maximum(x))
        println(io, "| ", nameof(typeof(lat)), " ", nameof(typeof(op)), " | ", join((cell(r[s]) for s in sets), " | "), " |")
    end
end

# ## 3c. 配列を確保し直したときの揺れ(寸法が 2 の冪)
#
# 3 と 3b で D3Q27 BGK の `select` の値が計測の回ごとに大きく違った(約 260 と約 376)。同じ設定のまま
# `Simulation` を作り直して測ると、128³ では確保のたびに 2 つの値のどちらかになり、120³ では揺れない。
# GPU の配列には CPU のような余白(`_storage_padding`)を付けていないので、方向ごとの面(128³ × 4 B =
# 8 MiB 間隔)がキャッシュの同じ場所に重なるかどうかが、確保された場所で変わるのかもしれない
# (確かめていない)。`select` は読み込みの流れの数が 2 倍なので影響を受けやすい。

function realloc_report(io = stdout; allocations = 5)
    println(io, "\n## 確保し直したときの揺れ($(BACKEND_NAME)、D3Q27 BGK、TwoGrid、確保ごとの MLUPS)\n")
    println(io, "| dims | gather | MLUPS per allocation |")
    println(io, "|---|---|---|")
    for dims in ((128, 128, 128), (120, 120, 120)), g in (:select, :branch)
        steps = probe_steps((; lat = D3Q27(), dims, op = BGK(ν = 0.05), streaming = TwoGrid()))
        r = map(1:allocations) do _
            sim = benchmark_simulation(D3Q27(), dims; collision = BGK(ν = 0.05), T = Float32, backend = GPU)
            x = with_tuning(; gather = g) do
                step!(sim, 10)
                sort([prod(dims) * steps / @elapsed(step!(sim, steps)) / 1e6 for _ in 1:3])[2]
            end
            sim = nothing
            GC.gc()
            x
        end
        println(io, "| ", join(dims, "x"), " | $g | ", join((@sprintf("%.0f", x) for x in r), " "), " |")
    end
end

# ## 4. フラグを一切読まない版(試作、ライブラリには入れない)
#
# 全節点が流体だと分かっていれば、`pull` はフラグも自分の逆向きの値も読まずに済む。その上限を、
# ライブラリの関数を組み合わせたカーネルで測り、既定(GPU では分岐の形)と比べる。周期境界の箱だけ。

@inline function pull_all_fluid(f, lat::LBM.AbstractLattice{D,Q}, I, sz) where {D,Q}
    c = LBM.velocities(lat)
    return ntuple(Val(Q)) do q
        @inline
        @inbounds f[LBM.upstream(I, c[q], sz), q]
    end
end

@inline function step_all_fluid!(fnew, f, flags, lat::LBM.AbstractLattice{D,Q}, op, F, I) where {D,Q}
    fl = pull_all_fluid(f, lat, I, size(flags))
    FI = LBM.node_force(F, I)
    δρ, v = LBM.moments(fl, lat, FI)
    LBM.store!(fnew, I, LBM.collide(LBM.local_collision(op, I), fl, δρ, v, lat, FI))
    return nothing
end

@kernel inbounds = true function all_fluid_kernel!(fnew, @Const(f), @Const(flags), lat, op, F)
    I = @index(Global, Cartesian)
    step_all_fluid!(fnew, f, flags, lat, op, F, I)
end

function steps_all_fluid!(sim, n)
    kernel! = all_fluid_kernel!(sim.backend)
    for _ in 1:n
        kernel!(sim.ftmp, sim.f, sim.flags, sim.lattice, sim.collision, sim.force; ndrange = size(sim.flags))
        sim.f, sim.ftmp = sim.ftmp, sim.f
    end
    KernelAbstractions.synchronize(sim.backend)
    return sim
end

function all_fluid_report(io = stdout; rounds = 3, samples = 5)
    println(io, "\n## フラグを読まない版($(BACKEND_NAME)、周期境界、TwoGrid、MLUPS の中央値)\n")
    println(io, "| case | select | branch (default) | no flags | no flags / branch |")
    println(io, "|---|---:|---:|---:|---:|")
    for (lat, dims) in ((D2Q9(), (1024, 1024)), (D3Q19(), (128, 128, 128)), (D3Q27(), (128, 128, 128)))
        sim = benchmark_simulation(lat, dims; collision = BGK(ν = 0.05), T = Float32, backend = GPU)
        steps = probe_steps((; lat, dims, op = BGK(ν = 0.05), streaming = TwoGrid()))
        runs = (() -> with_tuning(() -> step!(sim, steps); gather = :select),
                () -> with_tuning(() -> step!(sim, steps); gather = :branch),
                () -> steps_all_fluid!(sim, steps))
        foreach(r -> r(), runs)                    # compile and warm up
        times = [Float64[] for _ in runs]
        for _ in 1:rounds, (k, r) in enumerate(runs), _ in 1:samples
            push!(times[k], @elapsed r())
        end
        m = [sample_stats(t, prod(dims) * steps).median for t in times]
        @printf(io, "| %s %s BGK | %.1f | %.1f | %.1f | %.3f |\n", nameof(typeof(lat)), join(dims, "x"), m..., m[3] / m[2])
    end
end

# ## 計測
#
# ビット一致 → MLUPS → 同じ Simulation での切り替え → 確保し直したときの揺れ → フラグを読まない版 →
# 生成コードの順に行う。ビット一致が崩れたら計測はしない。生成コードの節は最後にして、失敗しても
# (Mac で試せない CUDA の経路)警告だけにする。

if get(ENV, "LBM_TUNE_NO_AUTORUN", "0") != "1"
    bit_report() || error("some setting changed the result")
    run_tuning()
    same_sim_report()
    realloc_report()
    all_fluid_report()
    try
        code_report()
    catch err
        @warn "the generated-code report failed" exception = (err, catch_backtrace())
    end
end
