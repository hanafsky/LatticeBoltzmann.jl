# MLUPS(Million Lattice Updates Per Second)の計測。ベンチマークスイートの出発点(issue #22)。
#
# 使い方(Metalも測るなら Metal の入った環境、たとえば scripts/ で):
#
#     include("benchmark/mlups.jl")          # 既定のケースを全部測って表を出す
#     run_mlups(; reps = 5)                  # 繰り返し回数などを変えて測り直す
#     measure_mlups(D2Q9(), (1024, 1024); collision = BGK(ν = 0.05), T = Float32)
#
# 計測の約束事:
# - 初期化(Simulationの構築)と後処理(macroscopic!)は時間に含めない
# - 最初にウォームアップを走らせ、コンパイルと最初のページ割り当てを済ませる
# - 時計を止める前にバックエンドを同期する(GPUは非同期に走るため)
# - 数回繰り返して最良値を採る(雑音は遅くなる方向にしか働かない)
#
# 注意: KernelAbstractions 0.10 の `CPU()` は POCLBackend で、カーネルはOpenCL経由で
# コンパイルされるが、実行は Julia の既定スレッドプール上で行われる。
# したがって CPU の数字は `julia -t N` に強く依存する。スレッド数を必ず併記する。

using LatticeBoltzmann
using KernelAbstractions
using Printf
using BenchmarkTools

const KA_ = KernelAbstractions

# GPUのパッケージは今の環境に入っているときだけ読み込む。
const HAS_METAL = Base.find_package("Metal") !== nothing
const HAS_CUDA = Base.find_package("CUDA") !== nothing
HAS_METAL && @eval using Metal
HAS_CUDA && @eval using CUDA

metal_backend() =
    HAS_METAL && Base.invokelatest(Metal.functional) ? Base.invokelatest(Metal.MetalBackend) : nothing
cuda_backend() =
    HAS_CUDA && Base.invokelatest(CUDA.functional) ? Base.invokelatest(CUDA.CUDABackend) : nothing

"""
    measure_mlups(lattice, dims; collision, T, backend, warmup, steps, reps)

1ケースのMLUPSを測って返す。`steps` ステップの実行を `reps` 回計った最良値。
計測の前に、明示的なウォームアップ `warmup` ステップに加えて、BenchmarkTools が
`steps` ステップを1回余分に実行する。計算の状態は計測をまたいで進み続ける。
"""
function measure_mlups(lattice, dims; collision, T = Float32, backend = CPU(),
                       warmup = 10, steps = 50, reps = 3, kwargs...)
    ## 初期化は計測の外。`kwargs` で solid や wall_velocity を渡せる
    sim = Simulation(lattice, dims; collision, T, backend, kwargs...)
    step!(sim, warmup)                                       # ウォームアップ
    KA_.synchronize(backend)
    ## `step!` はデバイスを同期してから戻るので、そのまま計れる。時間の上限を大きく取って、
    ## 遅いケースでも必ず `reps` 回計る
    best = @belapsed step!($sim, $steps) samples = reps evals = 1 seconds = 3600
    ## 発散していたら数字に意味がないので確かめる(計測の外)
    isfinite(sum(density(sim))) || error("計算が発散した: $sim")
    return prod(dims) * steps / best / 1e6
end

# 既定のケース。(格子, 寸法, 1回の計測のステップ数)
#
# 2の冪の寸法と、そうでない寸法の両方を測る。CPUでは、分布の配列をそのまま確保すると 1024^2 や
# 128^3 は 1000^2 や 120^3 のおよそ半分の速度しか出ない(Q枚の分布の読み書きが同じキャッシュ
# セットに重なる。scripts/13_cpu_performance.jl)。ライブラリは配列に余白を付けてこれを避けて
# いるので、両方を測って差がないことを見張る。
default_cases() = (
    (D2Q9(), (1024, 1024), 50),
    (D2Q9(), (1000, 1000), 50),
    (D3Q19(), (128, 128, 128), 20),
    (D3Q19(), (120, 120, 120), 20),
)

default_collisions() = (BGK(ν = 0.05), TRT(ν = 0.05))

function print_environment(io = stdout)
    println(io, "Julia ", VERSION, " / ", Sys.CPU_NAME, " / ", Sys.MACHINE)
    println(io, "Juliaのスレッド数: ", Threads.nthreads(:default), " (default) + ",
            Threads.nthreads(:interactive), " (interactive)")
    println(io, "CPUバックエンド: ", nameof(typeof(CPU())), ", 使うスレッド数 = ",
            KA_.KernelInterface.multiprocessor_count(CPU()))
    println(io, "KernelAbstractions ", pkgversion(KernelAbstractions),
            ", Metal: ", metal_backend() === nothing ? "なし" : "あり",
            ", CUDA: ", cuda_backend() === nothing ? "なし" : "あり")
end

"""
    run_mlups(; reps = 3, cases = default_cases(), collisions = default_collisions())

既定のケースを全部測り、結果の表を出して `NamedTuple` のベクトルで返す。
"""
function run_mlups(; io = stdout, reps = 3, cases = default_cases(),
                   collisions = default_collisions())
    print_environment(io)
    backends = Any[("CPU", CPU(), (Float32, Float64))]
    mb = metal_backend()
    mb === nothing || push!(backends, ("Metal", mb, (Float32,)))   # MetalにFloat64はない
    cb = cuda_backend()
    cb === nothing || push!(backends, ("CUDA", cb, (Float32, Float64)))

    results = NamedTuple[]
    @printf(io, "\n%-6s %-7s %-14s %-5s %-8s %-13s %10s\n", "backend", "lattice", "dims", "op", "T",
            "streaming", "MLUPS")
    for (name, backend, Ts) in backends, (lat, dims, steps) in cases, op in collisions, T in Ts,
        streaming in (TwoGrid(), EsotericPull())

        ## GPUは速いので、計測時間が短くなりすぎないようステップ数を増やす
        nsteps = backend isa CPU ? steps : 5 * steps
        m = measure_mlups(lat, dims; collision = op, T, backend, steps = nsteps, reps, streaming)
        r = (; backend = name, lattice = string(nameof(typeof(lat))), dims,
             collision = string(nameof(typeof(op))), T,
             streaming = string(nameof(typeof(streaming))), mlups = m)
        push!(results, r)
        @printf(io, "%-6s %-7s %-14s %-5s %-8s %-13s %10.1f\n", r.backend, r.lattice,
                join(dims, "x"), r.collision, string(T), r.streaming, m)
    end
    return results
end

if !@isdefined(MLUPS_NO_AUTORUN)
    run_mlups()
end
