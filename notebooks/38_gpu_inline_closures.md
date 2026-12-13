# GPU のカーネルに残る無名関数の呼び出し(issue #129)

CUDA の PTX(v0.2.0)で、`to_moments`(Cumulant)、`higher_coefficients`(D3Q19 の
RecursiveRegularized)、`open_boundary`(開境界)の無名関数が inline されず、`call.uni` で
節点ごとに呼ばれていた。PR #70 で do ブロックに入れた `@inline` を、`q -> …` の形の
無名関数にも入れる。

ここでは Metal で同じことを確かめる。Metal.jl には PTX に当たる `@device_code_agx` は無い
(`@device_code_llvm`、`@device_code_air`、`@device_code_metal` などはある)。そこで次の 2 つを見る。

- Julia の最適化後の IR(`@device_code_typed` と同じもの)に残る `invoke`。Julia が inline
  しなかった関数の呼び出しで、CUDA ではこれが LLVM でも inline されずに `call.uni` になった。
  例外を投げる関数(`throw_boundserror` など、名前が `throw` で始まるもの)は数えない。
- GPUCompiler が最適化した後の LLVM IR(AIR に変換する前)に残る `call @julia_…`。

実行: `include("scripts/38_gpu_inline_closures.jl")`(scripts 環境、Metal が使えること)。

````julia
using LatticeBoltzmann
using Metal
using KernelAbstractions
using Printf

const MTL = MetalBackend()
const GPUC = Metal.GPUCompiler
````

## 1. カーネルの中の関数呼び出しを数える

`f()` の中で新しくコンパイルされたカーネルを集め、カーネルごとに Julia の IR の `invoke` と
LLVM IR の `call @julia_…` を数える。キャッシュ済みのカーネルは出てこないので、型の組が
まだコンパイルされていないものを渡す(新しいセッションで最初に呼ぶ)。

````julia
callee_name(ex::Expr) = string(ex.args[1] isa Core.CodeInstance ? ex.args[1].def.def : ex.args[1])

function julia_invokes(job)
    ci = only(GPUC.code_typed(job)).first
    calls = [callee_name(s) for s in ci.code if s isa Expr && s.head === :invoke]
    return filter(n -> !occursin(r"\bthrow|throw_", n), calls)
end

function llvm_calls(job)
    io = IOBuffer()
    GPUC.code_llvm(io, job; dump_module = true)
    calls = String[]
    for l in eachline(IOBuffer(String(take!(io))))
        c = match(r"\bcall\b[^@]*@\"?(j(?:ulia|lsys)?_[^\"(\s]+)", l)
        c === nothing || push!(calls, c[1])
    end
    return calls
end

function kernel_calls(f)
    jobs = Any[]
    GPUC.with_compile_hook(job -> push!(jobs, job)) do
        f()
    end
    # the hook sees each job twice (lookup and compilation)
    return map(unique(j -> j.source, jobs)) do job
        kernel = string(job.source.specTypes.parameters[1])
        inv, ll = julia_invokes(job), llvm_calls(job)
        (; kernel, ninvoke = length(inv), invoked = unique(inv), nllvm = length(ll), llvm_callees = unique(ll))
    end
end

function show_calls(label, f)
    res = kernel_calls(f)
    println(label)
    for r in res
        @printf("    %-50s invoke %3d  llvm call %3d  %s\n", first(r.kernel, 50), r.ninvoke, r.nllvm,
                join(first(r.invoked, 3), ", "))
    end
    return res
end
````

## 2. 調べるケース

issue #129 の 4 つと、その周辺(BGK は比較用)。どれも Float32 で、1 ステップだけ回す。

````julia
pipe_wall(i, j) = j == 1 || j == 22
pipe_y(j) = (j - 1.5f0) / 20
open_kw = (; solid = pipe_wall, shape = Sphere((16.3, 11.2), 3.4),
           velocity_bc = (i, j) -> i == 1 && !pipe_wall(i, j) ? (0.12f0 * pipe_y(j) * (1 - pipe_y(j)), 0.0f0) : nothing,
           density_bc = (i, j) -> i == 48 && !pipe_wall(i, j) ? 1.0f0 : nothing)

ir_cases = [
    "D2Q9 BGK" => () -> step!(Simulation(D2Q9(), (16, 16); collision = BGK(τ = 0.8), backend = MTL), 1),
    "D2Q9 Cumulant" => () -> step!(Simulation(D2Q9(), (16, 16); collision = Cumulant(τ = 0.8), backend = MTL), 1),
    "D3Q27 Cumulant" => () -> step!(Simulation(D3Q27(), (8, 8, 8); collision = Cumulant(τ = 0.8), backend = MTL), 1),
    "D3Q27 CentralMoment" => () -> step!(Simulation(D3Q27(), (8, 8, 8); collision = CentralMoment(τ = 0.8), backend = MTL), 1),
    "D3Q19 RecursiveRegularized" => () -> step!(Simulation(D3Q19(), (8, 8, 8); collision = RecursiveRegularized(τ = 0.8), backend = MTL), 1),
    "D3Q27 RecursiveRegularized" => () -> step!(Simulation(D3Q27(), (8, 8, 8); collision = RecursiveRegularized(τ = 0.8), backend = MTL), 1),
    "D2Q9 TRT open + interpolated" => () -> step!(Simulation(D2Q9(), (48, 22); collision = TRT(ν = 0.05), backend = MTL, open_kw...), 1),
    "D2Q9 Cumulant open + interpolated" => () -> step!(Simulation(D2Q9(), (48, 22); collision = Cumulant(ν = 0.05), backend = MTL, open_kw...), 1),
    "D2Q9 Smagorinsky(BGK) + sponge" => () -> step!(Simulation(D2Q9(), (48, 22); collision = Smagorinsky(BGK(ν = 0.01); C = 0.2),
                                                              sponge = sponge_layer(48, 12, 5), backend = MTL, open_kw...), 1),
    "D2Q9 WALE(TRT)" => () -> step!(Simulation(D2Q9(), (16, 16); collision = WALE(TRT(ν = 0.01); C = 0.3), backend = MTL), 1),
    "D2Q5 ScalarField" => () -> step!(ScalarField(D2Q5(), (16, 16); κ = 0.05, T = Float32, backend = MTL,
                                                  velocity = (i, j) -> (0.01f0, 0.0f0), initial = (i, j) -> i < 8 ? 1 : 0), 1),
    "D2Q9 PhaseField" => () -> step!(PhaseField(D2Q9(), (16, 16); mobility = 0.02, width = 4, T = Float32, backend = MTL,
                                                initial = (i, j) -> interface_profile(5 - hypot(i - 8, j - 8), 4)), 1),
    "D2Q9 TwoPhase" => () -> step!(TwoPhase(D2Q9(), (16, 16); density = (100, 1), viscosity = (0.05, 0.1),
                                            surface_tension = 1.0f-3, width = 4, mobility = 0.02, T = Float32, backend = MTL,
                                            phase = (i, j) -> interface_profile(5 - hypot(i - 8, j - 8), 4)), 1),
]
````

ほかのカーネルの経路(EsotericPull、3 次元の開境界、動く壁、スカラーの境界条件、乱流モデル)。

````julia
ir_cases_extra = [
    "D3Q27 Cumulant EsotericPull" => () -> step!(Simulation(D3Q27(), (8, 8, 8); collision = Cumulant(τ = 0.8),
                                                            streaming = EsotericPull(), backend = MTL), 1),
    "D3Q19 Regularized 3D open" => () -> step!(Simulation(D3Q19(), (12, 4, 8); collision = Regularized(τ = 0.8), backend = MTL,
                                                          solid = (I...) -> I[3] == 1 || I[3] == 8,
                                                          velocity_bc = (I...) -> I[1] == 1 ? (0.01f0, 0.0f0, 0.0f0) : nothing,
                                                          density_bc = (I...) -> I[1] == 12 ? 1.0f0 : nothing), 1),
    "D2Q9 Smagorinsky(Cumulant) open + interpolated + sponge" =>
        () -> step!(Simulation(D2Q9(), (48, 22); collision = Smagorinsky(Cumulant(ν = 0.004); C = 0.3),
                               sponge = sponge_layer(48, 12, 5), backend = MTL, open_kw...), 1),
    "D2Q9 TRT moving wall EsotericPull" => () -> step!(Simulation(D2Q9(), (16, 16); collision = TRT(τ = 0.8), streaming = EsotericPull(),
                                                                  backend = MTL, solid = (i, j) -> j == 1 || j == 16,
                                                                  wall_velocity = (i, j) -> j == 16 ? (0.05f0, 0.0f0) : nothing), 1),
    "D3Q19 WALE(RecursiveRegularized)" => () -> step!(Simulation(D3Q19(), (8, 8, 8); collision = WALE(RecursiveRegularized(ν = 0.002); C = 0.4),
                                                                 backend = MTL), 1),
    "D2Q5 ScalarField with boundaries and source" =>
        () -> step!(ScalarField(D2Q5(), (24, 12); κ = 0.05, Λ = 1 / 4, T = Float32, backend = MTL, reference = 0.5,
                                solid = (i, j) -> j == 1 || j == 12, velocity = (i, j) -> (0.01f0, 0.0f0),
                                wall_value = (i, j) -> j == 1 ? 1.0 : nothing, wall_flux = (i, j) -> j == 12 ? 1e-3 : nothing,
                                inflow = (i, j) -> i == 1 ? 0.2 : nothing, outflow = (i, j) -> i == 24,
                                source = 1f-4, initial = 0.5), 1),
]
````

結果は `ir_results[label]` に入れる(変更前後で別の名前に取っておく)。

````julia
function run_ir_cases(cases = ir_cases)
    return Dict(label => show_calls(label, f) for (label, f) in cases)
end
````

## 3. CPU での結果がビット単位で変わらないこと

`@inline` は inline するかどうかを変えるだけで、演算の順序は変えない。それを、変更前後の
小さな計算の分布(と巨視量)の完全一致で確かめる。Float64 と Float32 の両方。

````julia
sphere_solid(c, r) = (I...) -> sum(abs2, I .- c) < r^2
swirl(D) = (I...) -> ntuple(d -> 0.03 * sinpi((I[1] + 3d) / 16), D)

function cpu_cases(T; backend = CPU())
    kw2 = (; T, backend, force = (1e-5, 0), solid = sphere_solid(10.5, 4.2), velocity = swirl(2))
    kw3 = (; T, backend, force = (1e-5, 0, 0), solid = sphere_solid(6.5, 2.7), velocity = swirl(3))
    w3(I...) = I[3] == 1 || I[3] == 10
    y3(I) = (I[3] - 1.5) / 8
    open3 = (; T, backend, solid = w3,
             velocity_bc = (I...) -> I[1] == 1 && !w3(I...) ? (0.08 * y3(I) * (1 - y3(I)), 0.0, 0.0) : nothing,
             density_bc = (I...) -> I[1] == 16 && !w3(I...) ? 1.0 : nothing)
    return [
        "D2Q9 Cumulant" => () -> Simulation(D2Q9(), (32, 24); collision = Cumulant(τ = 0.7, ωb = 1.2, ωh = 0.9), kw2...),
        "D2Q9 CentralMoment" => () -> Simulation(D2Q9(), (32, 24); collision = CentralMoment(τ = 0.7), kw2...),
        "D3Q27 Cumulant" => () -> Simulation(D3Q27(), (14, 12, 12); collision = Cumulant(τ = 0.7), kw3...),
        "D3Q27 Cumulant EsotericPull" => () -> Simulation(D3Q27(), (14, 12, 12); collision = Cumulant(τ = 0.7),
                                                          streaming = EsotericPull(), kw3...),
        "D2Q9 RecursiveRegularized" => () -> Simulation(D2Q9(), (32, 24); collision = RecursiveRegularized(τ = 0.7), kw2...),
        "D3Q19 RecursiveRegularized" => () -> Simulation(D3Q19(), (14, 12, 12); collision = RecursiveRegularized(τ = 0.7), kw3...),
        "D3Q27 RecursiveRegularized" => () -> Simulation(D3Q27(), (14, 12, 12); collision = RecursiveRegularized(τ = 0.7), kw3...),
        "D2Q9 TRT open + interpolated" => () -> Simulation(D2Q9(), (48, 22); T, backend, collision = TRT(ν = 0.05), open_kw...),
        "D2Q9 RecursiveRegularized open + interpolated" => () -> Simulation(D2Q9(), (48, 22); T, backend,
                                                                            collision = RecursiveRegularized(ν = 0.05), open_kw...),
        "D2Q9 Cumulant open + interpolated" => () -> Simulation(D2Q9(), (48, 22); T, backend, collision = Cumulant(ν = 0.05), open_kw...),
        "D3Q27 Cumulant open" => () -> Simulation(D3Q27(), (16, 4, 10); collision = Cumulant(τ = 0.8), open3...),
        "D3Q19 Regularized open" => () -> Simulation(D3Q19(), (16, 4, 10); collision = Regularized(τ = 0.8), open3...),
        "D2Q9 Smagorinsky(Cumulant) + sponge" => () -> Simulation(D2Q9(), (48, 22); T, backend, collision = Smagorinsky(Cumulant(ν = 0.004); C = 0.3),
                                                                  sponge = sponge_layer(48, 12, 5), open_kw...),
        "D3Q19 WALE(RecursiveRegularized)" => () -> Simulation(D3Q19(), (14, 12, 12); collision = WALE(RecursiveRegularized(ν = 0.002); C = 0.4),
                                                               kw3...),
        "D2Q5 ScalarField" => () -> ScalarField(D2Q5(), (24, 24); κ = 0.08, Λ = 1 / 4, T, backend, solid = sphere_solid(12.5, 4.2),
                                                velocity = (i, j) -> (0.05 * sin(2π * j / 24), 0.03 * sin(2π * i / 24)),
                                                initial = (i, j) -> 1 + 0.5 * sin(2π * i / 24)),
        "D2Q9 PhaseField" => () -> PhaseField(D2Q9(), (32, 32); mobility = 0.02, width = 4, T, backend, solid = (i, j) -> j <= 8,
                                              velocity = (i, j) -> (0.04 * sin(2π * j / 32), 0.0),
                                              initial = (i, j) -> interface_profile(8 - hypot(i - 14.5, j - 14.5), 4)),
        "D2Q9 TwoPhase" => () -> TwoPhase(D2Q9(), (28, 34); density = (1000, 1), viscosity = (0.05, 0.1), surface_tension = 2e-3,
                                          width = 4, mobility = 0.02, T, backend, gravity = (0, -2e-6), velocity = (0.02, 0),
                                          phase = (i, j) -> interface_profile(7 - hypot(i - 14.5, j - 14.5), 4)),
    ]
end

state(sim::Simulation) = (Array(sim.f), density(sim), velocity(sim))
state(f::ScalarField) = (Array(f.g), scalar(f))
state(f::PhaseField) = (Array(f.g), scalar(f))
state(tp::TwoPhase) = (velocity(tp), pressure(tp), scalar(tp))

function cpu_states(; nsteps = 200, backend = CPU(), types = (Float64, Float32))
    out = Dict{String,Any}()
    for T in types, (label, make) in cpu_cases(T; backend)
        obj = make()
        step!(obj, nsteps)
        out["$label $T"] = state(obj)
    end
    return out
end

function compare_states(a, b)
    @assert keys(a) == keys(b)
    bad = String[]
    for k in sort!(collect(keys(a)))
        same = all(map((x, y) -> isequal(x, y), a[k], b[k]))
        same || push!(bad, k)
        @printf("  %-55s %s\n", k, same ? "bitwise equal" : "DIFFERENT")
    end
    return bad
end
````

Metal でも、変更前後の分布が一致するか(Float32)。

````julia
metal_states(; nsteps = 200) = cpu_states(; nsteps, backend = MTL, types = (Float32,))
````

## 4. Metal での速さ(変更前と変更後を交互に)

変更前のコードは、`git archive origin/main` を別のディレクトリに展開し、その `scripts` 環境
(`Manifest.toml` を写したもの。`LatticeBoltzmann` は `path = ".."`)で別の Julia セッションとして
開いた。変更前と変更後の 2 つのセッションでこのスクリプトを `include` し、1 ラウンドずつ交互に
`speed_round()` を呼んで、サンプルを集める。`benchmark/mlups.jl` の `measure_mlups` を使う
(暖機の後で測る)。

1 つのセッションの中で src を変更前の内容に書き戻して Revise で読み直す方法は使えなかった:
書き戻した変更前のコードでも無名関数が inline され(`invoke` が 0)、変更前の状態が再現しなかった。
変更前の `invoke` の数は、新しいセッションで最初にコンパイルしたときのもの(CUDA の利用者の
計測と同じ条件)。

````julia
MLUPS_NO_AUTORUN = true
include(joinpath(@__DIR__, "..", "benchmark", "mlups.jl"))

speed_cases = [
    "D2Q9 Cumulant 1024²" => (D2Q9(), (1024, 1024), Cumulant(ν = 0.05)),
    "D3Q27 Cumulant 96³" => (D3Q27(), (96, 96, 96), Cumulant(ν = 0.05)),
    "D3Q19 RecursiveRegularized 96³" => (D3Q19(), (96, 96, 96), RecursiveRegularized(ν = 0.05)),
    "D3Q27 BGK 96³" => (D3Q27(), (96, 96, 96), BGK(ν = 0.05)),
]

med(x) = _quantile_sorted(sort(x), 0.5)
````

1 ラウンド: 各ケースを `samples` 回測った MLUPS。

````julia
function speed_round(; samples = 5, steps = 50)
    return Dict(label => prod(dims) * steps ./ measure_mlups(lat, dims; collision = op, backend = MTL, steps, samples).times ./ 1e6
                for (label, (lat, dims, op)) in speed_cases)
end
````

2 つのセッションのラウンドの組(`Vector{Dict}`)をまとめて表示する。

````julia
function show_speed(before_rounds, after_rounds)
    for (label, _) in speed_cases
        b = reduce(vcat, [r[label] for r in before_rounds])
        a = reduce(vcat, [r[label] for r in after_rounds])
        @printf("%-32s before median %6.0f best %6.0f (n=%d) | after median %6.0f best %6.0f (n=%d)\n",
                label, med(b), maximum(b), length(b), med(a), maximum(a), length(a))
    end
end
````

## 5. 結果(2026-12-13、Apple M2、Julia 1.12.5、Metal 1.13.0)

**Julia の IR に残った `invoke`(変更前 → 変更後)**

| ケース | 変更前 | 変更後 | 呼ばれていた無名関数 |
|---|---|---|---|
| D2Q9 Cumulant | 9 | 0 | `#to_moments##2`(cumulant.jl の 2 つ目の `ntuple`) |
| D3Q27 Cumulant / CentralMoment | 27 | 0 | 同上 |
| D3Q27 Cumulant EsotericPull | 27 | 0 | 同上 |
| D3Q19 RecursiveRegularized(WALE つきも) | 3 | 0 | `#higher_coefficients##2`(D3Q19 の対の `map`) |
| D3Q27 RecursiveRegularized | 6 | 0 | `#higher_coefficients##0`(13 個の `map`) |
| D2Q9 補間 bounce-back + 開境界(TRT、Smagorinsky + スポンジ) | 2 | 0 | `#open_boundary##4`(`Π` の外側の `ntuple`) |
| D2Q9 Cumulant + 補間 bounce-back + 開境界 | 11 | 0 | 上の 2 つ |
| D3Q19 Regularized、3 次元の開境界 | 22 | 0 | `#open_boundary##4` と `#open_boundary##8`(`freg`) |
| BGK、TRT、動く壁、WALE(TRT)、スカラー、phase field、二相流 | 0 | 0 | |

変更前の数と関数名は、利用者が CUDA の PTX で見た `call.uni` の数(D3Q27 Cumulant 27、
D2Q9 Cumulant 9、D3Q19 RecursiveRegularized 3、開境界 2)と一致する。Metal では変更前も
LLVM IR に関数の呼び出しは残っていなかった(LLVM が inline していた)。CUDA では LLVM でも
inline されずに `call.uni` になっていた。

**ビット一致**: `cpu_states()` の 17 ケース × (Float64、Float32) と `metal_states()` の
17 ケース(Float32)が、変更前と完全に一致した。

**Metal の MLUPS**(Float32、`TwoGrid`、周期領域。変更前 4 ラウンド 20 サンプル、変更後
5 ラウンド 25 サンプル。他の計算が同じマシンで走っていた):

| ケース | 変更前 中央値 / 最良 | 変更後 中央値 / 最良 |
|---|---|---|
| D2Q9 Cumulant 1024² | 1064 / 1211 | 1121 / 1203 |
| D3Q27 Cumulant 96³ | 296 / 309 | 292 / 309 |
| D3Q19 RecursiveRegularized 96³ | 524 / 567 | 529 / 570 |
| D3Q27 BGK 96³ | 366 / 395 | 357 / 396 |

Metal では変わらない(変更前から LLVM が inline していたので期待どおり)。CUDA での効果は
利用者の計測を待つ。

