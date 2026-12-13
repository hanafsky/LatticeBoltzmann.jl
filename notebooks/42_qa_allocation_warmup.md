```@meta
EditURL = "../scripts/42_qa_allocation_warmup.jl"
```

# QA のアロケーション検査: 何回目の呼び出しで 0 になるか

issue #69(PhaseField の `step!` のアロケーション検査がまれに落ちる)と、
`solve_poisson!` / `electric_field!` の検査がローカルで 160 B を確保して落ちる件の調査。

test/qa/runtests.jl のアロケーション検査は、どれも「1回(または2回)呼んでから `@allocated` で1回測る」
形になっている。ここでは同じ対象を、新しく作ったオブジェクトで続けて 8 回測り、各回の確保量を並べる。

- 1回目が大きく、2回目以降 0: 初回のコンパイルや KernelAbstractions のカーネルの準備によるもの。
  ウォームアップを1回すれば十分。
- 2回目、3回目までゼロにならない: ウォームアップの回数が足りない(計測の仕方の問題)。
- 何回呼んでも同じ量: 定常的な割り当て(src/ を直す対象)。
- ときどき不規則に出る: 他のスレッド・タスクの割り当てが `@allocated` に混ざっている可能性。
  Julia 1.12 の `@allocated` は `jl_gc_get_total_bytes`(全スレッドの合計)の差を取るので、
  計測中に別のタスクが確保した分も数える。

QA の環境(test/qa)で実行する:

    include("scripts/42_qa_allocation_warmup.jl")

````@example 42_qa_allocation_warmup
using LatticeBoltzmann
using LatticeBoltzmann: CentralMoment, Cumulant
using Printf
````

同じ呼び出しを n 回続けて測る。各回の `@allocated` は関数の中で取る(グローバル変数の参照を混ぜない)。

````@example 42_qa_allocation_warmup
sequence(f, n = 8) = [(@allocated f()) for _ in 1:n]

function show_sequence(label, s)
    @printf("%-60s %s\n", label, join(lpad.(s, 5), " "))
end
````

## 背景の割り当て(何もしない関数を測る)

何もしない呼び出しを多数回測り、0 でない回があるかを見る。0 でない回があれば、
別のタスク(julia-mcp の入出力、Revise の監視など)の確保が計測に混ざっている。

````@example 42_qa_allocation_warmup
noop() = nothing
function background(n)
    nz = 0
    mx = 0
    for _ in 1:n
        a = @allocated noop()
        nz += a != 0
        mx = max(mx, a)
    end
    return nz, mx
end
background(10)
nz, mx = background(10^6)
println("noop: nonzero = $nz / 10^6, max = $mx B")
````

## step! の系統(KernelAbstractions のカーネルを起動するもの)

````@example 42_qa_allocation_warmup
println("\n== Simulation step!(sim, 9) ==")
for lat in (D2Q9(), D3Q19(), D3Q27()), T in (Float32, Float64), streaming in (TwoGrid(), EsotericPull()),
    collision in (TRT(ν = 0.1), Cumulant(τ = 0.8, ωb = 1.2, ωh = 0.9))

    lat isa D3Q19 && collision isa Cumulant && continue
    D = spacedim(lat)
    sim = Simulation(lat, ntuple(_ -> 8, D); collision, T, streaming, solid = (I...) -> I[end] == 1)
    show_sequence("$(nameof(typeof(lat))) $T $(nameof(typeof(streaming))) $(nameof(typeof(collision)))",
                  sequence(() -> step!(sim, 9)))
end

println("\n== PhaseField step! ==")
for lat in (D2Q9(), D2Q5(), D3Q19(), D3Q7()), T in (Float32, Float64), Λ in (nothing, 1 / 12),
    solid in (nothing, (I...) -> I[end] == 1)

    D = spacedim(lat)
    dims = ntuple(_ -> 8, D)
    phase = PhaseField(lat, dims; mobility = 0.05, width = 3, Λ, T, solid, velocity = ntuple(_ -> 0.02, D),
                       initial = (I...) -> interface_profile(2 - abs(I[1] - 4.5), 3))
    tag = "$(nameof(typeof(lat))) $T Λ=$Λ solid=$(solid !== nothing)"
    show_sequence("$tag (phase, 9)", sequence(() -> step!(phase, 9)))
    show_sequence("$tag (phase, u, 3)", sequence(() -> step!(phase, phase.u, 3)))
    for streaming in (TwoGrid(), EsotericPull())
        sim = Simulation(D == 2 ? D2Q9() : D3Q19(), dims; collision = TRT(ν = 0.1), T, solid, streaming,
                         force = ntuple(d -> d == 1 ? 1e-5 : 0, D))
        coupled = PhaseField(sim; mobility = 0.05, width = 3, Λ, lattice = lat,
                             initial = (I...) -> interface_profile(2 - abs(I[1] - 4.5), 3))
        step!(sim)
        show_sequence("$tag (coupled, sim) $(nameof(typeof(streaming)))", sequence(() -> step!(coupled, sim)))
    end
end

println("\n== solve_poisson! / electric_field! ==")
for (dims, kw) in (((16, 16), (; solid = (i, j) -> j == 1, wall_value = 0.0)), ((16, 16), (;)),
                   ((8, 8, 8), (; solid = (I...) -> I[3] == 1, wall_flux = 1e-3))),
    T in (Float32, Float64)

    s = PoissonSolver(dims; T, kw...)
    ψ, f = zeros(T, dims), rand(T, dims)
    E = zeros(T, dims..., length(dims))
    tag = "$(join(dims, "x")) $T $(keys(kw))"
    show_sequence("$tag solve(f)", sequence(() -> (fill!(ψ, 0); solve_poisson!(s, ψ, f))))
    show_sequence("$tag solve(c)", sequence(() -> (fill!(ψ, 0); solve_poisson!(s, ψ, T(1e-3)))))
    show_sequence("$tag electric_field!", sequence(() -> electric_field!(E, s, ψ)))
end
````

新しい solver で electric_field! を先に呼んだ場合(solve より前)

````@example 42_qa_allocation_warmup
println("\n== electric_field! on a fresh solver (before solve) ==")
for T in (Float32, Float64)
    s = PoissonSolver((16, 16); T)
    ψ = rand(T, 16, 16)
    E = zeros(T, 16, 16, 2)
    show_sequence("16x16 $T electric_field! first", sequence(() -> electric_field!(E, s, ψ)))
end

println("\n== ScalarField / TwoPhase step! ==")
for (lat, fluid) in ((D2Q5(), D2Q9()), (D3Q7(), D3Q19())), T in (Float32, Float64)
    D = spacedim(lat)
    dims = ntuple(_ -> 8, D)
    field = ScalarField(lat, dims; κ = 0.1, T, solid = (I...) -> I[end] == 1, velocity = ntuple(_ -> 0.02, D),
                        initial = (I...) -> I[1] / 8)
    show_sequence("Scalar $(nameof(typeof(lat))) $T", sequence(() -> step!(field, 9)))
end
for lat in (D2Q9(), D3Q19()), T in (Float32, Float64)
    D = spacedim(lat)
    tp = TwoPhase(lat, ntuple(_ -> 8, D); density = (100, 1), viscosity = (0.05, 0.1),
                  surface_tension = 1e-3, width = 3, mobility = 0.05, T, collision = :trt,
                  phase = (I...) -> interface_profile(2 - abs(I[1] - 4.5), 3))
    show_sequence("TwoPhase $(nameof(typeof(lat))) $T", sequence(() -> step!(tp, 9)))
end

println("\n== DistributedSimulation (LocalExchange) / adjoint ==")
for lat in (D2Q9(), D3Q19()), T in (Float32, Float64)
    D = spacedim(lat)
    dsim = DistributedSimulation(lat, ntuple(_ -> 6, D); comm = LocalExchange(), halo = :all,
                                 collision = TRT(ν = 0.1), T, solid = (I...) -> I[end] == 1)
    show_sequence("Distributed $(nameof(typeof(lat))) $T", sequence(() -> step!(dsim, 3)))
    sim = Simulation(lat, ntuple(_ -> 8, D); collision = TRT(ν = 0.1), T, solid = (I...) -> I[end] == 1,
                     force = ntuple(d -> d == 1 ? 1e-5 : 0, D))
    ws = AdjointWorkspace(sim)
    show_sequence("adjoint_step! $(nameof(typeof(lat))) $T", sequence(() -> adjoint_step!(ws, sim.f)))
end
````

## 不規則に出る 160 B の出どころ

上の表では、ウォームアップの済んだ呼び出しの途中で、0 の後に 160 B がときどき現れる
(例: `electric_field!` で `0 160 160 0`、`adjoint_step!` で `0 160 0`)。回数を増やして頻度を数え、
`Profile.Allocs` でその割り当てのスタックを記録する。

````@example 42_qa_allocation_warmup
using Profile

function sporadic(f, n)
    f(); f()
    counts = Dict{Int,Int}()
    for _ in 1:n
        a = @allocated f()
        counts[a] = get(counts, a, 0) + 1
    end
    return sort(collect(counts))
end

s = PoissonSolver((16, 16); T = Float32, solid = (i, j) -> j == 1, wall_value = 0.0)
ψ = rand(Float32, 16, 16)
E = zeros(Float32, 16, 16, 2)
ef() = electric_field!(E, s, ψ)
println("electric_field! 16x16 Float32, 20000 calls: ", sporadic(ef, 20_000))

sim = Simulation(D2Q9(), (8, 8); collision = TRT(ν = 0.1), T = Float64, solid = (I...) -> I[end] == 1,
                 force = (1e-5, 0))
ws = AdjointWorkspace(sim)
adj() = adjoint_step!(ws, sim.f)
println("adjoint_step! D2Q9 Float64, 5000 calls: ", sporadic(adj, 5000))

phase = PhaseField(D2Q9(), (8, 8); mobility = 0.05, width = 3, T = Float32, velocity = (0.02, 0.02),
                   initial = (I...) -> interface_profile(2 - abs(I[1] - 4.5), 3))
ph() = step!(phase, 9)
println("PhaseField step!(phase, 9) D2Q9 Float32, 5000 calls: ", sporadic(ph, 5000))
````

割り当てのスタック。全部の割り当てを記録する(sample_rate = 1)

````@example 42_qa_allocation_warmup
Profile.Allocs.clear()
Profile.Allocs.@profile sample_rate = 1 for _ in 1:20_000
    ef()
end
prof = Profile.Allocs.fetch()
println("recorded allocations: ", length(prof.allocs))
for a in prof.allocs[1:min(end, 5)]
    println("--- ", a.type, " ", a.size, " B")
    for fr in a.stacktrace[1:min(end, 25)]
        println("    ", fr)
    end
end
````

上の割り当ては全部 `GPUCompiler.cached_lookup_slow` の中(カーネルの検索キャッシュを外したとき)。
このキャッシュは world age が一致するときだけ当たる(GPUCompiler の `cached_lookup` の docstring)。
割り当てが出た回の world age を記録して、world の変化と一致するかを見る。

````@example 42_qa_allocation_warmup
function world_trace(f, n)
    f(); f()
    rows = Tuple{Int,UInt,UInt,Int}[]
    for k in 1:n
        w0, c0 = Base.tls_world_age(), Base.get_world_counter()
        a = @allocated f()
        a != 0 && push!(rows, (k, w0, c0, a))
    end
    return rows
end
println("electric_field! world trace: ", world_trace(ef, 20_000))
````

新しい world で呼ぶ(メソッドを1つ定義してから `invokelatest` で呼ぶ)と、各カーネルの初回が外れる

````@example 42_qa_allocation_warmup
function after_new_method(f, k)
    out = Int[]
    for i in 1:k
        @eval $(Symbol(:dummy_method_, i))() = nothing
        a1, a2 = Base.invokelatest(() -> ((@allocated f()), (@allocated f())))
        push!(out, a1, a2)
    end
    return out
end
println("electric_field! after a new method (pairs: 1st, 2nd call in the new world): ", after_new_method(ef, 3))
println("PhaseField step! after a new method: ", after_new_method(ph, 3))
````

新しい world での2回目の呼び出しだけを記録し、どの分岐(compiled_tt の違い)でキャッシュを外したかを見る。
backend_launch.jl の行番号で分岐が分かる(174: 最初の kernel_function_as、201: launch_split 用の
境界検査なしのカーネル)。

````@example 42_qa_allocation_warmup
function second_call_sites(f, k)
    out = Vector{Vector{String}}()
    for i in 1:k
        @eval $(Symbol(:dummy2_method_, i))() = nothing
        sites = Base.invokelatest() do
            f()
            Profile.Allocs.clear()
            Profile.Allocs.@profile sample_rate = 1 f()
            prof = Profile.Allocs.fetch()
            unique([string(fr.file, ":", fr.line) for a in prof.allocs for fr in a.stacktrace
                    if occursin("backend_launch", string(fr.file))])
        end
        push!(out, sites)
    end
    return out
end
println("electric_field! 2nd call in a new world: ", second_call_sites(ef, 6))
````

2回目の割り当ては `KI.launch` の中(backend_launch.jl:210)。新しい world で4回試し、2回目の呼び出しの
割り当ての型と、POCL・ThreadTeams・GPUCompiler のフレームを表示する。

````@example 42_qa_allocation_warmup
function second_call_detail(f, k)
    for i in 1:k
        @eval $(Symbol(:dummy3_method_, i))() = nothing
        Base.invokelatest() do
            f()
            Profile.Allocs.clear()
            Profile.Allocs.@profile sample_rate = 1 f()
            allocs = Profile.Allocs.fetch().allocs
            println("round $i: ", length(allocs), " allocations")
            for a in allocs
                println("--- ", a.type, " ", a.size, " B")
                for fr in a.stacktrace
                    file = string(fr.file)
                    (occursin("pocl", file) || occursin("ThreadTeams", file) || occursin("GPUCompiler", file)) &&
                        println("    ", fr.func, " ", basename(file), ":", fr.line)
                end
            end
        end
    end
end
second_call_detail(ef, 4)
````

## まとめ(2026-12、Julia 1.12.5、4 スレッド、KernelAbstractions 0.10.9 の POCL バックエンド)

測った結果(他の worker の計算と重なった状態):

- 何もしない関数: 10^6 回で 0 B。`@allocated` そのものの雑音は無い。
- `step!`(Simulation、PhaseField、ScalarField、TwoPhase、領域分割)、`adjoint_step!`、`solve_poisson!`:
  1回目だけコンパイルで数十〜数百 MB、2回目以降はほぼ 0。定常的な割り当ては見つからなかった。
- ただし、ウォームアップの済んだ後にも 160 B 前後が不規則に出る
  (`electric_field!` で `… 0 160 160 0`、`adjoint_step!` で `… 0 160 0`。新しい solver での
  `electric_field!` は `624 160 0`)。同じ world で 2 万回続けて測ると 0 B だけ。
- 出どころは二つ。どちらも KernelAbstractions の中の、world age ごとに作り直す遅延キャッシュ:
  1. GPUCompiler の `cached_lookup`(カーネルの検索)。world age が完全に一致するときだけ当たり、
     外れると `CompilerConfig`(160 B)などを作る。新しい world の初回の呼び出しで 600〜750 B。
  2. ThreadTeams の `prepare_job_closure`(スレッドのチームで起動するときのジョブのクロージャ、
     約 130 B)。これも world が古いと作り直す。チームで起動するか(と work stealing するか)は、
     それまでの起動の所要時間から決まるので、マシンが混んでいると「何回目の呼び出しで初めて
     チームになるか」が変わる。1 スレッド(CI)ではチームにならない。
- なので「決まった回数ウォームアップしてから1回測る」では、何回にしても確実ではない
  (#69 の PhaseField と、`electric_field!` の 2 回のウォームアップ)。src/ 側の問題ではない。

test/qa/runtests.jl では、全部のアロケーション検査を `min_allocated`(2 回ウォームアップしてから
最大 10 回測り、最小値を返す。0 が出たらそこで止める)にそろえた。定常的な割り当ては毎回の
測定に入るので最小値にも残り、検査の厳しさは変わらない。

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

