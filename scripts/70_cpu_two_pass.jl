# # 開境界・動く壁・補間壁があると CPU の計算が遅くなる問題(issue #173 の比較で見つかった)
#
# 開境界、動く壁、補間 bounce-back が 1 か所でもあると、`step!` は全格子点を分岐のあるカーネルで計算していた。
# 分岐があると CPU のバックエンドは格子点のループをベクトル化できない(src/kernels.jl の「Wall treatment」)。
#
# 直し方: CPU の `TwoGrid` では 1 ステップを 2 回に分ける(`_step_two_passes!`、src/simulation.jl)。
#
# 1. 全格子点を `StaticWalls` の分岐なしのカーネルで計算する(壁はすべて止まった halfway bounce-back とみなす)。
# 2. 開境界の節点と、動く壁か補間壁があるときは壁に接する全節点を、これまでのカーネルで計算し直して上書きする。
#
# `TwoGrid` は読む配列と書く配列が別なので、上書きしても他の節点の結果に影響しない。
# このノートで、これまでの方法(`_step_one_pass!`)と結果が一致するかと、速さがどう変わるかを確かめる。
#
# 実行: `julia --project=scripts -t 4 scripts/70_cpu_two_pass.jl`(部分だけなら引数に `cylinder`、`operators`、`limits`)

using LatticeBoltzmann
using Printf
const LB = LatticeBoltzmann

one_pass!(sim, n) = LB._step_one_pass!(sim, Val(false), n)
best(f) = (f(); minimum((t0 = time_ns(); f(); (time_ns() - t0) / 1e9) for _ in 1:4))

function compare(label, build; updates = 4e6)
    a, b = build(), build()
    n = length(a.flags)
    steps = max(5, round(Int, updates / n))
    one_pass!(a, 20)
    LB._step_two_passes!(b, 20)
    same = isequal(Array(a.f), Array(b.f))
    old, new = best(() -> one_pass!(a, steps)), best(() -> LB._step_two_passes!(b, steps))
    @printf("%-44s 流体 %.2f  2回目 %.3f  一致 %-5s %6.1f -> %6.1f MLUPS  %.2f 倍  採用 %s\n", label, b.nfluid / n,
            LB._second_pass_length(b) / n, same, n * steps / old / 1e6, n * steps / new / 1e6, old / new, LB._use_two_passes(b))
end

parts = isempty(ARGS) ? ["cylinder", "operators", "limits"] : ARGS
println("threads = ", Threads.nthreads())

# ## 1. 円柱 2D-2 の格子(benchmark/openfoam/run_cylinder2d2.jl の `lbm_rates` と同じ設定)

function cases(N, T)
    nx, ny = 22N + 1, 41 * (N ÷ 10) + 2
    wall(i, j) = j == 1 || j == ny
    base = (; collision = TRT(ν = 0.01), T, velocity = (i, j) -> (0.01, 0.0))
    open = (; velocity_bc = (i, j) -> i == 1 && !wall(i, j) ? (0.01, 0.0) : nothing,
            density_bc = (i, j) -> i == nx && !wall(i, j) ? 1.0 : nothing)
    cylinder = (; grid = Grid((nx, ny); origin = (-0.5, -1.0)), shape = Sphere((2.0N, 2.0N), N / 2), interpolated = true)
    lid = (; solid = (i, j) -> wall(i, j) || i == 1 || i == nx, wall_velocity = (i, j) -> j == ny ? (0.05, 0.0) : nothing)
    box(; kwargs...) = Simulation(D2Q9(), (nx, ny); base..., kwargs...)
    return ["動く壁" => () -> box(; lid...), "開境界" => () -> box(; solid = wall, open...),
            "補間壁" => () -> box(; solid = wall, cylinder...), "開境界+補間壁" => () -> box(; solid = wall, open..., cylinder...)]
end

if "cylinder" in parts
    for T in (Float64, Float32), N in (20, 40, 60), (name, build) in cases(N, T)
        compare("$T N = $N $name", build; updates = 2e7)
    end
end

# ## 2. 演算子と格子ごとの効果(開境界のある流路)

function channel(lat, dims, op, T; block = I -> false)
    D = length(dims)
    wall = (I...) -> I[end] == 1 || I[end] == dims[end] || block(I)
    ex(v) = ntuple(d -> d == 1 ? v : 0.0, D)
    return Simulation(lat, dims; collision = op, T, solid = wall, velocity = (I...) -> ex(0.01),
                      velocity_bc = (I...) -> I[1] == 1 && !wall(I...) ? ex(0.01) : nothing,
                      density_bc = (I...) -> I[1] == dims[1] && !wall(I...) ? 1.0 : nothing)
end

if "operators" in parts
    for T in (Float64, Float32), (lat, dims, ops) in (
        (D2Q9(), (400, 200), (BGK(ν = 0.02), TRT(ν = 0.02), Cumulant(ν = 0.02))),
        (D3Q19(), (64, 48, 48), (BGK(ν = 0.02), TRT(ν = 0.02), RecursiveRegularized(ν = 0.02))),
        (D3Q27(), (64, 48, 48), (TRT(ν = 0.02), Cumulant(ν = 0.02)))), op in ops
        compare("$T $(nameof(typeof(lat))) $(nameof(typeof(op)))", () -> channel(lat, dims, op, T); updates = 2e6)
    end
end

# ## 3. 使わない方がよい条件(小さい格子、固体の多い領域)
#
# 1 回目は固体の節点も計算し、2 回目のカーネルの起動にも時間がかかる。`_use_two_passes` の条件の根拠。

if "limits" in parts
    for T in (Float64, Float32)
        for n in (16, 32, 64, 128)
            compare("$T D2Q9 TRT $n × $n", () -> channel(D2Q9(), (n, n), TRT(ν = 0.05), T))
        end
        for r in (0.2, 0.3, 0.4, 0.45)
            disks(I) = 20 < I[1] < 380 && hypot(mod(I[1], 40) / 40 - 0.5, mod(I[2], 40) / 40 - 0.5) < r
            compare("$T D2Q9 TRT 円板 r = $r", () -> channel(D2Q9(), (400, 200), TRT(ν = 0.05), T; block = disks))
        end
    end
end

# ## 結果(Apple M2、4 スレッド、2026-12-23)
#
# すべての例で、2 回に分けた結果はこれまでの方法とビット単位で一致した。
#
# | 例 | Float64 | Float32 |
# |---|---|---|
# | 円柱の格子、開境界+補間壁、N = 20 / 40 / 60 | 1.41 / 1.71 / 2.65 倍 | 2.08 / 2.42 / 2.53 倍 |
# | D2Q9 TRT / Cumulant、400 × 200、開境界 | 1.50 / 1.10 倍 | 3.18 / 3.16 倍 |
# | D3Q19 TRT / RecursiveRegularized、64 × 48 × 48 | 1.43 / 3.17 倍 | 1.92 / 2.65 倍 |
# | D3Q27 TRT / Cumulant、64 × 48 × 48 | 3.21 / 1.15 倍 | 3.91 / 1.95 倍 |
# | 16 × 16 / 32 × 32 / 64 × 64 | 0.54 / 0.72 / 1.32 倍 | 0.85 / 0.76 / 1.92 倍 |
# | 流体の割合 0.75 / 0.55 / 0.43 | 1.25 / 0.95 / 0.77 倍 | 2.49 / 1.84 / 1.73 倍 |
#
# 小さい格子(4096 節点未満)と、固体の多い領域(流体の割合がおよそ Float64 で 2/3、Float32 で 1/3 以下)では遅くなりうるので、`_use_two_passes` はこれまでの方法を選ぶ。
# 上の例では、速くなる場合だけが選ばれた。
