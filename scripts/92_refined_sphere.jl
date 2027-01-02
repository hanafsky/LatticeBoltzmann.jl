# # 細分化の効果: 3 次元の球の抗力(#122)
#
# 一様流の中の球(Re = 100、横は周期、間隔 5D)。粗い格子で `D = 8` とし、1 段・2 段の細分化(球のまわりで `D = 16`、`32`)を、
# 同じ細かさの一様格子と比べる。見るのは抗力係数、節点の更新数、時間。流入面の位置は、節点の中心に置くため格子ごとに半格子ずれる。
#
# 実行: `julia --project=scripts scripts/92_refined_sphere.jl metal uniform8 uniform16 refined1 ...`

using LatticeBoltzmann
using Printf

const DC, U, RE = 8, 0.06, 100
const DIMS = (10DC, 5DC, 5DC)
const BOXES = ((13:44, 11:30, 11:30), (17:34, 14:27, 14:27))

# `cut` は一様格子の左端を削る列数。粗い格子の流入節点は左端から半格子(細かい格子では `s/2`)にあるので、`cut = s/2 - 1` と `s/2` で挟む
function setup(s, boxes; T, backend, cut = 0)
    dims = s .* DIMS .- (cut, 0, 0); ν = s * U * DC / RE
    kw = (; T, backend, shape = Sphere(s .* (3.0DC, 2.5DC, 2.5DC), s * DC / 2), grid = Grid(dims; origin = (Float64(cut), 0.0, 0.0)), outflow = AbsorbingOutflow(),
          velocity = (I...) -> (U, 0.0, 0.0), velocity_bc = (i, j, k) -> i == 1 ? (U, 0.0, 0.0) : nothing,
          density_bc = (i, j, k) -> i == dims[1] ? 1.0 : nothing, collision = RecursiveRegularized(; ν))
    return isempty(boxes) ? Simulation(D3Q19(), dims; kw...) : RefinedSimulation(D3Q19(), dims; refine = boxes, kw...)
end

drag(sim::Simulation, s) = 2 * wall_force(sim, issolid(sim))[1] / (U^2 * π / 4 * (s * DC)^2)
drag(sim::RefinedSimulation, s) = 2 * wall_force(sim, (x...) -> true)[1] / (U^2 * π / 4 * DC^2)
updates(sim::Simulation, s) = s * length(sim.flags)
updates(sim::RefinedSimulation, s) = sum(2^(l - 1) * length(x.flags) for (l, x) in enumerate(sim.levels))

function measure(name; T, backend, turns = 30, cut = 0)
    s, boxes = name == "refined1" ? (1, BOXES[1:1]) : name == "refined2" ? (1, BOXES) : (parse(Int, name[8:end]) ÷ DC, ())
    sim = setup(s, boxes; T, backend, cut)
    step!(sim, 2); drag(sim, s)
    n = round(Int, turns * DC / U) ÷ 10; t = 0.0; cd = Float64[]
    for _ in 1:10
        t += @elapsed (step!(sim, s * n); drag(sim, s))
        push!(cd, drag(sim, s))
    end
    println(name, " cut = ", cut, " の推移: ", join((@sprintf("%.4f", x) for x in cd), " "))
    @printf("%s %s %-9s C_D = %.4f(その前 %.4f)  更新数/粗ステップ %9d  %.2f ms/粗ステップ  合計 %.1f 秒\n",
            nameof(typeof(backend)), T, name, cd[end], cd[end-1], updates(sim, s), 1e3t / 10n, t)
end

# 速さだけを測る(ほかの計算を止めて行う)。3 回の中央値
function speed(name; T, backend)
    s, boxes = name == "refined1" ? (1, BOXES[1:1]) : name == "refined2" ? (1, BOXES) : (parse(Int, name[8:end]) ÷ DC, ())
    sim = setup(s, boxes; T, backend); step!(sim, 2)
    n = 1; while (@elapsed (step!(sim, s * n); macro_sync(sim))) < 1.0; n *= 2; end
    t = sort([(@elapsed (step!(sim, s * n); macro_sync(sim))) / n for _ in 1:3])
    @printf("%s %s スレッド %d %-9s 更新数 %9d  %8.3f ms/粗ステップ(%.3f〜%.3f)  %.0f 万更新/ミリ秒\n", nameof(typeof(backend)), T, Threads.nthreads(), name,
            updates(sim, s), 1e3t[2], 1e3t[1], 1e3t[3], updates(sim, s) / t[2] / 1e7)
end
macro_sync(sim::Simulation) = LatticeBoltzmann.KA.synchronize(sim.backend)
macro_sync(sim::RefinedSimulation) = macro_sync(sim.levels[1])

# ## 結果(2027-01-02、Apple M2)
#
# C_D(Metal、単精度、120 D/U まで。最後の 12 D/U での変化は 0.05 % 以下)
#
# | 格子 | C_D | 更新数/粗ステップ |
# |---|---|---|
# | 一様 D = 8 | 1.3108 | 128000 |
# | 一様 D = 16、左端を削らない / 1 列削る | 1.1799 / 1.1812 | 2048000 |
# | 一様 D = 32、左端を 1 列 / 2 列削る | 1.1544 / 1.1550 | 32768000 |
# | 1 段(D = 8 → 16) | 1.1803 | 360848 |
# | 2 段(D = 8 → 32) | 1.1549 | 1356592 |
#
# 30 D/U で止めると、どの格子も途中の値になり、差を大きく見積もる(1 段で +0.7 %)。
#
# 時間(ms/粗ステップ、単独で計測): CPU 4 スレッド・倍精度は一様 D = 16 が 47.8、1 段が 10.5、2 段が 40.4。
# Metal・単精度は一様 D = 16 が 12.2、D = 32 が 159.8、1 段が 5.2、2 段が 14.3。

if abspath(PROGRAM_FILE) == @__FILE__
    ARGS[1] == "metal" && @eval using Metal
    Base.invokelatest() do
        T, backend = ARGS[1] == "metal" ? (Float32, MetalBackend()) : (Float64, CPU())
        ARGS[2] == "speed" && return foreach(name -> speed(name; T, backend), ARGS[3:end])
        ## `uniform16:1` は左端を 1 列削る
        for a in ARGS[2:end]
            name, cut = occursin(':', a) ? split(a, ':') : (a, "0")
            measure(String(name); T, backend, turns = ARGS[1] == "metal" ? 120 : 3, cut = parse(Int, cut))
        end
    end
end
