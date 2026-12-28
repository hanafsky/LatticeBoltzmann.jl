# # 固体の熱伝導を解くときの速さ(issue #192)
#
# 新しいキーワードを使わないときの速さと結果(チェックサム)は scripts/79_node_diffusivity_benchmark.jl を変更の前後で
# 走らせて比べる。ここでは節点ごとの `κ`(以前からあるカーネル)と、熱容量つきのカーネルを同じ形状で比べる。
# 引数に `metal` を与えると Metal でも測る。

using LatticeBoltzmann, Printf
using Statistics: median

function mlups(x, n)
    step!(x, 5)
    t = @elapsed step!(x, n)
    return prod(size(x)) * n / t / 1e6
end

function benchmark(cases, n; repeats = 5)
    rates = [Float64[] for _ in cases]
    for _ in 1:repeats, (k, c) in enumerate(cases)
        push!(rates[k], mlups(c.second, n))
    end
    for (k, c) in enumerate(cases)
        @printf("  %-34s 中央値 %7.1f  ベスト %7.1f MLUPS\n", c.first, median(rates[k]), maximum(rates[k]))
    end
end

function scalars(lat, dims, n; backend = CPU())
    D = length(dims)
    wall(I...) = I[end] == 1 || I[end] == dims[end]
    block(I...) = all(d -> dims[d] ÷ 4 < I[d] <= 3dims[d] ÷ 4, 1:D)
    common = (; T = Float32, backend, Λ = 1 / 4, velocity = ntuple(d -> d == 1 ? 0.02 : 0.0, D), initial = (I...) -> sin(2π * I[1] / dims[1]))
    κ(I...) = block(I...) ? 5.0 : 0.05
    wv = (; wall_value = (I...) -> I[end] == 1 ? 1.0 : nothing)
    media = (; solid = (I...) -> wall(I...) || block(I...), conducting = block, capacity = (I...) -> block(I...) ? 10.0 : 1.0)
    cases = ["一様" => ScalarField(lat, dims; κ = 0.05, solid = wall, common...),
             "節点ごとの κ" => ScalarField(lat, dims; κ, solid = wall, common...),
             "固体の伝導" => ScalarField(lat, dims; κ, media..., common...),
             "節点ごとの κ + 壁の値" => ScalarField(lat, dims; κ, solid = wall, common..., wv...),
             "固体の伝導 + 壁の値" => ScalarField(lat, dims; κ, media..., common..., wv...)]
    println(nameof(typeof(lat)), " ", dims, " ", nameof(typeof(backend)))
    benchmark(cases, n)
end

function flows(H, n)
    N = H + 2
    wall(i, j) = i in (1, N) || j in (1, N)
    block(i, j) = H ÷ 4 + 1 < i <= 3H ÷ 4 + 1 && H ÷ 4 + 1 < j <= 3H ÷ 4 + 1
    make(op; kw...) = ThermalFlow(
        Simulation(D2Q9(), (N, N); collision = op, solid = (i, j) -> wall(i, j) || block(i, j), force = zeros(Float32, N, N, 2));
        κ = 0.07, Λ = 1 / 4, gravity = (0, -1e-3 / H), T_ref = 0.5,
        boundaries = (((i, j) -> i == 1) => WallTemperature(1.0), ((i, j) -> i == N) => WallTemperature(0.0)), kw...)
    solids = block => SolidMaterial(conductivity = 5, heat_capacity = 10)
    println("ThermalFlow D2Q9 ", (N, N), " Float32")
    S = Smagorinsky(TRT(ν = 0.05))
    benchmark(["固体は壁" => make(TRT(ν = 0.05)), "固体の伝導" => make(TRT(ν = 0.05); solids),
               "固体は壁、Pr_t" => make(S; Pr_t = 0.85), "固体の伝導、Pr_t" => make(S; Pr_t = 0.85, solids)], n)
end

scalars(D2Q5(), (512, 512), 200)
scalars(D3Q7(), (96, 96, 96), 50)
flows(254, 200)
if "metal" in ARGS
    @eval using Metal
    scalars(D2Q5(), (1024, 1024), 1000; backend = Base.invokelatest(MetalBackend))
    scalars(D3Q7(), (128, 128, 128), 500; backend = Base.invokelatest(MetalBackend))
end

# ## 結果(2026-12-28、Apple M2、3 スレッド、単精度、5 回のベスト、MLUPS)
#
# | | 節点ごとの κ | 固体の伝導 | 壁の値あり: κ | 固体の伝導 |
# |---|---|---|---|---|
# | CPU D2Q5 512² | 558 | 306 | 455 | 267 |
# | CPU D3Q7 96³ | 314 | 274 | 269 | 215 |
# | Metal D2Q5 1024² | 1647 | 1312 | 1533 | 1246 |
# | Metal D3Q7 128³ | 1201 | 1034 | 1148 | 978 |
#
# `ThermalFlow`(D2Q9、256²、CPU)は固体が壁のとき 119、伝導するとき 102、`Pr_t` つきで 58 と 53。単精度では静止成分の丸めの補償
# (配列 1 つと和の計算)が含まれる。
# 新しいキーワードを使わない場合は、scripts/79_node_diffusivity_benchmark.jl を変更の前後で交互に 3 回ずつ走らせて、チェックサムは同じ、
# ベストの差は D2Q5 一様 TRT 642 → 648、D3Q7 一様 TRT 341 → 364、`ThermalFlow` TRT 111 → 115 で、遅くなっていない。
