# # 節点ごとの拡散係数と `Pr_t` の速さ、一様な `κ` の結果が変わらないこと(issue #191)
#
# 変更前のコード(origin/main)でもそのまま動く。新旧を交互に走らせて比べる。
#
# - `checksums()`: 一様な `κ` の場(指定なし、境界条件と生成項つき)と、`Pr_t` のない `ThermalFlow` の結果
# - 速さ: 一様な `κ`(2 つのカーネル)、節点ごとの `κ`、`ThermalFlow`(`Pr_t` なし、あり)

using LatticeBoltzmann
using Printf
using Statistics: median

const NEW_API = isdefined(LatticeBoltzmann, :NodeDiffusivity)

function checksums()
    out = UInt64[]
    for (lat, dims) in ((D2Q5(), (40, 24)), (D3Q7(), (16, 12, 10)), (D2Q9(), (40, 24))), T in (Float32, Float64),
        Λ in (nothing, 1 / 4), bc in (false, true)

        D = length(dims)
        extra = bc ? (; wall_value = (I...) -> I[end] == 1 ? 1.2 : nothing, source = (I...) -> 1e-4 * I[1]) : (;)
        field = ScalarField(lat, dims; κ = 0.07, Λ, T, reference = 1, solid = (I...) -> I[end] == 1 || sum(abs2, I .- 8.5) < 9,
                            velocity = (I...) -> ntuple(d -> 0.04 * sin(2π * I[mod1(d + 1, D)] / 12), D),
                            initial = (I...) -> 1 + 0.3 * sin(2π * I[1] / dims[1]), extra...)
        step!(field, 200)
        push!(out, hash(scalar(field)), hash(boundary_flux(field)))
    end
    for op in (TRT(ν = 0.05), Smagorinsky(TRT(ν = 0.05)), WALE(TRT(ν = 0.05))), streaming in (TwoGrid(), EsotericPull()), T in (Float32, Float64)
        tf = cavity(32; op, streaming, T)
        step!(tf, 300)
        push!(out, hash(temperature(tf)), hash(velocity(tf.flow)), hash(nusselt(tf, (i, j) -> i == 1; L = 32, ΔT = 1)))
    end
    return out
end

function cavity(H; op, streaming = TwoGrid(), T = Float32, kw...)
    N = H + 2
    sim = Simulation(D2Q9(), (N, N); T, collision = op, solid = (i, j) -> i == 1 || i == N || j == 1 || j == N,
                     force = zeros(T, N, N, 2), streaming)
    return ThermalFlow(sim; κ = 0.07, Λ = 1 / 4, gravity = (0, -1e-3 / H), T_ref = 0.5,
                       boundaries = (((i, j) -> i == 1) => WallTemperature(1.0), ((i, j) -> i == N) => WallTemperature(0.0)), kw...)
end

function mlups(x, n)
    step!(x, 5)
    t = @elapsed step!(x, n)
    return prod(size(x)) * n / t / 1e6
end

function benchmark(cases, n; repeats = 5)
    times = [Float64[] for _ in cases]
    for _ in 1:repeats, (k, c) in enumerate(cases)
        push!(times[k], mlups(c.second, n))
    end
    for (k, c) in enumerate(cases)
        @printf("  %-28s 中央値 %7.1f  ベスト %7.1f MLUPS\n", c.first, median(times[k]), maximum(times[k]))
    end
end

println("チェックサム ", string(hash(checksums()); base = 16), NEW_API ? "(新)" : "(旧)")

for (lat, dims, n) in ((D2Q5(), (512, 512), 200), (D3Q7(), (96, 96, 96), 50))
    D = length(dims)
    wall = (I...) -> I[end] == 1 || I[end] == dims[end]
    make(; kw...) = ScalarField(lat, dims; κ = 0.05, T = Float32, solid = wall, velocity = ntuple(d -> d == 1 ? 0.02 : 0.0, D),
                                initial = (I...) -> sin(2π * I[1] / dims[1]), kw...)
    wv = (; wall_value = (I...) -> I[end] == 1 ? 1.0 : 0.0)
    cases = Any["一様 BGK"=>make(), "一様 TRT"=>make(; Λ = 1 / 4), "一様 + 壁の値"=>make(; wv...)]
    NEW_API && append!(cases, ["節点ごと BGK"=>make(; κ = (I...) -> 0.05), "節点ごと TRT"=>make(; κ = (I...) -> 0.05, Λ = 1 / 4),
                               "節点ごと TRT + 壁の値"=>make(; κ = (I...) -> 0.05, Λ = 1 / 4, wv...)])
    println(nameof(typeof(lat)), " ", dims)
    benchmark(cases, n)
end

println("ThermalFlow D2Q9 256×256 Float32")
let S = Smagorinsky(TRT(ν = 0.05)), W = WALE(TRT(ν = 0.05))
    cases = Any["TRT"=>cavity(254; op = TRT(ν = 0.05)), "Smagorinsky"=>cavity(254; op = S), "WALE"=>cavity(254; op = W)]
    NEW_API && append!(cases, ["Smagorinsky Pr_t"=>cavity(254; op = S, Pr_t = 0.85), "WALE Pr_t"=>cavity(254; op = W, Pr_t = 0.85)])
    benchmark(cases, 200)
    if NEW_API
        a = cavity(30; op = S), cavity(30; op = S, Pr_t = 0.85), cavity(30; op = W), cavity(30; op = W, Pr_t = 0.85)
        foreach(tf -> step!(tf, 2), a)
        println("  1 ステップの割り当て(バイト): ", map(tf -> @allocated(step!(tf, 10)) ÷ 10, a))
        b = cavity(126; op = S, Pr_t = 0.85)
        step!(b, 2)
        println("  同じ、126²(大きさによらないこと): ", @allocated(step!(b, 10)) ÷ 10)
    end
end

# ## 読み方
#
# Apple M2、CPU 3 スレッド。他の計算と同時に、新旧を交互に 3 回ずつ走らせた(ばらつきは 2〜3 割ある)。
#
# - チェックサムは新旧とも `3b30bfd382be3871` で、一様な `κ` と `Pr_t` なしの結果はビット単位で変わらない
# - 一様な `κ` は以前と同じカーネルで、速さの差はばらつきの範囲。D2Q5 の BGK の中央値は
#   旧 254 / 224 / 298、新 264 / 215 / 350 MLUPS
# - 節点ごとの `κ` は一様な場の 0.8〜1.1 倍の速さ(読むのは節点自身の値 1 つだけで、ベクトル化は止まらない)
# - `ThermalFlow` の `Pr_t` ありは、なしの約 0.5〜0.75 倍。流れの分布をもう一度集める(Smagorinsky)か、
#   速度を計算し直して差分をとる(WALE)ため
