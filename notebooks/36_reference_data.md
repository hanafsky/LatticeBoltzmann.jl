# 参照データの生成と粗視化 (issue #54)

Phase 8(機械学習との融合)の2段目。次の段(#55: 衝突演算子の非流体モーメントの緩和率を小さな
ニューラルネットで学習する closure)が学習・評価に使うデータを作る。

1. 題材と単位: 2次元の強制 Kolmogorov 流れ(主)と二重周期せん断層(従)
2. 参照計算の衝突演算子の選択と、解像度についての収束
3. 相関が切れる時間(Lyapunov 時間の目安)
4. 粗視化の手順: 空間のフィルタ、時間の対応、粗い格子の分布 f の作り方
5. データセットの生成(学習用・検証用・試験用・汎化の評価用)
6. ベースライン: 粗い格子での既存の衝突演算子の誤差と、解像度を上げたときの誤差の曲線

**再生成**: `include("scripts/36_reference_data.jl")` の1回で、データと解析をすべて作る
(`scripts` 環境、Metal の GPU があれば使う)。出力先は `data/kolmogorov/`(`.gitignore` 済み)か、
環境変数 `LBM_REFERENCE_DIR` で指定した場所。重い解析の結果は出力先の `cache/` に置き、2回目からは
読み直すだけになる(Literate でノートを作るときはこれを使う)。所要時間とディスク量は末尾の「計測」。

単位: 格子の単位(格子幅 1、1 ステップ 1)と、Kochkov et al. の物理の単位(領域の長さ 2π、
力の振幅 1)の両方を使う。時刻 `t` は物理の単位。

````julia
using LatticeBoltzmann
using Metal
using Printf
using Serialization

const BACKEND = Metal.functional() ? MetalBackend() : CPU()
const DATA_DIR = get(ENV, "LBM_REFERENCE_DIR", joinpath(pkgdir(LatticeBoltzmann), "data", "kolmogorov"))
const CACHE_DIR = joinpath(DATA_DIR, "cache")
const TIMINGS = Pair{String,Float64}[]
````

重い計算の結果を出力先の `cache/` に保存し、あれば読み直す。キャッシュは Julia の版に依存する
形式(Serialization)で、データセット本体(`write_fields` の形式)とは別。キーは名前だけで、設定
(`U`、Re、格子)は含まない。設定を変えたら `cache/` を消すこと(データセットのファイルも同じで、
既にある軌道は作り直さない)。

````julia
function cached(f, name)
    path = joinpath(CACHE_DIR, name * ".jls")
    isfile(path) && return deserialize(path)
    t = @elapsed result = f()
    push!(TIMINGS, name => t)
    mkpath(CACHE_DIR)
    serialize(path, result)
    return result
end
````

## 1. 題材と単位

**強制 Kolmogorov 流れ**(Kochkov et al., PNAS 118, e2101784118 (2021)、arXiv:2102.01010 の本文と付録 B で
確認): 周期領域で

```math
\partial_t u + u\cdot\nabla u = -\nabla p + \nu \nabla^2 u + f,\qquad f = \sin(4y)\,\hat x - 0.1\,u
```

`Re = 1000`(`ν = 1/Re`、密度 1)。第2項の線形摩擦は、2次元乱流の逆カスケードで最大の渦にエネルギーが
たまるのを防ぎ、統計的に定常な乱流にする。Kochkov らの参照解は 2048² の有限体積法を空間・時間に 32 倍
間引いて 64² にしたもので、学習は 32 本 × 4800 ステップ、損失は 32 ステップの展開、精度の指標は渦度の
相関が 0.95 を切るまでの時間(いずれも本文で確認)。領域の長さ `2π` は Kochkov らの本文からは
読み取れず、同じ設定を使う LBM の研究(Fischer et al., arXiv:2504.14422。`[0, 2π]²`、`χ sin(κy) - 0.1u`、
参照は BGK の 2048²、粗い格子は 128²、Re = 10⁴)で確認した。

**LBM の単位への写し方**: `N` 節点で領域 `2π` を覆う(格子幅 `Δx = 2π/N`)。物理の速度 1 を格子の
速度 `U` に対応させると、1 ステップの物理時間は `Δt = U Δx`、格子の動粘性係数は `ν_lb = ν U / Δx`、
力(密度 1 あたり、1 ステップあたり)の振幅は `U² Δx`、摩擦の係数は `0.1 U Δx`。`U` は格子によらず
同じにする(音響スケーリング)。Mach 数が格子によらず同じになり、圧縮性の誤差が参照と粗い格子で揃う。
粗い格子の1ステップは、細かい格子の `r = N_f / N_c` ステップに当たる。

`U = 0.02` にした。定常状態の速度は二乗平均で 1.4〜1.5、最大で 3.5〜4.5(下の計算)なので、格子の
速度の最大は 0.07〜0.09、Mach 数は最大で 0.16 程度、二乗平均で 0.05。`U` を小さくすると Mach 数の
誤差は減るが、ステップ数が `1/U` に比例して増える。

外力はセル中心の位置 `y_j = (j - 1/2) Δx` で評価する(`kolmogorov_force`)。ブロック平均の位置が粗い
格子の節点に重なる約束で、参照と粗い格子で力の位相がずれない。

````julia
Base.@kwdef struct Setup
    Re::Float64 = 1000.0
    U::Float64 = 0.02       # 物理の速度 1 に当たる格子の速度
    k::Int = 4              # 強制の波数
    drag::Float64 = 0.1     # 線形摩擦(物理の単位)
    forcing::Bool = true    # false なら外力も摩擦もない(せん断層)
end

const KOLMOGOROV = Setup()
````

````
Main.var"##906".Setup(1000.0, 0.02, 4, 0.1, true)
````

格子 N での格子単位のパラメータ

````julia
function lattice_params(N, s::Setup = KOLMOGOROV)
    dx = 2π / N
    return (; dx, ν = s.U / (s.Re * dx), amplitude = s.U^2 * dx, γ = s.drag * s.U * dx,
            steps_per_unit = 1 / (s.U * dx), Δt = s.U * dx)
end
````

````
lattice_params (generic function with 2 methods)
````

物理の単位の速度場 `u0`(格子 N でなければスペクトル補間する)から計算を組む

````julia
function kolmogorov_sim(N, u0; setup = KOLMOGOROV, make = ν -> Cumulant(ν = ν), backend = BACKEND,
                        density = 1, nonequilibrium = true)
    p = lattice_params(N, setup)
    size(u0, 1) == N || (u0 = fourier_resample(u0, N))
    U = setup.U
    kw = setup.forcing ?
         (; force = kolmogorov_force(N; k = setup.k, amplitude = p.amplitude, T = Float32), brinkman = p.γ) : (;)
    return Simulation(D2Q9(), (N, N); collision = make(p.ν), backend, kw..., density, nonequilibrium,
                      velocity = (i, j) -> (U * u0[i, j, 1], U * u0[i, j, 2]))
end
````

````
kolmogorov_sim (generic function with 1 method)
````

格子 N の計算を nc 格子へブロック平均した (ρ, u)。u は格子単位のまま。和の丸め誤差を避けるため
倍精度にしてから平均する(1 に近い数を 256 個足すと、単精度では 1e-6 の誤差が出る)

````julia
function coarse_state(sim, nc)
    ρ, u = Float64.(density(sim)), Float64.(velocity(sim))
    return coarse_grain(ρ, u, size(ρ, 1) ÷ nc)
end

println("単位の換算(Re = 1000、U = 0.02)")
for N in (64, 128, 256, 512, 1024, 2048)
    p = lattice_params(N)
    @printf("  N = %4d: ν_lb = %.3e、τ = %.5f、力の振幅 %.3e、摩擦 %.3e、物理時間 1 = %6.0f ステップ\n",
            N, p.ν, 3p.ν + 0.5, p.amplitude, p.γ, p.steps_per_unit)
end
````

````
単位の換算(Re = 1000、U = 0.02)
  N =   64: ν_lb = 2.037e-04、τ = 0.50061、力の振幅 3.927e-05、摩擦 1.963e-04、物理時間 1 =    509 ステップ
  N =  128: ν_lb = 4.074e-04、τ = 0.50122、力の振幅 1.963e-05、摩擦 9.817e-05、物理時間 1 =   1019 ステップ
  N =  256: ν_lb = 8.149e-04、τ = 0.50244、力の振幅 9.817e-06、摩擦 4.909e-05、物理時間 1 =   2037 ステップ
  N =  512: ν_lb = 1.630e-03、τ = 0.50489、力の振幅 4.909e-06、摩擦 2.454e-05、物理時間 1 =   4074 ステップ
  N = 1024: ν_lb = 3.259e-03、τ = 0.50978、力の振幅 2.454e-06、摩擦 1.227e-05、物理時間 1 =   8149 ステップ
  N = 2048: ν_lb = 6.519e-03、τ = 0.51956、力の振幅 1.227e-06、摩擦 6.136e-06、物理時間 1 =  16297 ステップ

````

64² では `τ - 1/2 = 6e-4` になり、粗い格子の計算は BGK が発散しうる条件になる(#56 の比較に要る条件)。

**初期場と助走**: 流れ関数の乱数のフーリエ級数で、スペクトルの山が波数 4 にある発散のない速度場を作り
(`random_velocity_field`、二乗平均 1。Kochkov らも山の波数を 4 にしている)、512² で物理時間 40
(Kochkov らの burn-in と同じ長さ)走らせて統計的に定常な状態にする。乱数は自前の SplitMix64 で、
Julia の版によらず同じ場になる。

````julia
burnin_steps(N, T = 40, s::Setup = KOLMOGOROV) = round(Int, T * lattice_params(N, s).steps_per_unit)

function burned_in(seed; N = 512, T = 40, setup = KOLMOGOROV)
    sim = kolmogorov_sim(N, random_velocity_field(N; seed, urms = 1.0); setup)
    step!(sim, burnin_steps(N, T, setup))
    return velocity(sim) ./ setup.U
end

u_burn = cached("burnin_seed1_U0.02_Re1000") do
    burned_in(1)
end
let sp = hypot.(u_burn[:, :, 1], u_burn[:, :, 2])
    @printf("助走後(seed 1、512²、t = 40): 速度の二乗平均 %.3f、最大 %.3f\n", sqrt(sum(abs2, sp) / length(sp)), maximum(sp))
end
````

````
助走後(seed 1、512²、t = 40): 速度の二乗平均 1.435、最大 3.555

````

## 2. 参照計算の衝突演算子と、解像度についての収束

助走した場(512²)をスペクトル補間して 256²〜2048² に置き、各衝突演算子で物理時間 5 だけ走らせる。
0.25 ごとに 128² へブロック平均した速度を集め、64² に平均した渦度で比べる。基準は 2048² の
Cumulant。カオス的な流れなので、軌道が比べられるのは相関が切れる前(次節)だけで、統計量は時間平均の
スペクトルで比べる。

````julia
const OPERATORS = [("BGK", ν -> BGK(ν = ν)), ("TRT", ν -> TRT(ν = ν)), ("Regularized", ν -> Regularized(ν = ν)),
                   ("RecursiveRegularized", ν -> RecursiveRegularized(ν = ν)),
                   ("CentralMoment", ν -> CentralMoment(ν = ν)), ("Cumulant", ν -> Cumulant(ν = ν))]
````

````
6-element Vector{Tuple{String, Function}}:
 ("BGK", Main.var"##906".var"#18#19"())
 ("TRT", Main.var"##906".var"#20#21"())
 ("Regularized", Main.var"##906".var"#22#23"())
 ("RecursiveRegularized", Main.var"##906".var"#24#25"())
 ("CentralMoment", Main.var"##906".var"#26#27"())
 ("Cumulant", Main.var"##906".var"#28#29"())
````

nc 格子へ平均した速度を、物理時間 dt ごとに nout 回集める(最初の状態を含めて nout + 1 個)

````julia
function trajectory(sim, nc, dt, nout; setup = KOLMOGOROV)
    N = size(sim)[1]
    n = round(Int, dt * lattice_params(N, setup).steps_per_unit)
    out = [coarse_state(sim, nc)[2] ./ setup.U]
    for _ in 1:nout
        step!(sim, n)
        push!(out, coarse_state(sim, nc)[2] ./ setup.U)
    end
    return out
end

ω64(u) = vorticity(size(u, 1) == 64 ? u : block_average(u, size(u, 1) ÷ 64))
relerr(a, b) = sqrt(sum(abs2, ω64(a) .- ω64(b)) / sum(abs2, ω64(b)))

convergence = cached("convergence_U0.02_Re1000") do
    trajs = Dict{Tuple{String,Int},Vector{Array{Float64,3}}}()
    trajs[("Cumulant", 2048)] = trajectory(kolmogorov_sim(2048, u_burn), 128, 0.25, 20)
    for N in (256, 512, 1024), (name, make) in OPERATORS
        trajs[(name, N)] = trajectory(kolmogorov_sim(N, u_burn; make), 128, 0.25, 20)
    end
    trajs
end
````

時間平均のエネルギースペクトル(t ∈ [1, 5]、128² の場)

````julia
function mean_spectrum(tr; range = 5:21)
    E = zeros(length(energy_spectrum(tr[1])[2]))
    for k in range
        E .+= energy_spectrum(tr[k])[2]
    end
    return E ./ length(range)
end

let ref = convergence[("Cumulant", 2048)], Eref = mean_spectrum(ref)
    println("\n2048² Cumulant との差(64² の渦度の相対誤差、t = 1 と 2)と、自己収束(512² と 1024² の差)、")
    println("時間平均スペクトルの最大の相対差(128² の場、2 ≤ k ≤ 32)、2048² との渦度の相関の最小(t ≤ 5)")
    @printf("  %-21s %5s  %-19s  %-19s  %-10s %s\n", "演算子", "N", "対 2048²(t=1, 2)", "512²↔1024²(t=1, 2)", "スペクトル", "最小相関")
    for N in (256, 512, 1024), (name, _) in OPERATORS
        tr = convergence[(name, N)]
        b, c = convergence[(name, 512)], convergence[(name, 1024)]
        E = mean_spectrum(tr)
        cmin = minimum(vorticity_correlation(ω64(tr[k]), ω64(ref[k])) for k in eachindex(tr))
        @printf("  %-21s %5d  %.1e  %.1e      %.1e  %.1e      %.3f      %.3f\n", name, N, relerr(tr[5], ref[5]), relerr(tr[9], ref[9]),
                relerr(b[5], c[5]), relerr(b[9], c[9]), maximum(abs.(E[3:33] ./ Eref[3:33] .- 1)), cmin)
    end
end
````

````

2048² Cumulant との差(64² の渦度の相対誤差、t = 1 と 2)と、自己収束(512² と 1024² の差)、
時間平均スペクトルの最大の相対差(128² の場、2 ≤ k ≤ 32)、2048² との渦度の相関の最小(t ≤ 5)
  演算子                    N  対 2048²(t=1, 2)     512²↔1024²(t=1, 2)   スペクトル 最小相関
  BGK                     256  5.9e-03  1.2e-02      1.3e-03  5.5e-03      0.041      0.999
  TRT                     256  3.9e-02  9.5e-02      5.5e-03  1.4e-02      0.202      0.784
  Regularized             256  6.4e-03  1.4e-02      1.0e-03  2.6e-03      0.019      0.997
  RecursiveRegularized    256  6.1e-03  1.3e-02      9.7e-04  2.5e-03      0.019      0.997
  CentralMoment           256  6.3e-03  1.4e-02      1.0e-03  2.3e-03      0.018      0.997
  Cumulant                256  6.3e-03  1.4e-02      1.0e-03  2.3e-03      0.017      0.997
  BGK                     512  2.2e-03  5.8e-03      1.3e-03  5.5e-03      0.012      1.000
  TRT                     512  6.6e-03  1.6e-02      5.5e-03  1.4e-02      0.032      0.992
  Regularized             512  2.2e-03  5.6e-03      1.0e-03  2.6e-03      0.011      1.000
  RecursiveRegularized    512  2.2e-03  5.8e-03      9.7e-04  2.5e-03      0.012      1.000
  CentralMoment           512  2.1e-03  5.6e-03      1.0e-03  2.3e-03      0.011      1.000
  Cumulant                512  2.1e-03  5.5e-03      1.0e-03  2.3e-03      0.010      1.000
  BGK                    1024  2.8e-03  1.1e-02      1.3e-03  5.5e-03      0.017      0.998
  TRT                    1024  1.4e-03  3.5e-03      5.5e-03  1.4e-02      0.004      1.000
  Regularized            1024  1.8e-03  6.9e-03      1.0e-03  2.6e-03      0.011      0.999
  RecursiveRegularized   1024  1.9e-03  7.1e-03      9.7e-04  2.5e-03      0.012      0.999
  CentralMoment          1024  1.7e-03  6.6e-03      1.0e-03  2.3e-03      0.012      0.999
  Cumulant               1024  1.7e-03  6.5e-03      1.0e-03  2.3e-03      0.010      0.999

````

結果(下の出力):

- 256²〜1024² のどの演算子も発散しない。物理時間 5 までの 2048² との渦度の相関は、TRT 以外は 256² から
  0.997 以上。TRT は 256² で 0.78、512² で 0.99 まで下がる。粗い格子(64²)に平均した量で見ると、
  TRT 以外は 256² でもかなり収束している。
- 512² と 1024² の差(自己収束)は Regularized 系・CentralMoment・Cumulant が最も小さく(t = 1 で約 1.0e-3)、
  BGK はやや大きく(1.3e-3)、TRT は 5 倍大きい(5.5e-3)。TRT(Λ = 3/16)は τ が 1/2 に近いと反対称の緩和時間が大きくなり、
  64²・128² では発散した(6節)。
- **参照は Cumulant の 1024² にする**。自己収束が最も良い組で、Galilei 不変性の誤差が小さい。1024² と
  2048² の時間平均スペクトルの差は k ≤ 32 で 1 % 程度(時間平均が5時間単位と短いことによる揺らぎを含む)。
  粗い格子 64² へは `r = 16`、128² へは `r = 8`。

## 3. 相関が切れる時間(Lyapunov 時間の目安)

同じ初期場に小さな摂動(相対振幅 `ε`)を加えた双子の計算(512²、Cumulant)で、64² に平均した渦度の差の
伸びを測る。差が指数的に伸びる区間の傾きが最大 Lyapunov 指数の目安になる。比較のため、同じ初期場からの
512² と 1024² の差も測る(離散化の誤差が摂動の役をする)。

````julia
lyapunov = cached("lyapunov_U0.02_Re1000") do
    pert = random_velocity_field(512; seed = 999, urms = 1.0)
    runs = Dict{Any,Vector{Array{Float64,3}}}()
    for ε in (0.0, 1e-2, 1e-4, 1e-6)
        runs[(512, ε)] = trajectory(kolmogorov_sim(512, u_burn .+ ε .* pert), 128, 0.5, 60)
    end
    runs[(1024, 0.0)] = trajectory(kolmogorov_sim(1024, u_burn), 128, 0.5, 60)
    runs
end

const LYAP_T = 0:0.5:30
lyap_curves = Dict(key => (corr = [vorticity_correlation(ω64(lyapunov[key][k]), ω64(lyapunov[(512, 0.0)][k])) for k in eachindex(LYAP_T)],
                           δ = [relerr(lyapunov[key][k], lyapunov[(512, 0.0)][k]) for k in eachindex(LYAP_T)])
                   for key in [(512, 1e-2), (512, 1e-4), (512, 1e-6), (1024, 0.0)])
````

````
Dict{Tuple{Int64, Float64}, @NamedTuple{corr::Vector{Float64}, δ::Vector{Float64}}} with 4 entries:
  (512, 0.0001) => (corr = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.999999, 0.999998, 0.999998, 0.999996, 0.999994, 0.999991, 0.999987, 0.999982, 0.999975, 0.999951, 0.999857, 0.999304, 0.997687, 0.995958, 0.996986, 0.995206, 0.989042, 0.977953, 0.952107, 0.907159, 0.875039, 0.846425, 0.785117, 0.648442, 0.551928, 0.407216, 0.239348, 0.14699, 0.122088, 0.133645, 0.118439, 0.0424999, 0.0096263, 0.00963032, -0.138444, -0.020051, 0.00853556, 0.0172724, 0.0471712, 0.04968, 0.0183049, 0.0929426, 0.0491689, 0.00260327, 0.142057, 0.13315, -0.048668, -0.0990473, -0.0407784, 0.0545334, 0.152839, 0.127312, 0.0890191], δ = [9.9235e-5, 0.000133167, 0.000197346, 0.000273206, 0.000363486, 0.000514203, 0.000672102, 0.000978883, 0.00148268, 0.00219935, 0.00221943, 0.00266532, 0.00334385, 0.00435052, 0.00514129, 0.00595393, 0.00705659, 0.00991511, 0.0168864, 0.0373087, 0.0680075, 0.0898372, 0.0775866, 0.0978892, 0.147821, 0.209275, 0.307503, 0.427165, 0.495947, 0.552276, 0.658276, 0.851442, 0.961647, 1.09418, 1.23319, 1.29166, 1.31222, 1.3234, 1.33023, 1.35398, 1.35588, 1.33488, 1.40736, 1.33131, 1.31483, 1.27766, 1.24198, 1.25039, 1.29301, 1.2761, 1.32642, 1.36774, 1.27804, 1.29215, 1.38935, 1.37556, 1.31662, 1.24262, 1.17833, 1.20973, 1.24661])
  (1024, 0.0) => (corr = [1.0, 1.0, 0.999999, 0.999995, 0.999989, 0.999981, 0.999972, 0.99996, 0.999945, 0.999885, 0.999837, 0.999814, 0.999662, 0.999409, 0.999349, 0.99923, 0.998772, 0.998079, 0.996331, 0.991747, 0.979896, 0.967155, 0.95326, 0.883939, 0.754728, 0.596042, 0.469992, 0.355418, 0.362073, 0.218279, 0.143418, 0.181608, 0.198442, 0.133898, 0.175804, 0.153766, 0.00256387, 0.111059, 0.135485, 0.237229, 0.145737, 0.0431682, -0.0321296, -0.0020752, 0.0206925, 0.120925, 0.15112, 0.179635, 0.143852, 0.134892, 0.097991, 0.0509044, -0.0210184, 0.0222997, 0.0803357, 0.027252, -0.0504392, -0.0390049, -0.00640527, 0.028374, -0.0216192], δ = [0.000224718, 0.000686297, 0.00155806, 0.00320155, 0.00473495, 0.00620907, 0.00751431, 0.00894949, 0.0105535, 0.0152059, 0.018087, 0.019321, 0.0260104, 0.0344125, 0.0361443, 0.0393237, 0.0495902, 0.0620061, 0.0856845, 0.128432, 0.200303, 0.256833, 0.307108, 0.482875, 0.700274, 0.904318, 1.03481, 1.14825, 1.15334, 1.29867, 1.37253, 1.33816, 1.31831, 1.35188, 1.30486, 1.30729, 1.39706, 1.30387, 1.26892, 1.16901, 1.2431, 1.33012, 1.37541, 1.36048, 1.35692, 1.29604, 1.29256, 1.29649, 1.34684, 1.36151, 1.39456, 1.4371, 1.49557, 1.46336, 1.41057, 1.45207, 1.50827, 1.49983, 1.47613, 1.446, 1.47374])
  (512, 0.01) => (corr = [0.999952, 0.999912, 0.999806, 0.999625, 0.999333, 0.998651, 0.997685, 0.99517, 0.989071, 0.979167, 0.978826, 0.970171, 0.956935, 0.934646, 0.91495, 0.892023, 0.890714, 0.869293, 0.820509, 0.747022, 0.621261, 0.44334, 0.352839, 0.343091, 0.289176, 0.202687, 0.252002, 0.128513, 0.164953, 0.0658392, 0.0572538, 0.122183, 0.0717943, 0.0264182, -0.0243546, 0.0749146, -0.113249, -0.146741, 0.0766253, 0.118062, 0.0378759, 0.0806657, 0.0799022, 0.0469142, 0.0465874, -0.019332, 0.0013244, -0.0455768, -0.0635628, 0.0367335, -0.0228546, -0.0479377, -0.0346099, 0.0325302, 0.187131, 0.278353, 0.216892, 0.110418, 0.104087, 0.173509, 0.144407], δ = [0.00992354, 0.0133259, 0.0197631, 0.0274129, 0.0365439, 0.0519368, 0.0680146, 0.0982148, 0.147661, 0.203868, 0.205497, 0.243909, 0.293055, 0.360282, 0.409862, 0.460587, 0.464544, 0.510366, 0.600931, 0.710231, 0.859067, 1.03695, 1.11571, 1.11546, 1.15833, 1.2314, 1.18518, 1.27471, 1.24615, 1.31278, 1.33986, 1.30777, 1.34274, 1.36795, 1.38206, 1.29084, 1.42338, 1.45049, 1.29568, 1.25723, 1.3071, 1.27828, 1.30263, 1.36516, 1.39114, 1.44596, 1.43492, 1.47772, 1.49607, 1.42609, 1.47431, 1.48539, 1.46294, 1.39651, 1.28844, 1.24737, 1.34551, 1.47373, 1.51274, 1.46631, 1.47635])
  (512, 1.0e-6) => (corr = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.999999, 0.999999, 0.999997, 0.999993, 0.999988, 0.999981, 0.999968, 0.999928, 0.999862, 0.999782, 0.999678, 0.99949, 0.999005, 0.998173, 0.997474, 0.996501, 0.994103, 0.990105, 0.978553, 0.957513, 0.929376, 0.89459, 0.838453, 0.771196, 0.692581, 0.627236, 0.507519, 0.346331, 0.379593, 0.346664, 0.350339, 0.219947, 0.0944671, 0.0925494, 0.11812, 0.113164, 0.10733], δ = [9.9217e-7, 1.54843e-6, 2.30871e-6, 3.14463e-6, 4.16183e-6, 5.81835e-6, 7.28854e-6, 9.48272e-6, 1.31485e-5, 2.08758e-5, 2.19436e-5, 2.60259e-5, 2.94928e-5, 3.49817e-5, 4.2823e-5, 4.92127e-5, 5.65768e-5, 7.38294e-5, 0.000129001, 0.000281786, 0.00051145, 0.000697282, 0.000611235, 0.000797048, 0.00118715, 0.00167013, 0.00251132, 0.00366788, 0.00492063, 0.00622278, 0.00798426, 0.0120119, 0.0165916, 0.0208991, 0.0253682, 0.0319484, 0.0446055, 0.0604288, 0.071034, 0.0835993, 0.108451, 0.140435, 0.206767, 0.290756, 0.373333, 0.454623, 0.561245, 0.667821, 0.779483, 0.870227, 1.01984, 1.20102, 1.17059, 1.16836, 1.12985, 1.21463, 1.30032, 1.32554, 1.34057, 1.35386, 1.34924])
````

差が 1e-3〜1e-1 の区間の、log(差) の時刻についての最小二乗の傾き

````julia
function growth_rate(t, δ; lo = 1e-3, hi = 1e-1)
    idx = findall(x -> lo <= x <= hi, δ)
    length(idx) >= 3 || return NaN
    x, y = collect(t[idx]), log.(δ[idx])
    return sum((x .- sum(x) / length(x)) .* (y .- sum(y) / length(y))) / sum(abs2, x .- sum(x) / length(x))
end

println("\n双子の計算: 64² の渦度の差の伸び")
for key in [(512, 1e-2), (512, 1e-4), (512, 1e-6), (1024, 0.0)]
    c = lyap_curves[key]
    λ = growth_rate(LYAP_T, c.δ)
    @printf("  %-15s λ = %.2f(e 倍になる時間 %.1f)、相関 0.95 を切る時刻 %.1f\n",
            key[2] == 0 ? "512² ↔ 1024²" : @sprintf("ε = %.0e", key[2]), λ, 1 / λ, decorrelation_time(LYAP_T, c.corr))
end
````

````

双子の計算: 64² の渦度の差の伸び
  ε = 1e-02       λ = 0.65(e 倍になる時間 1.5)、相関 0.95 を切る時刻 6.5
  ε = 1e-04       λ = 0.60(e 倍になる時間 1.7)、相関 0.95 を切る時刻 13.5
  ε = 1e-06       λ = 0.57(e 倍になる時間 1.8)、相関 0.95 を切る時刻 22.0
  512² ↔ 1024²    λ = 0.43(e 倍になる時間 2.3)、相関 0.95 を切る時刻 11.5

````

結果(下の出力): 差は物理時間あたり `λ ≈ 0.6` の割合で指数的に伸び、**Lyapunov 時間(e 倍になる時間)は
物理時間で約 1.5〜2**(64² の格子で 800〜900 ステップ)。摂動 `ε = 1e-4` の双子は t ≈ 13.5、`1e-6` は t ≈ 22 で
相関 0.95 を切る。512² と 1024² の差は t ≈ 11.5 で 0.95 を切る。単精度の丸め誤差(相対 1e-7)を種にしても
物理時間 25 程度で軌道は別物になる。したがって **参照の軌道と粗い格子の軌道の比較は、物理時間 10 程度
(Lyapunov 時間の 5 倍)までしか意味を持たない**。データの1本の長さは物理時間 10 にした。それより長い
比較は統計量(スペクトル、エネルギー)で行う。

## 4. 粗視化の手順

**時間**: 音響スケーリング(`U` を共通にする)。粗い格子の1ステップ = 細かい格子の `r` ステップ。
拡散スケーリング(`ν_lb` を共通にする)にすると粗い格子の Mach 数が `r` 倍になり、`r = 16` では
格子の速度が 1 を超えるので使えない。データは粗い格子の 16 ステップごと(物理時間 0.031)に保存する。

**空間**: ブロック平均(`r × r` 節点の平均。速度は運動量を平均して密度の平均で割る、`coarse_grain`)と、
スペクトルの打ち切り(`fourier_resample`。粗い格子のナイキスト波数より下を残してセル中心で評価)を比べる。

**分布 f**: 粗い格子の計算は分布から始まる。次の4通りを比べる。

- `eq`: 平衡分布 `f^eq(ρ̄, ū)` だけ
- `eq+neq`: 平衡分布 + Chapman-Enskog の1次の非平衡部分(粗い格子の `ū` の中心差分と粗い格子の `τ` から。
  `Simulation(...; density = ρ̄, velocity = ū, nonequilibrium = true)` がこれを作る)
- `eq+neq (ρ=1)`: 上と同じで、密度を一様な 1 にする(密度の揺らぎを捨てる)
- `f平均`: 細かい格子の(衝突後の)分布をそのままブロック平均する。非平衡部分は細かい格子の `τ` と
  `r` 分の1の格子の勾配を持つので、粗い格子にとっては1桁以上小さく、2次のモーメントには
  部分格子の応力 `⟨ρuu⟩ - ρ̄ūū` が入る

粗い格子(64²、Cumulant)をそれぞれから始め、1 ステップごとに、粗視化した参照(1024² を 16 ステップ
ごとに平均)と比べる。初期層は、最初の数十ステップの密度の誤差(音波)と速度の誤差に出る。

1024² の参照を nsteps(粗い格子のステップ)だけ進め、各ステップの粗視化した (ρ, u) を集める。
最初の状態ではブロック平均した分布と、スペクトルの打ち切りも返す

````julia
function initial_layer_reference(u0; Nf = 1024, nc = 64, nsteps = 64)
    r = Nf ÷ nc
    sim = kolmogorov_sim(Nf, u0)
    step!(sim, lattice_params(Nf).steps_per_unit |> x -> 16 * round(Int, x / 16))  # 1024² で物理時間 1 の助走
    f = Float64.(distribution(sim))
    ρf, uf = Float64.(density(sim)), Float64.(velocity(sim))
    fbar = block_average(f, r)
    Πc = fine_stress(f, ρf, uf, Nf, nc)
    spectral = (fourier_resample(ρf, nc), fourier_resample(uf, nc))
    states = [coarse_grain(ρf, uf, r)]
    spectral_states = [spectral]
    for _ in 1:nsteps
        step!(sim, r)
        ρf, uf = Float64.(density(sim)), Float64.(velocity(sim))
        push!(states, coarse_grain(ρf, uf, r))
        push!(spectral_states, (fourier_resample(ρf, nc), fourier_resample(uf, nc)))
    end
    return (; states, spectral_states, fbar, Πc)
end
````

````
initial_layer_reference (generic function with 1 method)
````

節点 (i, j) の力の合計(体積力 + 摩擦。格子 N、格子単位)

````julia
function total_force(N, i, j, ρ, ux, uy; setup = KOLMOGOROV)
    p = lattice_params(N, setup)
    gx = setup.forcing ? p.amplitude * sin(setup.k * cell_center(j, N)) : 0.0
    γ = setup.forcing ? p.γ : 0.0
    return (gx - γ * ρ * ux, -γ * ρ * uy)
end

const C9 = LatticeBoltzmann.velocities(D2Q9())
const W9 = LatticeBoltzmann.weights(D2Q9(), Float64)
eq9(q, ρ, ux, uy) = (cu = C9[q][1] * ux + C9[q][2] * uy; W9[q] * ρ * (1 + 3cu + 9cu^2 / 2 - 3(ux^2 + uy^2) / 2))
````

````
eq9 (generic function with 1 method)
````

細かい格子(衝突後の分布 f)の非平衡応力を、粗い格子の衝突前の非平衡応力に直してブロック平均する。
衝突後の2次のモーメントは Π^eq + (1 - ω) Π^neq + (1 - ω/2)(uF + Fu)(Guo の外力項)。格子単位の
ひずみ速度は粗い格子で r 倍、Π^neq ∝ τ S なので、粗い格子の値は (τ_c/τ_f) r ⟨Π^neq_f⟩

````julia
function fine_stress(f, ρ, u, Nf, nc)
    r = Nf ÷ nc
    ωf, ωc = 1 / (3lattice_params(Nf).ν + 0.5), 1 / (3lattice_params(nc).ν + 0.5)
    Π = zeros(Nf, Nf, 3)
    for j in 1:Nf, i in 1:Nf
        ux, uy = u[i, j, 1], u[i, j, 2]
        Fx, Fy = total_force(Nf, i, j, ρ[i, j], ux, uy)
        for q in 1:9
            d = f[i, j, q] - eq9(q, ρ[i, j], ux, uy)
            Π[i, j, 1] += C9[q][1]^2 * d
            Π[i, j, 2] += C9[q][1] * C9[q][2] * d
            Π[i, j, 3] += C9[q][2]^2 * d
        end
        Π[i, j, 1] -= (1 - ωf / 2) * 2ux * Fx
        Π[i, j, 2] -= (1 - ωf / 2) * (ux * Fy + uy * Fx)
        Π[i, j, 3] -= (1 - ωf / 2) * 2uy * Fy
    end
    return block_average(Π ./ (1 - ωf), r) .* (r * ωf / ωc)
end
````

````
fine_stress (generic function with 1 method)
````

粗い格子の衝突後の分布を (ρ, u, Π^neq) から組む: 平衡分布 + (1 - ω) × Hermite の2次の項 + Guo の力の項

````julia
function moment_distribution(ρ, u, Π)
    n = size(ρ, 1)
    ω = 1 / (3lattice_params(n).ν + 0.5)
    f = zeros(n, n, 9)
    for j in 1:n, i in 1:n
        ux, uy = u[i, j, 1], u[i, j, 2]
        Fx, Fy = total_force(n, i, j, ρ[i, j], ux, uy)
        Pxx, Pxy, Pyy = (1 - ω) .* (Π[i, j, 1], Π[i, j, 2], Π[i, j, 3])
        for q in 1:9
            cx, cy = C9[q]
            neq = W9[q] * 9 / 2 * ((cx^2 - 1 / 3) * Pxx + 2cx * cy * Pxy + (cy^2 - 1 / 3) * Pyy)
            f[i, j, q] = eq9(q, ρ[i, j], ux, uy) + neq + W9[q] * 3 * (cx * Fx + cy * Fy) / 2
        end
    end
    return f
end
````

````
moment_distribution (generic function with 1 method)
````

細かい格子の分布のブロック平均は、衝突後の運動量に細かい格子の力の半分 F_f/2 を含む。粗い格子の
`velocity` は粗い格子の力の半分 F_c/2 を引くので、力の項を `w 3 c⋅(F_c - ⟨F_f⟩)/2` だけ付け替える

````julia
function reforce(fbar, ρ, u, Nf)
    n = size(fbar, 1)
    r = Nf ÷ n
    f = copy(fbar)
    for j in 1:n, i in 1:n
        Fc = total_force(n, i, j, ρ[i, j], u[i, j, 1], u[i, j, 2])
        # 細かい格子の力のブロック平均(摩擦は ρu の平均に比例するので、粗い格子の値の 1/r)
        gf = sum(total_force(Nf, (i - 1) * r + a, (j - 1) * r + b, 0.0, 0.0, 0.0)[1] for a in 1:r, b in 1:r) / r^2
        gc = lattice_params(n).amplitude * sin(KOLMOGOROV.k * cell_center(j, n))
        Ff = (gf + (Fc[1] - gc) / r, Fc[2] / r)
        for q in 1:9
            f[i, j, q] += W9[q] * 3 * (C9[q][1] * (Fc[1] - Ff[1]) + C9[q][2] * (Fc[2] - Ff[2])) / 2
        end
    end
    return f
end
````

````
reforce (generic function with 1 method)
````

粗い格子の計算を、格子単位の (ρ, u) から作る

````julia
function coarse_sim(ρ, u; setup = KOLMOGOROV, make = ν -> Cumulant(ν = ν), nonequilibrium = true,
                    backend = CPU(), unit_density = false)
    n = size(ρ, 1)
    p = lattice_params(n, setup)
    kw = setup.forcing ?
         (; force = kolmogorov_force(n; k = setup.k, amplitude = p.amplitude, T = Float32), brinkman = p.γ) : (;)
    return Simulation(D2Q9(), (n, n); collision = make(p.ν), backend, kw..., nonequilibrium,
                      density = unit_density ? 1 : ρ, velocity = (i, j) -> (u[i, j, 1], u[i, j, 2]))
end

function initial_layer_errors(sim, states)
    eρ, eu = Float64[], Float64[]
    for k in eachindex(states)
        k > 1 && step!(sim)
        ρr, ur = states[k]
        push!(eρ, sqrt(sum(abs2, density(sim) .- ρr) / length(ρr)))
        push!(eu, sqrt(sum(abs2, velocity(sim) .- ur) / sum(abs2, ur)))
    end
    return (; eρ, eu)
end

initial_layer = cached("initial_layer_U0.02_Re1000_v2") do
    ref = initial_layer_reference(u_burn)
    ρ0, u0 = ref.states[1]
    res = Dict{String,Any}()
    res["eq"] = initial_layer_errors(coarse_sim(ρ0, u0; nonequilibrium = false), ref.states)
    res["eq+neq"] = initial_layer_errors(coarse_sim(ρ0, u0), ref.states)
    res["eq+neq (ρ=1)"] = initial_layer_errors(coarse_sim(ρ0, u0; unit_density = true), ref.states)
    res["f平均"] = initial_layer_errors(set_distribution!(coarse_sim(ρ0, u0), reforce(ref.fbar, ρ0, u0, 1024)), ref.states)
    res["eq+細かい応力"] = initial_layer_errors(set_distribution!(coarse_sim(ρ0, u0), moment_distribution(ρ0, u0, ref.Πc)),
                                             ref.states)
    # スペクトルの打ち切り: 同じ打ち切りをした参照と比べる
    ρs, us = ref.spectral_states[1]
    res["eq+neq(スペクトル)"] = initial_layer_errors(coarse_sim(ρs, us), ref.spectral_states)
    # BGK でも同じ傾向か
    res["eq (BGK)"] = initial_layer_errors(coarse_sim(ρ0, u0; nonequilibrium = false, make = ν -> BGK(ν = ν)), ref.states)
    res["eq+neq (BGK)"] = initial_layer_errors(coarse_sim(ρ0, u0; make = ν -> BGK(ν = ν)), ref.states)
    res["f平均 (BGK)"] = initial_layer_errors(set_distribution!(coarse_sim(ρ0, u0; make = ν -> BGK(ν = ν)),
                                                                reforce(ref.fbar, ρ0, u0, 1024)), ref.states)
    res
end

println("\n初期層: 粗い格子(64²)を粗視化した参照から始めたときの誤差(ステップ 1, 4, 16, 64)")
println("  密度の誤差は二乗平均、速度は相対誤差(二乗和の比の平方根)")
for name in ["eq", "eq+neq", "eq+neq (ρ=1)", "f平均", "eq+細かい応力", "eq+neq(スペクトル)", "eq (BGK)", "eq+neq (BGK)", "f平均 (BGK)"]
    e = initial_layer[name]
    @printf("  %-20s ρ: %.1e %.1e %.1e %.1e   u: %.1e %.1e %.1e %.1e\n", name, e.eρ[2], e.eρ[5], e.eρ[17], e.eρ[65],
            e.eu[2], e.eu[5], e.eu[17], e.eu[65])
end
````

````

初期層: 粗い格子(64²)を粗視化した参照から始めたときの誤差(ステップ 1, 4, 16, 64)
  密度の誤差は二乗平均、速度は相対誤差(二乗和の比の平方根)
  eq                   ρ: 4.1e-05 6.4e-05 9.7e-05 2.2e-04   u: 3.0e-02 1.3e-02 1.7e-02 2.2e-02
  eq+neq               ρ: 4.3e-05 7.2e-05 8.9e-05 2.2e-04   u: 9.9e-03 8.3e-03 1.1e-02 1.6e-02
  eq+neq (ρ=1)         ρ: 1.5e-03 1.3e-03 9.2e-04 7.1e-04   u: 1.1e-02 1.9e-02 2.4e-02 2.5e-02
  f平均                ρ: 3.6e-05 6.5e-05 9.6e-05 2.2e-04   u: 2.9e-02 1.2e-02 1.6e-02 2.2e-02
  eq+細かい応力        ρ: 3.7e-05 8.1e-05 9.2e-05 2.2e-04   u: 5.3e-03 6.0e-03 9.0e-03 1.6e-02
  eq+neq(スペクトル)   ρ: 4.2e-05 7.9e-05 9.2e-05 2.2e-04   u: 1.2e-02 1.1e-02 1.4e-02 2.0e-02
  eq (BGK)             ρ: 4.1e-05 2.4e-04 2.3e-04 2.3e-04   u: 3.0e-02 1.8e-02 1.9e-02 2.2e-02
  eq+neq (BGK)         ρ: 4.5e-05 2.1e-04 2.0e-04 2.2e-04   u: 1.0e-02 9.2e-03 1.2e-02 1.5e-02
  f平均 (BGK)          ρ: 3.6e-05 2.4e-04 2.2e-04 2.3e-04   u: 2.9e-02 1.7e-02 1.9e-02 2.1e-02

````

結果(下の出力)は5節の選択の根拠:

- 1 ステップ後の速度の相対誤差は `eq` が 3.0e-2、`eq+neq` が 9.9e-3。非平衡部分を入れると初期層が
  3 分の 1 になり、64 ステップ後も `eq+neq` が小さい(1.6e-2 と 2.2e-2)。
- `f平均` は `eq` とほぼ同じ。細かい格子の非平衡部分は粗い格子にとって小さすぎ(上の説明)、粗い格子の
  ひずみ速度に見合った応力を持たない。
- 密度を 1 にすると(`ρ=1`)密度の誤差が 30 倍になり、音波が残る。密度の揺らぎは捨てられない。
- 細かい格子の応力を粗視化して非平衡部分を作ると(`eq+細かい応力`)さらに小さい(5.3e-3)が、データに
  応力を加える必要がある。データセットは `(ρ, u)` だけを持ち、粗い格子は `eq+neq` で始める。

粗視化そのものが質量と運動量を保つことはテスト
(`test/reference.jl`)で確かめている。

## 5. データセット

1本の軌道: 乱数の初期場(`seed`)→ 512² で物理時間 40 の助走 → 1024² へスペクトル補間 → 1024² で物理時間 1
(初期層を捨てる)→ 物理時間 10 を記録。64² へブロック平均した `(ρ, u_x, u_y)`(格子単位、Float32)を、粗い
格子の 16 ステップごと(細かい格子の 256 ステップごと)に保存する。1本 = 321 個のスナップショット。

| 分割 | 内容 | seed |
|---|---|---|
| train | Re = 1000、8 本 | 1〜8 |
| val | Re = 1000、2 本 | 9, 10 |
| test | Re = 1000、2 本 | 11, 12 |
| gen_re500 | Re = 500、1 本(1024²) | 21 |
| gen_re2000 | Re = 2000、1 本(2048²、記録は物理時間 5) | 22 |
| gen_shear | 二重周期せん断層(外力・摩擦なし、Re = 10⁴、助走なし、1024²) | なし |

Re = 2000 では Kraichnan のスケールが `Re^{-1/2}` で縮むので、参照を 2048² にした(助走は 1024²)。
二重周期せん断層は Minion & Brown(1997)の thin shear layer の初期条件(`κ = 80`、`δ = 0.05`)を、領域
`2π` に引き伸ばしたもの(物理の速度 1、`ν = 2π/10⁴`、つまり領域の長さで測った Re が 10⁴)。
初期場から巻き上がるまでの過渡を含む。

````julia
const NC = 64
# せん断層: `ν = 2π/10⁴`。`lattice_params` は `ν = 1/Re` として換算するので `Re = 10⁴/(2π)` を渡す
const SHEAR_SETUP = Setup(Re = 1e4 / (2π), forcing = false)
const SNAPSHOT_STEPS = 16     # 粗い格子のステップ数

Base.@kwdef struct Trajectory
    split::String
    name::String
    seed::Int = 0
    setup::Setup = KOLMOGOROV
    Nf::Int = 1024
    Nburn::Int = 512
    T_burn::Float64 = 40.0
    T_spin::Float64 = 1.0
    nsnap::Int = 320
    shear::Bool = false
end

const DATASET = vcat([Trajectory(split = "train", name = @sprintf("seed%03d", s), seed = s) for s in 1:8],
                     [Trajectory(split = "val", name = @sprintf("seed%03d", s), seed = s) for s in 9:10],
                     [Trajectory(split = "test", name = @sprintf("seed%03d", s), seed = s) for s in 11:12],
                     [Trajectory(split = "gen_re500", name = "seed021", seed = 21, setup = Setup(Re = 500.0))],
                     [Trajectory(split = "gen_re2000", name = "seed022", seed = 22, setup = Setup(Re = 2000.0),
                                 Nf = 2048, Nburn = 1024, nsnap = 160)],
                     [Trajectory(split = "gen_shear", name = "thin_shear", setup = SHEAR_SETUP,
                                 T_burn = 0.0, T_spin = 0.0, shear = true, nsnap = 200)])
````

せん断層の初期場(物理の単位、領域の長さ 2π)

````julia
function shear_layer_velocity(N; κ = 80, δ = 0.05)
    u = zeros(N, N, 2)
    for j in 1:N, i in 1:N
        x, y = cell_center(i, N, 1), cell_center(j, N, 1)
        u[i, j, 1] = y <= 0.5 ? tanh(κ * (y - 0.25)) : tanh(κ * (0.75 - y))
        u[i, j, 2] = δ * sin(2π * (x + 0.25))
    end
    return u
end
trajectory_setup(tr::Trajectory) = tr.setup

function trajectory_metadata(tr::Trajectory)
    s = trajectory_setup(tr)
    pf, pc = lattice_params(tr.Nf, s), lattice_params(NC, s)
    r = tr.Nf ÷ NC
    return Dict{String,Any}(
        "split" => tr.split, "name" => tr.name, "seed" => tr.seed,
        "flow" => tr.shear ? "double periodic shear layer (Minion & Brown 1997 thin, kappa=80, delta=0.05)" :
                  "forced Kolmogorov flow f = sin(k y) x - drag u",
        "fields" => ["rho", "ux", "uy"], "units" => "coarse lattice units",
        "Re" => tr.shear ? 1e4 : s.Re, "viscosity_physical" => tr.shear ? 2π / 1e4 : 1 / s.Re,
        "U" => s.U, "domain_length" => 2π,
        "forcing_wavenumber" => s.forcing ? s.k : 0, "forcing_amplitude_physical" => s.forcing ? 1.0 : 0.0,
        "drag_physical" => s.forcing ? s.drag : 0.0,
        "coarse" => Dict("N" => NC, "nu" => pc.ν, "tau" => 3pc.ν + 0.5,
                         "force_amplitude" => s.forcing ? pc.amplitude : 0.0, "friction" => s.forcing ? pc.γ : 0.0,
                         "dt_physical" => pc.Δt),
        "reference" => Dict("N" => tr.Nf, "collision" => "Cumulant", "precision" => "Float32",
                            "nu" => pf.ν, "tau" => 3pf.ν + 0.5, "burn_in_N" => tr.Nburn, "burn_in_time" => tr.T_burn,
                            "spin_up_time" => tr.T_spin),
        "coarse_graining" => Dict("space" => "block average, u = <rho u>/<rho>", "factor" => r,
                                  "time" => "acoustic scaling (same U): 1 coarse step = $r fine steps",
                                  "positions" => "cell centres x_j = (j - 1/2) L / N"),
        "snapshot_every_coarse_steps" => SNAPSHOT_STEPS, "snapshot_dt_physical" => SNAPSHOT_STEPS * pc.Δt,
        "nsnapshots" => tr.nsnap + 1,
        "initial_distribution" => "equilibrium + Chapman-Enskog non-equilibrium from central differences " *
                                  "(Simulation(...; density = rho, velocity = (i, j) -> (u[i, j, 1], u[i, j, 2]), nonequilibrium = true))",
    )
end

function generate(tr::Trajectory; dir = DATA_DIR)
    prefix = joinpath(dir, tr.split, tr.name)
    isfile(prefix * ".json") && return prefix
    s = trajectory_setup(tr)
    r = tr.Nf ÷ NC
    spin_steps = Ref(0)
    t = @elapsed begin
        u0 = if tr.shear
            shear_layer_velocity(tr.Nf)
        else
            # 助走は粗めの格子で行い、記録する解像度へスペクトル補間する
            burned_in(tr.seed; N = tr.Nburn, T = tr.T_burn, setup = s)
        end
        sim = kolmogorov_sim(tr.Nf, u0; setup = s)
        nspin = SNAPSHOT_STEPS * r * round(Int, tr.T_spin * lattice_params(tr.Nf, s).steps_per_unit / (SNAPSHOT_STEPS * r))
        step!(sim, nspin)
        spin_steps[] = nspin
        data = Array{Float32}(undef, NC, NC, 3, tr.nsnap + 1)
        for k in 0:tr.nsnap
            k > 0 && step!(sim, SNAPSHOT_STEPS * r)
            ρc, uc = coarse_state(sim, NC)
            data[:, :, 1, k+1] .= ρc
            data[:, :, 2:3, k+1] .= uc
        end
    end
    meta = trajectory_metadata(tr)
    meta["generation_seconds"] = t
    meta["reference"]["spin_up_time"] = spin_steps[] / lattice_params(tr.Nf, s).steps_per_unit
    write_fields(prefix, data; metadata = meta)
    push!(TIMINGS, "生成 $(tr.split)/$(tr.name)" => t)
    return prefix
end
````

````
generate (generic function with 1 method)
````

全部を生成する(既にあるものは飛ばす)。索引 `index.json` も書く

````julia
function generate_all(; dir = DATA_DIR)
    prefixes = [generate(tr; dir) for tr in DATASET]
    index = Dict("format" => "LatticeBoltzmann.jl reference dataset v1 (issue #54)",
                 "spec" => "docs/reference_data.md",
                 "trajectories" => [Dict("split" => tr.split, "name" => tr.name,
                                         "prefix" => joinpath(tr.split, tr.name)) for tr in DATASET])
    open(joinpath(dir, "index.json"), "w") do io
        LatticeBoltzmann.JSON.json(io, index; pretty = true)
    end
    return prefixes
end

prefixes = generate_all()
let bytes = sum(filesize(p * ".bin") for p in prefixes)
    @printf("\nデータセット: %d 本、%.0f MB(%s)\n", length(prefixes), bytes / 2^20, "data/kolmogorov/")
end
````

````

データセット: 15 本、213 MB(data/kolmogorov/)

````

テスト用のごく小さな例(`test/data/kolmogorov_tiny`): 試験用の1本目の最初の3つのスナップショットを、
さらに 16² へブロック平均したもの(9 KB)。読み書きと保存則のテストに使う。

````julia
let (data, meta) = read_fields(joinpath(DATA_DIR, "test", "seed011")), path = joinpath(pkgdir(LatticeBoltzmann), "test", "data", "kolmogorov_tiny")
    if !isfile(path * ".json")
        tiny = similar(data, 16, 16, 3, 3)
        for k in 1:3
            ρc, uc = coarse_grain(Float64.(data[:, :, 1, k]), Float64.(data[:, :, 2:3, k]), 4)
            tiny[:, :, 1, k] .= ρc
            tiny[:, :, 2:3, k] .= uc
        end
        m = Dict{String,Any}(meta)
        m["note"] = "first 3 snapshots of test/seed011, block-averaged from 64^2 to 16^2 (test fixture)"
        p16 = lattice_params(16)
        m["coarse"] = Dict{String,Any}("N" => 16, "nu" => p16.ν, "tau" => 3p16.ν + 0.5, "force_amplitude" => p16.amplitude,
                                       "friction" => p16.γ, "dt_physical" => p16.Δt)
        m["coarse_graining"] = Dict{String,Any}(meta["coarse_graining"])
        m["coarse_graining"]["factor"] = 1024 ÷ 16
        m["coarse_graining"]["time"] = "acoustic scaling (same U): 1 coarse step (16^2) = 64 fine steps"
        m["snapshot_every_coarse_steps"] = 4    # 64² の 16 ステップ = 16² の 4 ステップ
        m["nsnapshots"] = 3
        delete!(m, "generation_seconds")
        write_fields(path, tiny; metadata = filter(p -> !(p.first in ("format", "dtype", "byte_order", "order", "shape", "data_file")), m))
    end
end
````

## 6. ベースライン: 粗い格子の既存の演算子

試験用の2本(seed 11、12)と汎化の評価用の3本について、粗い格子 64² の計算を保存した最初の
スナップショット(`eq+neq` で分布を作る)から始め、粗視化した参照と比べる。Kolmogorov 流れでは記録の
0、2、4 の時刻からも始め(1本あたり3つの開始時刻)、相関が 0.95 を切る時刻の平均を取る。

````julia
const BASELINES = vcat([(name, make) for (name, make) in OPERATORS],
                       [("Smagorinsky(BGK) C=0.1", ν -> Smagorinsky(BGK(ν = ν); C = 0.1)),
                        ("Smagorinsky(BGK) C=0.05", ν -> Smagorinsky(BGK(ν = ν); C = 0.05))])
````

````
8-element Vector{Tuple{String, Function}}:
 ("BGK", Main.var"##906".var"#18#19"())
 ("TRT", Main.var"##906".var"#20#21"())
 ("Regularized", Main.var"##906".var"#22#23"())
 ("RecursiveRegularized", Main.var"##906".var"#24#25"())
 ("CentralMoment", Main.var"##906".var"#26#27"())
 ("Cumulant", Main.var"##906".var"#28#29"())
 ("Smagorinsky(BGK) C=0.1", Main.var"##906".var"#111#112"())
 ("Smagorinsky(BGK) C=0.05", Main.var"##906".var"#113#114"())
````

メタデータから計算の設定を復元する

````julia
metadata_setup(meta) = startswith(meta["flow"], "double") ? SHEAR_SETUP :
                       Setup(Re = meta["Re"], U = meta["U"], k = meta["forcing_wavenumber"], drag = meta["drag_physical"])
````

````
metadata_setup (generic function with 1 method)
````

保存したスナップショット k0 から粗い格子で進め、各スナップショットの時刻の相関とスペクトルを返す

````julia
function rollout(data, meta, make, k0; nc = NC)
    setup = metadata_setup(meta)
    n = size(data, 1)
    ρ0, u0 = Float64.(data[:, :, 1, k0]), Float64.(data[:, :, 2:3, k0])
    sim = coarse_sim(ρ0, u0; setup, make)
    every = meta["snapshot_every_coarse_steps"]
    corr, energy, finite = Float64[], Float64[], true
    spec = zeros(length(energy_spectrum(u0)[2]))
    nspec = 0
    for k in k0:size(data, 4)
        k > k0 && step!(sim, every)
        u = velocity(sim)
        ok = all(isfinite, u) && maximum(abs, u) < 1
        finite &= ok
        push!(corr, ok ? vorticity_correlation(vorticity(u), vorticity(Float64.(data[:, :, 2:3, k]))) : NaN)
        push!(energy, ok ? sum(abs2, u) / 2 / n^2 : NaN)
        if ok
            spec .+= energy_spectrum(u)[2]
            nspec += 1
        end
        ok || break
    end
    return (; corr, energy, finite, spec = spec ./ max(nspec, 1))
end
````

````
rollout (generic function with 1 method)
````

参照の解像度を下げた計算(Cumulant を 64²〜512² で走らせて 64² に平均)の相関。学習で改善できる余地の目安

````julia
function resolution_rollout(data, meta, k0, N; nsnap = size(data, 4) - k0)
    setup = metadata_setup(meta)
    # 64² のスナップショット(密度と速度)をスペクトル補間した場から始める
    u0 = Float64.(data[:, :, 2:3, k0]) ./ setup.U
    ρ0 = fourier_resample(Float64.(data[:, :, 1, k0]), N)
    sim = kolmogorov_sim(N, u0; setup, density = ρ0, backend = N >= 256 ? BACKEND : CPU())
    r = N ÷ NC
    corr = Float64[]
    for k in 0:nsnap
        k > 0 && step!(sim, SNAPSHOT_STEPS * r)
        _, uc = coarse_state(sim, NC)
        push!(corr, vorticity_correlation(vorticity(uc), vorticity(Float64.(data[:, :, 2:3, k0 + k]))))
    end
    return corr
end

const STARTS = (1, 65, 129)   # 時刻 0、2、4(スナップショットの番号)

baselines = cached("baselines_v1") do
    res = Dict{Any,Any}()
    for tr in DATASET
        tr.split in ("test", "gen_re500", "gen_re2000", "gen_shear") || continue
        data, meta = read_fields(joinpath(DATA_DIR, tr.split, tr.name))
        starts = tr.split == "test" ? STARTS : (1,)
        for (name, make) in BASELINES, k0 in starts
            res[(tr.split, tr.name, name, k0)] = rollout(data, meta, make, k0)
        end
        # 参照のスペクトル(時間平均、全スナップショット)
        res[(tr.split, tr.name, "reference", 0)] =
            sum(energy_spectrum(Float64.(data[:, :, 2:3, k]))[2] for k in axes(data, 4)) ./ size(data, 4)
        if tr.split == "test"
            for N in (64, 128, 256, 512), k0 in STARTS
                res[(tr.split, tr.name, "resolution $N", k0)] = resolution_rollout(data, meta, k0, N)
            end
        end
    end
    res
end
````

表: 相関が 0.95 を切る時刻(物理時間。試験用 2 本 × 開始 3 時刻の平均と範囲)、発散の有無、
時間平均のスペクトルの参照との差(`log` の差の二乗平均、4 ≤ k ≤ 24)

````julia
snapshot_dt(meta) = meta["snapshot_dt_physical"]
test_meta = read_fields(joinpath(DATA_DIR, "test", "seed011"))[2]
const DT_SNAP = snapshot_dt(test_meta)
````

````
0.031415926535897934
````

相関が記録の終わりまで 0.95 を切らなければ、記録の長さで打ち切った下限として数える(`≥` を付ける)

````julia
function t95(c)
    t = decorrelation_time((0:length(c)-1) .* DT_SNAP, c)
    return isinf(t) ? ((length(c) - 1) * DT_SNAP, true) : (t, false)
end
fmt_t95(ts) = (any(last, ts) ? "≥" : "") * @sprintf("%.2f(%.2f〜%.2f)", sum(first, ts) / length(ts),
                                                     minimum(first, ts), maximum(first, ts))

function spectrum_error(E, Eref; ks = 4:24)
    sqrt(sum(abs2, log.(E[ks .+ 1] ./ Eref[ks .+ 1])) / length(ks))
end

println("\nベースライン(64²、試験用 Re = 1000、2 本 × 開始 3 時刻)")
@printf("  %-24s %-22s %-6s %s\n", "演算子", "t(相関 < 0.95)", "発散", "スペクトルの差")
baseline_table = []
for (name, _) in BASELINES
    ts = [t95(r.corr) for ((sp, tn, nm, k0), r) in baselines if sp == "test" && nm == name && r isa NamedTuple]
    rs = [r for ((sp, tn, nm, k0), r) in baselines if sp == "test" && nm == name && r isa NamedTuple]
    diverged = count(r -> !r.finite, rs)
    serr = [spectrum_error(r.spec, baselines[("test", tn, "reference", 0)])
            for ((sp, tn, nm, k0), r) in baselines if sp == "test" && nm == name && r isa NamedTuple && r.finite]
    push!(baseline_table, (; name, t95 = fmt_t95(ts), diverged, serr = isempty(serr) ? NaN : sum(serr) / length(serr)))
    @printf("  %-24s %-21s  %d/%d   %.3f\n", name, fmt_t95(ts), diverged, length(rs),
            isempty(serr) ? NaN : sum(serr) / length(serr))
end

println("\n解像度を上げた Cumulant(64² に平均して比べる。試験用 2 本 × 開始 3 時刻。≥ は記録の終わりまで")
println("0.95 を切らなかった組を記録の長さで数えた下限)")
for N in (64, 128, 256, 512)
    ts = [t95(c) for ((sp, tn, nm, k0), c) in baselines if sp == "test" && nm == "resolution $N"]
    @printf("  N = %3d: t(相関 < 0.95) = %s、打ち切り %d/%d\n", N, fmt_t95(ts), count(last, ts), length(ts))
end

println("\n汎化の評価用(開始は時刻 0、1 本ずつ)")
@printf("  %-24s %-12s %-12s %-12s\n", "演算子", "Re = 500", "Re = 2000", "せん断層")
for (name, _) in BASELINES
    cells = map((("gen_re500", "seed021"), ("gen_re2000", "seed022"), ("gen_shear", "thin_shear"))) do (sp, tn)
        r = baselines[(sp, tn, name, 1)]
        t, censored = t95(r.corr)
        (censored ? "≥" : "") * (r.finite ? @sprintf("%.2f", t) : @sprintf("%.2f(発散)", t))
    end
    @printf("  %-24s %-12s %-12s %-12s\n", name, cells...)
end
````

````

ベースライン(64²、試験用 Re = 1000、2 本 × 開始 3 時刻)
  演算子                   t(相関 < 0.95)         発散   スペクトルの差
  BGK                      2.90(2.45〜3.42)       0/6   0.577
  TRT                      0.50(0.38〜0.63)       6/6   NaN
  Regularized              3.00(2.76〜3.17)       0/6   0.835
  RecursiveRegularized     3.08(2.83〜3.36)       0/6   0.866
  CentralMoment            3.06(2.80〜3.36)       0/6   0.909
  Cumulant                 3.04(2.80〜3.33)       0/6   0.918
  Smagorinsky(BGK) C=0.1   3.00(2.76〜3.27)       0/6   0.113
  Smagorinsky(BGK) C=0.05  2.97(2.54〜3.46)       0/6   0.329

解像度を上げた Cumulant(64² に平均して比べる。試験用 2 本 × 開始 3 時刻。≥ は記録の終わりまで
0.95 を切らなかった組を記録の長さで数えた下限)
  N =  64: t(相関 < 0.95) = 3.04(2.80〜3.33)、打ち切り 0/6
  N = 128: t(相関 < 0.95) = 5.37(4.74〜5.75)、打ち切り 0/6
  N = 256: t(相関 < 0.95) = ≥6.04(5.40〜6.85)、打ち切り 1/6
  N = 512: t(相関 < 0.95) = ≥6.01(5.40〜6.69)、打ち切り 1/6

汎化の評価用(開始は時刻 0、1 本ずつ)
  演算子                   Re = 500     Re = 2000    せん断層    
  BGK                      4.34         2.20(発散)   2.76        
  TRT                      0.75(発散)   0.44(発散)   2.70(発散)  
  Regularized              5.12         2.86         3.55        
  RecursiveRegularized     4.84         2.83         3.52        
  CentralMoment            4.74         2.80         3.49        
  Cumulant                 4.74         2.80         3.49        
  Smagorinsky(BGK) C=0.1   4.24         2.86         3.42        
  Smagorinsky(BGK) C=0.05  4.37         2.45         3.05        

````

結果(上の出力)。#56 の比較の基準線になる:

- 64²(`τ - 1/2 = 6e-4`)では、TRT(Λ = 3/16)は6本とも発散する(相関 0.95 を切るのは t ≈ 0.5)。ほかの
  演算子は発散せず、相関 0.95 を切る時刻はどれも t ≈ 2.9〜3.1(Lyapunov 時間の 1.5〜2 倍)で、差は
  開始時刻による揺らぎ(2.5〜3.5)より小さい。軌道の精度では演算子の差はほとんど無い。
- 差が出るのはスペクトル。高い波数で、BGK はエネルギーが溜まり(k = 24 で参照の 6 倍、k = 31 で 12 倍)、
  Regularized 系・CentralMoment・Cumulant は逆に足りない(Cumulant は k = 24 で 0.1 倍、k = 31 で 0.02 倍)。
  Smagorinsky(C = 0.1)が最も参照に近い(log の差の二乗平均 0.11、ほかは 0.6〜0.9)。
- 参照と同じ Cumulant の解像度を上げると、128² で t ≈ 5.4、256² と 512² で t ≥ 6.0 になり、6 程度で頭打ち。
  粗い格子の初期状態(64² のスナップショットを補間したもの)に無い小さな渦の情報が、解像度を上げても
  戻らないため。**64² の閉じ方を学習で改善できる余地は、t ≈ 3.0 から 5〜6 まで**が目安。
- 汎化の評価用では、Re = 500 は長く(4.2〜5.1)、Re = 2000 は短い(2.2〜2.9。BGK は発散)。せん断層は
  2.8〜3.6(TRT は発散)。Regularized がどれでも最も長い。

## 図

パッケージを足さずに SVG を書く(`scripts/24` と同じ方法)。

````julia
figure_path(name) = basename(pwd()) == "notebooks" ? joinpath(mkpath("figures"), name) : joinpath(mktempdir(), name)
````

````
figure_path (generic function with 1 method)
````

折れ線の図。`series` は `(ラベル, x の列, y の列, 色)` の列。`logy` なら y を対数で描く。

````julia
function write_lines_svg(path, series; xlabel, ylabel, logy = false, logx = false, width = 560, height = 320,
                         ylim = nothing, xticks = nothing, yticks = nothing, hline = nothing)
    m, mr = 60, 190
    tx(v) = logx ? log10(v) : v
    ty(v) = logy ? log10(v) : v
    xs = [tx(x) for s in series for x in s[2]]
    floor_y(v) = logy && ylim !== nothing ? max(v, ylim[1]) : v
    series = [(l, x, floor_y.(y), c) for (l, x, y, c) in series]
    ys = [ty(y) for s in series for y in s[3] if isfinite(ty(y))]
    xlo, xhi = extrema(xs)
    ylo, yhi = ylim === nothing ? extrema(ys) : (ty(ylim[1]), ty(ylim[2]))
    X(v) = m + (width - m - mr) * (tx(v) - xlo) / (xhi - xlo)
    Y(v) = height - m - (height - 2m) * (clamp(ty(v), ylo, yhi) - ylo) / (yhi - ylo)
    open(path, "w") do io
        println(io, """<svg xmlns="http://www.w3.org/2000/svg" width="$width" height="$height" viewBox="0 0 $width $height" """,
                """font-family="sans-serif" font-size="12"><rect width="100%" height="100%" fill="#fff"/>""")
        for v in (yticks === nothing ? range(ylo, yhi; length = 5) : ty.(yticks))
            yv = logy ? 10^v : v
            println(io, """<line x1="$m" y1="$(Y(yv))" x2="$(width - mr)" y2="$(Y(yv))" stroke="#eee"/>""")
            label = logy ? @sprintf("1e%d", round(Int, v)) : @sprintf("%.3g", v)
            println(io, """<text x="$(m - 6)" y="$(Y(yv) + 4)" text-anchor="end">$label</text>""")
        end
        for v in (xticks === nothing ? range(xlo, xhi; length = 5) : tx.(xticks))
            xv = logx ? 10^v : v
            println(io, """<text x="$(X(xv))" y="$(height - m + 16)" text-anchor="middle">$(@sprintf("%.3g", xv))</text>""")
        end
        if hline !== nothing
            println(io, """<line x1="$m" y1="$(Y(hline))" x2="$(width - mr)" y2="$(Y(hline))" stroke="#888" stroke-dasharray="4,3"/>""")
        end
        println(io, """<line x1="$m" y1="$(height - m)" x2="$(width - mr)" y2="$(height - m)" stroke="#444"/>""")
        println(io, """<line x1="$m" y1="$m" x2="$m" y2="$(height - m)" stroke="#444"/>""")
        println(io, """<text x="$((width - mr + m) / 2)" y="$(height - 14)" text-anchor="middle">$xlabel</text>""")
        println(io, """<text x="12" y="$(m - 18)">$ylabel</text>""")
        for (k, (label, x, y, color)) in enumerate(series)
            pts = join((@sprintf("%.1f,%.1f", X(x[i]), Y(y[i])) for i in eachindex(x) if isfinite(ty(y[i]))), " ")
            println(io, """<polyline points="$pts" fill="none" stroke="$color" stroke-width="2"/>""")
            println(io, """<text x="$(width - mr + 10)" y="$(m + 18k)" fill="$color">$label</text>""")
        end
        println(io, "</svg>")
    end
    return path
end

const COLORS = ["#1f6fb4", "#d9711c", "#2a9d4b", "#c0392b", "#8e44ad", "#7f8c8d", "#b7950b", "#16a085", "#34495e"]

let
    # 双子の計算の差の伸び
    write_lines_svg(figure_path("36_lyapunov.svg"),
                    [(key[2] == 0 ? "512² ↔ 1024²" : @sprintf("ε = %.0e", key[2]), collect(LYAP_T), lyap_curves[key].δ, COLORS[i])
                     for (i, key) in enumerate([(512, 1e-2), (512, 1e-4), (512, 1e-6), (1024, 0.0)])];
                    xlabel = "t(物理時間)", ylabel = "64² の渦度の相対差", logy = true, ylim = (1e-7, 3),
                    yticks = 10.0 .^ (-7:1:0))
    # 初期層
    names = ["eq", "eq+neq", "eq+neq (ρ=1)", "f平均", "eq+細かい応力", "eq+neq(スペクトル)"]
    write_lines_svg(figure_path("36_initial_layer.svg"),
                    [(n, collect(0:64), initial_layer[n].eu, COLORS[i]) for (i, n) in enumerate(names)];
                    xlabel = "粗い格子のステップ", ylabel = "速度の相対誤差", logy = true, ylim = (1e-5, 1e-1),
                    yticks = 10.0 .^ (-5:-1))
    write_lines_svg(figure_path("36_initial_layer_density.svg"),
                    [(n, collect(0:64), initial_layer[n].eρ, COLORS[i]) for (i, n) in enumerate(names)];
                    xlabel = "粗い格子のステップ", ylabel = "密度の誤差(二乗平均)", logy = true, ylim = (1e-7, 1e-3),
                    yticks = 10.0 .^ (-7:-3))
    # ベースラインの相関(seed 11、時刻 0 から)
    series = [(name, collect((0:length(baselines[("test", "seed011", name, 1)].corr)-1) .* DT_SNAP),
               baselines[("test", "seed011", name, 1)].corr, COLORS[i]) for (i, (name, _)) in enumerate(BASELINES)]
    for (i, N) in enumerate((128, 256))
        c = baselines[("test", "seed011", "resolution $N", 1)]
        push!(series, ("Cumulant $(N)²", collect((0:length(c)-1) .* DT_SNAP), c, i == 1 ? "#000" : "#999"))
    end
    write_lines_svg(figure_path("36_baseline_correlation.svg"), series; xlabel = "t(物理時間)",
                    ylabel = "渦度の相関(64²)", ylim = (0.5, 1.0), hline = 0.95, width = 640)
    # スペクトル(試験用 seed 11、時間平均)
    Eref = baselines[("test", "seed011", "reference", 0)]
    ks = 1:32
    spec_series = [("参照 1024² → 64²", collect(ks), Eref[ks .+ 1], "#000")]
    for (i, name) in enumerate(["BGK", "Cumulant", "Smagorinsky(BGK) C=0.1"])
        r = baselines[("test", "seed011", name, 1)]
        r.finite && push!(spec_series, (name, collect(ks), r.spec[ks .+ 1], COLORS[i]))
    end
    write_lines_svg(figure_path("36_spectrum.svg"), spec_series; xlabel = "波数 k", ylabel = "E(k)",
                    logx = true, logy = true, ylim = (1e-8, 1e-3), yticks = 10.0 .^ (-8:-3), xticks = [1, 2, 4, 8, 16, 32])
    nothing
end
````

双子の計算の、64² に平均した渦度の差(Lyapunov 時間の目安):

![双子の計算](figures/36_lyapunov.svg)

初期層: 粗い格子を粗視化した参照から始めたときの速度と密度の誤差:

![初期層(速度)](figures/36_initial_layer.svg)

![初期層(密度)](figures/36_initial_layer_density.svg)

ベースライン: 試験用 seed 11 の時刻 0 から始めた粗い格子(64²)の渦度の相関。黒と灰色は参照と同じ
Cumulant を 128²、256² で走らせて 64² に平均したもの:

![ベースラインの相関](figures/36_baseline_correlation.svg)

時間平均のエネルギースペクトル(64²):

![スペクトル](figures/36_spectrum.svg)

## 計測

Apple M2(Metal、単精度)で全部を作ったときの所要時間(他の計算と GPU を共用していたので目安)。解析の
部分はキャッシュの書き込み時刻から読んだ値:

| 段 | 所要時間 |
|---|---|
| 助走(512²、物理時間 40) | 約 50 秒 |
| 2節 収束(2048² の Cumulant と、256²〜1024² の 6 演算子、各物理時間 5) | 約 11 分 |
| 3節 双子の計算(512² × 4 本と 1024²、各物理時間 30) | 約 6.5 分 |
| 4節 初期層 | 約 20 秒 |
| 5節 データセット(15 本) | 約 45 分(下の表) |
| 6節 ベースライン | 約 2 分 |
| 合計 | 約 65 分 |

データセットの軌道ごとの生成時間はメタデータの `generation_seconds` に残してある:

````julia
println("\n軌道ごとの生成時間(秒、メタデータの generation_seconds)")
let total = 0.0
    for p in prefixes
        t = get(read_fields(p)[2], "generation_seconds", NaN)
        total += t
        @printf("  %-22s %6.0f\n", relpath(p, DATA_DIR), t)
    end
    @printf("  %-22s %6.0f\n", "合計", total)
end
````

````

軌道ごとの生成時間(秒、メタデータの generation_seconds)
  train/seed001             149
  train/seed002             150
  train/seed003             147
  train/seed004             143
  train/seed005             144
  train/seed006             144
  train/seed007             146
  train/seed008             145
  val/seed009               144
  val/seed010               154
  test/seed011              146
  test/seed012              146
  gen_re500/seed021         150
  gen_re2000/seed022        757
  gen_shear/thin_shear       50
  合計                     2715

````

このセッションで実際に計算した部分(キャッシュから読んだ部分は出ない):

````julia
println("\n所要時間(秒)")
for (name, t) in TIMINGS
    @printf("  %-34s %8.1f\n", name, t)
end
let bytes = sum(filesize(joinpath(root, f)) for (root, _, files) in walkdir(DATA_DIR) for f in files)
    @printf("出力先の大きさ: %.0f MB(キャッシュを含む)\n", bytes / 2^20)
end
````

````

所要時間(秒)
出力先の大きさ: 393 MB(キャッシュを含む)

````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

