# 検証: Taylor-Green減衰渦とlid-driven cavity

単相コアの検証を2つ行う。どちらもD2Q9、Float64、CPU。

1. 2次元Taylor-Green減衰渦: 壁の無い周期領域で、解析解に対する速度誤差の収束次数を測る
2. Re = 100、400、1000 のlid-driven cavity: 動く固体壁(moving-wall bounce-back)を使い、
   中心線上の速度分布をGhia, Ghia & Shin (1982) の表と比べる

同じ問題を小さい解像度にしたものが `test/validation.jl` に回帰テストとして入っている。
描画パッケージは入れていないので、結果は表で出す。

````julia
using LatticeBoltzmann
````

## Taylor-Green減衰渦

周期 N の正方領域で、波数を k = 2π/N とすると

```math
\begin{aligned}
u &= -u_0 \cos kx \, \sin ky \; e^{-2\nu k^2 t} \\
v &= \phantom{-}u_0 \sin kx \, \cos ky \; e^{-2\nu k^2 t} \\
p &= -\frac{u_0^2}{4} \left( \cos 2kx + \cos 2ky \right) e^{-4\nu k^2 t}
\end{aligned}
```

は非圧縮Navier-Stokes方程式の厳密解になる。密度は ρ = 1 + 3p で与える。
ひずみ速度は対角成分だけが残り、∂u/∂x = -∂v/∂y = a と書ける。

````julia
function taylor_green(N, u0, ν, i, j, t)
    k = 2π / N
    x, y = i - 1, j - 1
    d = exp(-2ν * k^2 * t)
    u = -u0 * cos(k * x) * sin(k * y) * d
    v = u0 * sin(k * x) * cos(k * y) * d
    ρ = 1 - 3 * u0^2 / 4 * (cos(2k * x) + cos(2k * y)) * d^2
    a = u0 * k * sin(k * x) * sin(k * y) * d
    return (; ρ, u, v, a)
end
````

````
taylor_green (generic function with 1 method)
````

### 初期化

`Simulation` は初期の密度と速度から平衡分布を作り、既定ではさらに初期速度の勾配(中心差分)から
Chapman-Enskog展開の1次の非平衡部分
``f_q^{neq} = -3 \tau w_q \rho \, (c_q c_q - I/3) : \nabla u``
を足す。`nonequilibrium = false` を渡すと平衡分布だけで始まる。両方を比べる。

時刻 t = nsteps での速度の相対L2誤差。

````julia
function taylor_green_error(N; ν, u0, nsteps, collision, nonequilibrium = true)
    init = (i, j) -> taylor_green(N, u0, ν, i, j, 0)
    sim = Simulation(D2Q9(), (N, N); collision, T = Float64,
                     density = (i, j) -> init(i, j).ρ,
                     velocity = (i, j) -> (init(i, j).u, init(i, j).v), nonequilibrium)
    step!(sim, nsteps)
    u = velocity(sim)
    num = den = 0.0
    for j in 1:N, i in 1:N
        s = taylor_green(N, u0, ν, i, j, nsteps)
        num += (u[i, j, 1] - s.u)^2 + (u[i, j, 2] - s.v)^2
        den += s.u^2 + s.v^2
    end
    return sqrt(num / den)
end
````

````
taylor_green_error (generic function with 1 method)
````

### 収束

拡散スケーリングで細かくする: ν を固定し、u0 ∝ 1/N、ステップ数 ∝ N²。
物理時間とReynolds数が一定のまま、Mach数が格子幅に比例して下がるので、
圧縮性の誤差 O(Ma²) も格子幅の2乗で減る。
ステップ数は減衰の時定数 1/(2νk²) = N²/(8π²ν) の約1倍にする。

````julia
fmt(x) = rpad(string(round(x, sigdigits = 4)), 11)

function convergence_table(label; ν, u0N, collision, nonequilibrium, Ns = (16, 32, 64, 128, 256))
    println(label, "  (ν = ", ν, ", u0 = ", u0N, "/N)")
    println("  N     相対L2誤差   前の解像度との比")
    prev = nothing
    for N in Ns
        nsteps = round(Int, N^2 / (8π^2 * ν))
        err = taylor_green_error(N; ν, u0 = u0N / N, nsteps, collision, nonequilibrium)
        println("  ", rpad(N, 6), fmt(err), "  ", prev === nothing ? "-" : round(prev / err, digits = 3))
        prev = err
    end
    println()
end
````

````
convergence_table (generic function with 1 method)
````

まず平衡分布だけで初期化する。

````julia
for (name, op) in (("BGK", BGK(ν = 0.05)), ("TRT Λ=3/16", TRT(ν = 0.05)))
    convergence_table("$name 平衡分布で初期化"; ν = 0.05, u0N = 0.16, collision = op,
                      nonequilibrium = false)
end
````

````
BGK 平衡分布で初期化  (ν = 0.05, u0 = 0.16/N)
  N     相対L2誤差   前の解像度との比
  16    0.02449      -
  32    0.006127     3.998
  64    0.001532     3.999
  128   0.000383     4.0
  256   9.575e-5     4.0

TRT Λ=3/16 平衡分布で初期化  (ν = 0.05, u0 = 0.16/N)
  N     相対L2誤差   前の解像度との比
  16    0.01602      -
  32    0.004012     3.994
  64    0.001002     4.004
  128   0.0002505    3.999
  256   6.262e-5     4.001


````

比はきれいに4になる。初期の非平衡部分の欠落は、拡散スケーリングでは格子幅の2乗の誤差
なので、次数は壊れない。ただし誤差の係数は大きい。

次に、非平衡部分を含めて初期化する(既定)。

````julia
for (name, op) in (("BGK", BGK(ν = 0.05)), ("TRT Λ=3/16", TRT(ν = 0.05)))
    convergence_table("$name 非平衡部分を含めて初期化"; ν = 0.05, u0N = 0.16, collision = op,
                      nonequilibrium = true)
end
````

````
BGK 非平衡部分を含めて初期化  (ν = 0.05, u0 = 0.16/N)
  N     相対L2誤差   前の解像度との比
  16    0.001959     -
  32    0.000336     5.831
  64    7.449e-5     4.51
  128   1.834e-5     4.062
  256   4.408e-6     4.16

TRT Λ=3/16 非平衡部分を含めて初期化  (ν = 0.05, u0 = 0.16/N)
  N     相対L2誤差   前の解像度との比
  16    0.006535     -
  32    0.001784     3.663
  64    0.0004569    3.905
  128   0.0001148    3.978
  256   2.873e-5     3.998


````

次数は2のまま、誤差がBGKで約20分の1、TRTで約半分になる。

誤差が小さくなると、残った音波の成分(初期の密度場に含まれる O(Ma²) の不整合が励起する)が
見えてくる。音波は時間的に振動するので、Mach数が高いと比が4のまわりで揺れる。

````julia
convergence_table("BGK 非平衡部分を含めて初期化、Mach数4倍"; ν = 0.05, u0N = 0.64,
                  collision = BGK(ν = 0.05), nonequilibrium = true, Ns = (16, 32, 64, 128))
````

````
BGK 非平衡部分を含めて初期化、Mach数4倍  (ν = 0.05, u0 = 0.64/N)
  N     相対L2誤差   前の解像度との比
  16    0.001825     -
  32    0.0003009    6.066
  64    6.659e-5     4.519
  128   2.118e-5     3.144


````

また、衝突演算子と ν の組み合わせによっては格子幅の2乗の誤差の係数がほぼ打ち消し合い、
比が4から外れる(誤差そのものは小さい)。収束次数を回帰テストにするときは、
そういう組み合わせを避ける必要がある。

````julia
convergence_table("TRT Λ=3/16 非平衡部分を含めて初期化、ν = 0.1"; ν = 0.1, u0N = 0.16,
                  collision = TRT(ν = 0.1), nonequilibrium = true, Ns = (16, 32, 64, 128))
````

````
TRT Λ=3/16 非平衡部分を含めて初期化、ν = 0.1  (ν = 0.1, u0 = 0.16/N)
  N     相対L2誤差   前の解像度との比
  16    0.000401     -
  32    0.0001306    3.07
  64    3.884e-5     3.362
  128   8.673e-6     4.479


````

## Lid-driven cavity (Re = 100、400、1000)

一辺が流体節点 N 個の正方領域を固体節点で囲み、上辺の固体節点に壁の速度 (U, 0) を与える。
壁は固体節点と流体節点の中間にあるので、cavityの一辺は N、流体節点 i の座標は
x = (i - 3/2) / N になる。Re = U N / ν。

````julia
function cavity(N; Re = 100, U = 0.05, collision = TRT(ν = U * N / Re))
    n = N + 2
    wall = (i, j) -> i == 1 || i == n || j == 1 || j == n
    lid = (i, j) -> j == n ? (U, 0) : (0, 0)
    return Simulation(D2Q9(), (n, n); collision, T = Float64, solid = wall, wall_velocity = lid)
end
````

````
cavity (generic function with 1 method)
````

### 参照値

Ghia, Ghia & Shin (1982), J. Comput. Phys. 48, 387-411 の Table I(鉛直中心線上の u)と
Table II(水平中心線上の v)の Re = 100、400、1000 の列。129×129格子の解で、速度はlidの速度で
無次元化してある。原論文の表そのものは見ていない。数値は次の転載が一致することを確かめて使う
(Table I は2つ、Table II は3つ。2026-12-13 照合。転載どうしが独立かどうかは確かめていない。
出典と照合の状態は `docs/references.md`)。壁上の点は除いてある。

- ivan-pi の gist(Table I: <https://gist.github.com/ivan-pi/3e9326d18a366ffe6a8e5bfda6353219>、
  Table II: <https://gist.github.com/ivan-pi/caa6c6737d36a9140fbcf2ea59c78b3c>)
- OpenCMISS の例題に添付の表(Table I。`OpenCMISS/examples` の `FluidMechanics/NavierStokes/LidDrivenCavity/doc/ghia.txt`)
- musubi(APES)の参照データ(Table II。`apes-suite/musubi-source` の
  `examples/fluid_incompressible/benchmark/LidDrivenCavity/LDC_Simple/referenceDatas/velocityY_GeometryCenter.txt`)
- `roomate/Lattice-Boltzmann-Method` の `csv/Ghia82data_uy.csv`(Table II)

次の2点は比較から外す。Table II の Re = 400、x = 0.9063 の値(-0.23827)は gist に「おそらく誤り」と
注記があり、前後の点と比べても不自然。Re = 1000、x = 0.9063 の値は転載によって -0.51500 と -0.51550 に
分かれていて、どちらが原典どおりか確かめられない。

````julia
const GHIA_Y = [0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5000,
                0.4531, 0.2813, 0.1719, 0.1016, 0.0703, 0.0625, 0.0547]
const GHIA_X = [0.9688, 0.9609, 0.9531, 0.9453, 0.9063, 0.8594, 0.8047, 0.5000,
                0.2344, 0.2266, 0.1563, 0.0938, 0.0781, 0.0703, 0.0625]
const GHIA_U = Dict(
    100 => [0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332, -0.13641, -0.20581,
            -0.21090, -0.15662, -0.10150, -0.06434, -0.04775, -0.04192, -0.03717],
    400 => [0.75837, 0.68439, 0.61756, 0.55892, 0.29093, 0.16256, 0.02135, -0.11477,
            -0.17119, -0.32726, -0.24299, -0.14612, -0.10338, -0.09266, -0.08186],
    1000 => [0.65928, 0.57492, 0.51117, 0.46604, 0.33304, 0.18719, 0.05702, -0.06080,
             -0.10648, -0.27805, -0.38289, -0.29730, -0.22220, -0.20196, -0.18109])
# 比較から外す点は NaN にしておく
const GHIA_V = Dict(
    100 => [-0.05906, -0.07391, -0.08864, -0.10313, -0.16914, -0.22445, -0.24533, 0.05454,
            0.17527, 0.17507, 0.16077, 0.12317, 0.10890, 0.10091, 0.09233],
    400 => [-0.12146, -0.15663, -0.19254, -0.22847, NaN, -0.44993, -0.38598, 0.05186,
            0.30174, 0.30203, 0.28124, 0.22965, 0.20920, 0.19713, 0.18360],
    1000 => [-0.21388, -0.27669, -0.33714, -0.39188, NaN, -0.42665, -0.31966, 0.02526,
             0.32235, 0.33075, 0.37095, 0.32627, 0.30353, 0.29012, 0.27485])
````

````
Dict{Int64, Vector{Float64}} with 3 entries:
  1000 => [-0.21388, -0.27669, -0.33714, -0.39188, NaN, -0.42665, -0.31966, 0.02526, 0.32235, 0.33075, 0.37095, 0.32627, 0.30353, 0.29012, 0.27485]
  100 => [-0.05906, -0.07391, -0.08864, -0.10313, -0.16914, -0.22445, -0.24533, 0.05454, 0.17527, 0.17507, 0.16077, 0.12317, 0.1089, 0.10091, 0.09233]
  400 => [-0.12146, -0.15663, -0.19254, -0.22847, NaN, -0.44993, -0.38598, 0.05186, 0.30174, 0.30203, 0.28124, 0.22965, 0.2092, 0.19713, 0.1836]
````

### 中心線上の分布

N が偶数だと中心線は節点の間に来るので、両隣の列(行)を平均する。
参照値の座標へは、壁上の値を両端に足して線形補間する。

````julia
function interpolate_profile(values, lo, hi, s)
    N = length(values)
    xs = [0.0; ((1:N) .- 0.5) ./ N; 1.0]
    vs = [lo; values; hi]
    k = clamp(searchsortedlast(xs, s), 1, N + 1)
    θ = (s - xs[k]) / (xs[k+1] - xs[k])
    return (1 - θ) * vs[k] + θ * vs[k+1]
end

function cavity_centerlines(sim, U)
    vel = velocity(sim)
    N = size(sim)[1] - 2
    fluid = 2:N+1
    mid = isodd(N) ? [(N + 3) ÷ 2] : [N ÷ 2 + 1, N ÷ 2 + 2]
    u = [sum(vel[i, j, 1] for i in mid) / length(mid) for j in fluid] ./ U
    v = [sum(vel[i, j, 2] for j in mid) / length(mid) for i in fluid] ./ U
    return (; u = y -> interpolate_profile(u, 0.0, 1.0, y), v = x -> interpolate_profile(v, 0.0, 0.0, x))
end
````

````
cavity_centerlines (generic function with 1 method)
````

NaN(比較から外した点)を飛ばした最大の差。

````julia
maxdiff(a, b) = maximum(abs(x - y) for (x, y) in zip(a, b) if isfinite(y))
````

````
maxdiff (generic function with 1 method)
````

### 定常解と比較

対流時間 N/U の20倍ごとに中心線の分布を取り、変化が 1e-7 を下回るまで進める。
途中で中心線のサンプルに有限でない値が出たら打ち切る。

````julia
function run_cavity(N; Re = 100, U = 0.05, tol = 1e-7, maxchunks = 40)
    sim = cavity(N; Re, U)
    chunk = round(Int, 20N / U)
    sample(sim) = (l = cavity_centerlines(sim, U); [l.u.(GHIA_Y); l.v.(GHIA_X)])
    prev = sample(sim)
    converged = false
    for _ in 1:maxchunks
        step!(sim, chunk)
        cur = sample(sim)
        all(isfinite, cur) || break
        change = maximum(abs, cur .- prev)
        prev = cur
        converged = change < tol
        converged && break
    end
    return (; sim, converged)
end

function compare_cavity(N; Re = 100, U = 0.05, verbose = false)
    sim, converged = run_cavity(N; Re, U)
    line = cavity_centerlines(sim, U)
    u, v = line.u.(GHIA_Y), line.v.(GHIA_X)
    uref, vref = GHIA_U[Re], GHIA_V[Re]
    println("Re = ", Re, ", N = ", N, ", U = ", U, ", Ma = ", round(U * sqrt(3), digits = 3), ", ",
            sim.nsteps, " ステップ", converged ? "" : "(未収束)", "  max|u|/U = ",
            round(maximum(abs, velocity(sim)) / U, digits = 4))
    if verbose
        println("  鉛直中心線 x = 0.5 上の u/U")
        println("  y        LBM        Ghia       差")
        for (y, a, b) in zip(GHIA_Y, u, uref)
            println("  ", rpad(y, 9), rpad(round(a, digits = 5), 11), rpad(b, 11), round(a - b, digits = 5))
        end
        println("  水平中心線 y = 0.5 上の v/U")
        println("  x        LBM        Ghia       差")
        for (x, a, b) in zip(GHIA_X, v, vref)
            println("  ", rpad(x, 9), rpad(round(a, digits = 5), 11), rpad(b, 11), round(a - b, digits = 5))
        end
    end
    eu, ev = maxdiff(u, uref), maxdiff(v, vref)
    println("  最大の差: u/U ", round(eu, sigdigits = 3), ", v/U ", round(ev, sigdigits = 3), "\n")
    return (; Re, N, U, eu, ev, nsteps = sim.nsteps, converged)
end
````

````
compare_cavity (generic function with 1 method)
````

### lid の速度 U = 0.1 での長時間の安定

以前の実装では、U = 0.1(Ma = 0.17)、N = 32、Re = 100 の計算が約 11 万ステップで発散していた
(issue #83)。原因は動く壁の bounce-back の補正に節点の密度を使っていたことで、1ステップごとに符号の
変わる縞状のモードが成長していた。補正を基準の密度 1 で行うように直した
(`scripts/25_cavity_instability.jl`)。同じ計算を 12 万ステップ余り進めて確かめる
(`max|u|/U` は lid の節点を含む全節点での速度の成分の絶対値の最大)。以下の比較は U = 0.05 で行う。

````julia
let sim = cavity(32; U = 0.1)
    for k in 1:20
        step!(sim, 6400)
        if !all(isfinite, velocity(sim))
            println("U = 0.1、N = 32: ", sim.nsteps, " ステップまでに発散")
            break
        end
        k % 4 == 0 && println("U = 0.1、N = 32: ", sim.nsteps, " ステップ  max|u|/U = ",
                              round(maximum(abs, velocity(sim)) / 0.1, digits = 4))
    end
end
````

````
U = 0.1、N = 32: 25600 ステップ  max|u|/U = 1.0
U = 0.1、N = 32: 51200 ステップ  max|u|/U = 1.0
U = 0.1、N = 32: 76800 ステップ  max|u|/U = 1.0
U = 0.1、N = 32: 102400 ステップ  max|u|/U = 1.0
U = 0.1、N = 32: 128000 ステップ  max|u|/U = 1.0

````

### Re = 100

点ごとの値は N = 128 だけ表示する。

````julia
results = [compare_cavity(N; verbose = N == 128) for N in (32, 64, 128)]
nothing   # 表示は上の出力だけにする
````

````
Re = 100, N = 32, U = 0.05, Ma = 0.087, 38400 ステップ  max|u|/U = 1.0
  最大の差: u/U 0.0111, v/U 0.00833

Re = 100, N = 64, U = 0.05, Ma = 0.087, 76800 ステップ  max|u|/U = 1.0
  最大の差: u/U 0.00495, v/U 0.00413

Re = 100, N = 128, U = 0.05, Ma = 0.087, 153600 ステップ  max|u|/U = 1.0
  鉛直中心線 x = 0.5 上の u/U
  y        LBM        Ghia       差
  0.9766   0.844      0.84123    0.00277
  0.9688   0.79227    0.78871    0.00356
  0.9609   0.74086    0.73722    0.00364
  0.9531   0.69146    0.68717    0.00429
  0.8516   0.23663    0.23151    0.00512
  0.7344   0.00457    0.00332    0.00125
  0.6172   -0.13689   -0.13641   -0.00048
  0.5      -0.20606   -0.20581   -0.00025
  0.4531   -0.21077   -0.2109    0.00013
  0.2813   -0.15553   -0.15662   0.00109
  0.1719   -0.10053   -0.1015    0.00097
  0.1016   -0.06372   -0.06434   0.00062
  0.0703   -0.04611   -0.04775   0.00164
  0.0625   -0.04152   -0.04192   0.0004
  0.0547   -0.03682   -0.03717   0.00035
  水平中心線 y = 0.5 上の v/U
  x        LBM        Ghia       差
  0.9688   -0.06179   -0.05906   -0.00273
  0.9609   -0.07742   -0.07391   -0.00351
  0.9531   -0.09268   -0.08864   -0.00404
  0.9453   -0.10766   -0.10313   -0.00453
  0.9063   -0.1753    -0.16914   -0.00616
  0.8594   -0.23092   -0.22445   -0.00647
  0.8047   -0.25017   -0.24533   -0.00484
  0.5      0.05718    0.05454    0.00264
  0.2344   0.17703    0.17527    0.00176
  0.2266   0.17681    0.17507    0.00174
  0.1563   0.16229    0.16077    0.00152
  0.0938   0.1243     0.12317    0.00113
  0.0781   0.10982    0.1089     0.00092
  0.0703   0.10177    0.10091    0.00086
  0.0625   0.09312    0.09233    0.00079
  最大の差: u/U 0.00512, v/U 0.00647


````

### Re = 400、1000

````julia
append!(results, [compare_cavity(N; Re) for Re in (400, 1000) for N in (64, 128)])

println("まとめ(Ghiaとの最大の差、lidの速度で無次元化、U = 0.05)")
println("  Re     N     u/U        v/U        ステップ")
for r in results
    println("  ", rpad(r.Re, 7), rpad(r.N, 6), fmt(r.eu), fmt(r.ev), r.nsteps, r.converged ? "" : "(未収束)")
end
````

````
Re = 400, N = 64, U = 0.05, Ma = 0.087, 128000 ステップ  max|u|/U = 1.0
  最大の差: u/U 0.0202, v/U 0.023

Re = 400, N = 128, U = 0.05, Ma = 0.087, 256000 ステップ  max|u|/U = 1.0
  最大の差: u/U 0.00832, v/U 0.00775

Re = 1000, N = 64, U = 0.05, Ma = 0.087, 256000 ステップ  max|u|/U = 1.0
  最大の差: u/U 0.0405, v/U 0.038

Re = 1000, N = 128, U = 0.05, Ma = 0.087, 512000 ステップ  max|u|/U = 1.0
  最大の差: u/U 0.0143, v/U 0.0107

まとめ(Ghiaとの最大の差、lidの速度で無次元化、U = 0.05)
  Re     N     u/U        v/U        ステップ
  100    32    0.01111    0.008331   38400
  100    64    0.004952   0.004134   76800
  100    128   0.005118   0.006472   153600
  400    64    0.02022    0.02302    128000
  400    128   0.008317   0.007753   256000
  1000   64    0.04051    0.03802    256000
  1000   128   0.01427    0.01067    512000

````

## 結果の読み方

- Re = 100 では、最大の差が N = 64 で lid の速度の 0.4〜0.5%、N = 128 で 0.5〜0.6% で、N = 64 から 128 に
  細かくしても減らなかった。参照値(129×129格子の2次精度の解)の側の誤差が見えている可能性があるが、
  ここでは確かめていない。確かめるには、より高精度の参照解との比較が要る。N = 32 では u で 1.1%。
- Re = 400、1000 では、N = 64 で 2〜4%、N = 128 で 0.8〜1.4% と、格子を細かくすると差が減る。
- **長時間の安定**: 以前の実装では U = 0.1 の N = 32 が約 11 万ステップで発散し、U = 0.05 でも N = 32
  (Re = 100)が収束せずに増え続け、Re = 400、N = 64 が判定の閾値を下回らなかった(issue #83)。動く壁の
  補正を基準の密度で行うように直した後は、どれも定常に収束する。この修正で、修正前にも収束していた行の
  値は lid の速度の最大 0.08% 変わった(修正前の出力との比較。Re = 100、N = 64 で u 0.00484 → 0.00495、
  v 0.00405 → 0.00413)。修正前に収束していなかった N = 32 の Re = 100 は u 0.80 → 0.011 になった。仕組みと、条件を振った比較は `notebooks/25_cavity_instability.md`。
  回帰テスト(`test/validation.jl`)は、N = 16、U = 0.1 を 10 万ステップ進めて定常に収束することを確かめる。

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

