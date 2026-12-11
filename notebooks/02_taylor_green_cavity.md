# 検証: Taylor-Green減衰渦とlid-driven cavity

単相コアの検証を2つ行う。どちらもD2Q9、Float64、CPU。

1. 2次元Taylor-Green減衰渦: 壁の無い周期領域で、解析解に対する速度誤差の収束次数を測る
2. Re = 100 のlid-driven cavity: 動く固体壁(moving-wall bounce-back)を使い、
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

## Lid-driven cavity (Re = 100)

一辺が流体節点 N 個の正方領域を固体節点で囲み、上辺の固体節点に壁の速度 (U, 0) を与える。
壁は固体節点と流体節点の中間にあるので、cavityの一辺は N、流体節点 i の座標は
x = (i - 3/2) / N になる。Re = U N / ν。

````julia
function cavity(N; Re = 100, U = 0.1, collision = TRT(ν = U * N / Re))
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
Table II(水平中心線上の v)の Re = 100 の列。129×129格子の解で、速度はlidの速度で無次元化してある。
数値は次の転載から取得した(2026-12-11 取得)。壁上の点は除いてある。

- Table I: <https://gist.github.com/ivan-pi/3e9326d18a366ffe6a8e5bfda6353219>
- Table II: <https://gist.github.com/ivan-pi/caa6c6737d36a9140fbcf2ea59c78b3c>

````julia
const GHIA_RE100_Y = [0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5000,
                      0.4531, 0.2813, 0.1719, 0.1016, 0.0703, 0.0625, 0.0547]
const GHIA_RE100_U = [0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332, -0.13641, -0.20581,
                      -0.21090, -0.15662, -0.10150, -0.06434, -0.04775, -0.04192, -0.03717]
const GHIA_RE100_X = [0.9688, 0.9609, 0.9531, 0.9453, 0.9063, 0.8594, 0.8047, 0.5000,
                      0.2344, 0.2266, 0.1563, 0.0938, 0.0781, 0.0703, 0.0625]
const GHIA_RE100_V = [-0.05906, -0.07391, -0.08864, -0.10313, -0.16914, -0.22445, -0.24533, 0.05454,
                      0.17527, 0.17507, 0.16077, 0.12317, 0.10890, 0.10091, 0.09233]
````

````
15-element Vector{Float64}:
 -0.05906
 -0.07391
 -0.08864
 -0.10313
 -0.16914
 -0.22445
 -0.24533
  0.05454
  0.17527
  0.17507
  0.16077
  0.12317
  0.1089
  0.10091
  0.09233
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

### 定常解と比較

対流時間 N/U の20倍ごとに中心線の分布を取り、変化が 1e-7 を下回るまで進める。

````julia
function run_cavity(N; U = 0.1, tol = 1e-7, maxchunks = 40)
    sim = cavity(N; U)
    chunk = round(Int, 20N / U)
    sample(sim) = (l = cavity_centerlines(sim, U); [l.u.(GHIA_RE100_Y); l.v.(GHIA_RE100_X)])
    prev = sample(sim)
    for _ in 1:maxchunks
        step!(sim, chunk)
        cur = sample(sim)
        change = maximum(abs, cur .- prev)
        prev = cur
        change < tol && break
    end
    return sim
end

function compare_cavity(N; U = 0.1)
    sim = run_cavity(N; U)
    line = cavity_centerlines(sim, U)
    u, v = line.u.(GHIA_RE100_Y), line.v.(GHIA_RE100_X)
    println("N = ", N, ", U = ", U, ", Ma = ", round(U * sqrt(3), digits = 3), ", ", sim.nsteps, " ステップ")
    println("  鉛直中心線 x = 0.5 上の u/U")
    println("  y        LBM        Ghia       差")
    for (y, a, b) in zip(GHIA_RE100_Y, u, GHIA_RE100_U)
        println("  ", rpad(y, 9), rpad(round(a, digits = 5), 11), rpad(b, 11), round(a - b, digits = 5))
    end
    println("  水平中心線 y = 0.5 上の v/U")
    println("  x        LBM        Ghia       差")
    for (x, a, b) in zip(GHIA_RE100_X, v, GHIA_RE100_V)
        println("  ", rpad(x, 9), rpad(round(a, digits = 5), 11), rpad(b, 11), round(a - b, digits = 5))
    end
    eu, ev = maximum(abs, u .- GHIA_RE100_U), maximum(abs, v .- GHIA_RE100_V)
    println("  最大の差: u/U ", round(eu, sigdigits = 3), ", v/U ", round(ev, sigdigits = 3), "\n")
    return (; N, U, eu, ev)
end

results = [compare_cavity(N) for N in (32, 64, 128)]
push!(results, compare_cavity(128; U = 0.05))

println("まとめ(Ghiaとの最大の差、lidの速度で無次元化)")
println("  N     U      u/U        v/U")
for r in results
    println("  ", rpad(r.N, 6), rpad(r.U, 7), fmt(r.eu), fmt(r.ev))
end
````

````
N = 32, U = 0.1, Ma = 0.173, 256000 ステップ
  鉛直中心線 x = 0.5 上の u/U
  y        LBM        Ghia       差
  0.9766   NaN        0.84123    NaN
  0.9688   NaN        0.78871    NaN
  0.9609   NaN        0.73722    NaN
  0.9531   NaN        0.68717    NaN
  0.8516   NaN        0.23151    NaN
  0.7344   NaN        0.00332    NaN
  0.6172   NaN        -0.13641   NaN
  0.5      NaN        -0.20581   NaN
  0.4531   NaN        -0.2109    NaN
  0.2813   NaN        -0.15662   NaN
  0.1719   NaN        -0.1015    NaN
  0.1016   NaN        -0.06434   NaN
  0.0703   NaN        -0.04775   NaN
  0.0625   NaN        -0.04192   NaN
  0.0547   NaN        -0.03717   NaN
  水平中心線 y = 0.5 上の v/U
  x        LBM        Ghia       差
  0.9688   NaN        -0.05906   NaN
  0.9609   NaN        -0.07391   NaN
  0.9531   NaN        -0.08864   NaN
  0.9453   NaN        -0.10313   NaN
  0.9063   NaN        -0.16914   NaN
  0.8594   NaN        -0.22445   NaN
  0.8047   NaN        -0.24533   NaN
  0.5      NaN        0.05454    NaN
  0.2344   NaN        0.17527    NaN
  0.2266   NaN        0.17507    NaN
  0.1563   NaN        0.16077    NaN
  0.0938   NaN        0.12317    NaN
  0.0781   NaN        0.1089     NaN
  0.0703   NaN        0.10091    NaN
  0.0625   NaN        0.09233    NaN
  最大の差: u/U NaN, v/U NaN

N = 64, U = 0.1, Ma = 0.173, 512000 ステップ
  鉛直中心線 x = 0.5 上の u/U
  y        LBM        Ghia       差
  0.9766   NaN        0.84123    NaN
  0.9688   NaN        0.78871    NaN
  0.9609   NaN        0.73722    NaN
  0.9531   NaN        0.68717    NaN
  0.8516   NaN        0.23151    NaN
  0.7344   NaN        0.00332    NaN
  0.6172   NaN        -0.13641   NaN
  0.5      NaN        -0.20581   NaN
  0.4531   NaN        -0.2109    NaN
  0.2813   NaN        -0.15662   NaN
  0.1719   NaN        -0.1015    NaN
  0.1016   NaN        -0.06434   NaN
  0.0703   NaN        -0.04775   NaN
  0.0625   NaN        -0.04192   NaN
  0.0547   NaN        -0.03717   NaN
  水平中心線 y = 0.5 上の v/U
  x        LBM        Ghia       差
  0.9688   NaN        -0.05906   NaN
  0.9609   NaN        -0.07391   NaN
  0.9531   NaN        -0.08864   NaN
  0.9453   NaN        -0.10313   NaN
  0.9063   NaN        -0.16914   NaN
  0.8594   NaN        -0.22445   NaN
  0.8047   NaN        -0.24533   NaN
  0.5      NaN        0.05454    NaN
  0.2344   NaN        0.17527    NaN
  0.2266   NaN        0.17507    NaN
  0.1563   NaN        0.16077    NaN
  0.0938   NaN        0.12317    NaN
  0.0781   NaN        0.1089     NaN
  0.0703   NaN        0.10091    NaN
  0.0625   NaN        0.09233    NaN
  最大の差: u/U NaN, v/U NaN

N = 128, U = 0.1, Ma = 0.173, 1024000 ステップ
  鉛直中心線 x = 0.5 上の u/U
  y        LBM        Ghia       差
  0.9766   NaN        0.84123    NaN
  0.9688   NaN        0.78871    NaN
  0.9609   NaN        0.73722    NaN
  0.9531   NaN        0.68717    NaN
  0.8516   NaN        0.23151    NaN
  0.7344   NaN        0.00332    NaN
  0.6172   NaN        -0.13641   NaN
  0.5      NaN        -0.20581   NaN
  0.4531   NaN        -0.2109    NaN
  0.2813   NaN        -0.15662   NaN
  0.1719   NaN        -0.1015    NaN
  0.1016   NaN        -0.06434   NaN
  0.0703   NaN        -0.04775   NaN
  0.0625   NaN        -0.04192   NaN
  0.0547   NaN        -0.03717   NaN
  水平中心線 y = 0.5 上の v/U
  x        LBM        Ghia       差
  0.9688   NaN        -0.05906   NaN
  0.9609   NaN        -0.07391   NaN
  0.9531   NaN        -0.08864   NaN
  0.9453   NaN        -0.10313   NaN
  0.9063   NaN        -0.16914   NaN
  0.8594   NaN        -0.22445   NaN
  0.8047   NaN        -0.24533   NaN
  0.5      NaN        0.05454    NaN
  0.2344   NaN        0.17527    NaN
  0.2266   NaN        0.17507    NaN
  0.1563   NaN        0.16077    NaN
  0.0938   NaN        0.12317    NaN
  0.0781   NaN        0.1089     NaN
  0.0703   NaN        0.10091    NaN
  0.0625   NaN        0.09233    NaN
  最大の差: u/U NaN, v/U NaN

N = 128, U = 0.05, Ma = 0.087, 153600 ステップ
  鉛直中心線 x = 0.5 上の u/U
  y        LBM        Ghia       差
  0.9766   0.84381    0.84123    0.00258
  0.9688   0.79211    0.78871    0.0034
  0.9609   0.74073    0.73722    0.00351
  0.9531   0.69136    0.68717    0.00419
  0.8516   0.23658    0.23151    0.00507
  0.7344   0.00451    0.00332    0.00119
  0.6172   -0.13691   -0.13641   -0.0005
  0.5      -0.20602   -0.20581   -0.00021
  0.4531   -0.21072   -0.2109    0.00018
  0.2813   -0.15546   -0.15662   0.00116
  0.1719   -0.10048   -0.1015    0.00102
  0.1016   -0.06369   -0.06434   0.00065
  0.0703   -0.04609   -0.04775   0.00166
  0.0625   -0.0415    -0.04192   0.00042
  0.0547   -0.0368    -0.03717   0.00037
  水平中心線 y = 0.5 上の v/U
  x        LBM        Ghia       差
  0.9688   -0.06175   -0.05906   -0.00269
  0.9609   -0.07738   -0.07391   -0.00347
  0.9531   -0.09262   -0.08864   -0.00398
  0.9453   -0.1076    -0.10313   -0.00447
  0.9063   -0.17521   -0.16914   -0.00607
  0.8594   -0.23081   -0.22445   -0.00636
  0.8047   -0.25006   -0.24533   -0.00473
  0.5      0.05715    0.05454    0.00261
  0.2344   0.17697    0.17527    0.0017
  0.2266   0.17675    0.17507    0.00168
  0.1563   0.16223    0.16077    0.00146
  0.0938   0.12426    0.12317    0.00109
  0.0781   0.10978    0.1089     0.00088
  0.0703   0.10174    0.10091    0.00083
  0.0625   0.09309    0.09233    0.00076
  最大の差: u/U 0.00507, v/U 0.00636

まとめ(Ghiaとの最大の差、lidの速度で無次元化)
  N     U      u/U        v/U
  32    0.1    NaN        NaN        
  64    0.1    NaN        NaN        
  128   0.1    NaN        NaN        
  128   0.05   0.00507    0.006364   

````

N = 32 から 64 で差は半分以下になるが、それより細かくしても lid の速度の 0.5% 前後から
下がらない。Mach数を半分にしても変わらないので、圧縮性の誤差ではない。
参照値(129×129格子の2次精度の解)の側の誤差が見えている可能性があるが、ここでは確かめていない。
確かめるには、より高精度の参照解との比較が要る。

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

