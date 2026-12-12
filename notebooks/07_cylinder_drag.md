# 補間bounce-backと抗力: チャネル内の円柱

曲がった壁を、節点の中間に限らず正しい位置に置く補間bounce-back(線形Bouzidi)と、
物体にかかる力(momentum exchange法)を確かめる。

1. 周期領域に置いた円柱: 定常では、円柱にかかる力が流体全体にかかる外力とつり合う
2. チャネル内の円柱(Schäfer & Turek 1996 のベンチマーク 2D-1、Re = 20)の抗力・揚力係数

2D-1 の参照値は C_D = 5.5795、C_L = 0.0106。FEATFLOWのベンチマークのページ
(https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark1_re20.html、
2026-12-12 閲覧、2026-12-13 再確認)に載っている値 5.57953523384、0.010618948146 を丸めたもので、ページは
Nabh (1998) のスペクトル法による計算結果としている。Nabh の報告そのものは見ていない。
Schäfer & Turek (1996) の Table 3 が示す範囲は C_D = 5.57〜5.59、C_L = 0.0104〜0.0110(原典で確認。
出典と照合の状態は `docs/references.md`)。

````julia
using LatticeBoltzmann
using Printf
````

## 周期領域の円柱

円柱を周期領域に置き、外力で流す。力の評価が正しければ、定常での抗力は外力の合計に一致する。

````julia
function periodic_cylinder(N; interpolated, T = Float64, backend = CPU(), u0 = 0.02)
    # 一辺 4D の周期領域の中央(格子に対して半端な位置)に直径 D = N の円柱
    L = 4N
    center = (L / 2 + 0.3, L / 2 + 0.2)
    ν = 0.1
    g = 8ν * u0 / L^2                         # 目安の外力
    shape = Sphere(center, N / 2)
    sim = Simulation(D2Q9(), (L, L); collision = TRT(ν = ν), T, backend, force = (g, 0.0),
                     shape, interpolated)
    step!(sim, round(Int, 3 * L^2 / ν))
    F = wall_force(sim, issolid(sim))
    # 定常なら、抗力は流体全体にかかる外力とつり合う
    nfluid = count(!, issolid(sim))
    return (; Fx = F[1], Fy = F[2], balance = g * nfluid, sim)
end
````

````
periodic_cylinder (generic function with 1 method)
````

## Schäfer-Turek 2D-1

チャネル 2.2 × 0.41、円柱の直径 0.1、中心 (0.2, 0.2)。流入は放物線で平均流速 Ū、
Re = Ū D / ν = 20。係数は C = 2F / (ρ Ū² D)。

````julia
function schaefer_turek(N; interpolated = true, T = Float64, backend = CPU(), umax = 0.06,
                        flowthroughs = 6)
    D = N                                      # 円柱の直径(格子単位)
    N % 10 == 0 || throw(ArgumentError("N は10の倍数にしてください"))
    H = 41 * (N ÷ 10)                          # 流路の幅 4.1 D
    nx, ny = 22N + 1, H + 2
    ū = 2umax / 3
    ν = ū * D / 20
    # 節点 (i, j) の中心が (i - 1, j - 1.5): 流入の節点が x = 0、壁面が y = 0 と y = H
    grid = Grid((nx, ny); origin = (-0.5, -1.0))
    shape = Sphere((2.0N, 2.0N), N / 2)
    wall(i, j) = j == 1 || j == ny
    inflow(i, j) = i == 1 && !wall(i, j) ? (4umax * (j - 1.5) * (H - (j - 1.5)) / H^2, 0.0) : nothing
    outflow(i, j) = i == nx && !wall(i, j) ? 1.0 : nothing
    sim = Simulation(D2Q9(), (nx, ny); collision = TRT(ν = ν), T, backend, grid, shape, interpolated,
                     solid = wall, velocity_bc = inflow, density_bc = outflow)
    body = [i in 1.4N:2.6N+2 && j in 1.4N:2.6N+2 for i in 1:nx, j in 1:ny] .& issolid(sim)
    nsteps = round(Int, flowthroughs * nx / ū)
    history = Float64[]
    for _ in 1:20
        step!(sim, nsteps ÷ 20)
        push!(history, 2 * wall_force(sim, body)[1] / (ū^2 * D))
    end
    F = wall_force(sim, body)
    return (; cd = 2F[1] / (ū^2 * D), cl = 2F[2] / (ū^2 * D), history, ν, sim)
end

function report()
    println("周期領域の円柱: 抗力と外力のつり合い")
    for N in (8, 16), interpolated in (false, true)
        r = periodic_cylinder(N; interpolated)
        @printf("N = %2d  %-9s  Fx = %.6e  外力の合計 = %.6e  比 = %.6f  Fy/Fx = %.2e\n", N,
                interpolated ? "補間" : "halfway", r.Fx, r.balance, r.Fx / r.balance, r.Fy / r.Fx)
    end
    println("\nSchäfer-Turek 2D-1(参照値 C_D = 5.5795、C_L = 0.0106)")
    for N in (10, 20), interpolated in (false, true)
        r = schaefer_turek(N; interpolated)
        @printf("N = %2d  %-9s  C_D = %.4f  C_L = %.4f  (最後の変化 %.1e)\n", N,
                interpolated ? "補間" : "halfway", r.cd, r.cl, abs(r.history[end] - r.history[end-1]))
    end
    # 残る差は圧縮性の誤差で、流速の2乗に比例して減る
    println("\n流入速度を下げる(N = 20、補間)")
    for umax in (0.06, 0.03)
        r = schaefer_turek(20; umax, flowthroughs = 15)
        @printf("umax = %.3f  C_D = %.4f  C_L = %.4f\n", umax, r.cd, r.cl)
    end
end
````

````
report (generic function with 1 method)
````

## 結果の読み方

- 周期領域の円柱では、halfwayの抗力は外力の合計に丸め誤差まで一致する。補間は質量を厳密には
  保たないので 1e-6 程度ずれる。
- 2D-1 の抗力係数は、格子を細かくすると N = 10, 20, 40 で 5.6855, 5.6606, 5.6524
  (umax = 0.06、30回通過ぶん計算した定常値。N = 40 はMetalの単精度)。
- 流入速度を下げると N = 20 で umax = 0.06, 0.03, 0.015 に対し 5.6606, 5.6084, 5.5962。
  隣どうしの差が 0.052、0.012 とほぼ4分の1になるので、流速の2乗に比例する誤差(圧縮性)が
  主な原因とみている。ただし残る差のすべてがそうだと確かめたわけではない。
- 格子と流速の両方を外挿すると 5.58 前後で、参照値 5.5795 に近い。揚力係数は 0.0107〜0.0109。
- ベンチマークの流出はdo-nothing条件で、ここでの密度固定(接線速度ゼロ)とは厳密には違う。

````julia
report()
````

````
周期領域の円柱: 抗力と外力のつり合い
N =  8  halfway    Fx = 1.520312e-02  外力の合計 = 1.520312e-02  比 = 1.000000  Fy/Fx = -9.47e-16
N =  8  補間       Fx = 1.520314e-02  外力の合計 = 1.520312e-02  比 = 1.000001  Fy/Fx = -2.62e-09
N = 16  halfway    Fx = 1.521094e-02  外力の合計 = 1.521094e-02  比 = 1.000000  Fy/Fx = 2.96e-15
N = 16  補間       Fx = 1.521096e-02  外力の合計 = 1.521094e-02  比 = 1.000002  Fy/Fx = 4.38e-09

Schäfer-Turek 2D-1(参照値 C_D = 5.5795、C_L = 0.0106)
N = 10  halfway    C_D = 5.8755  C_L = 0.0126  (最後の変化 1.1e-03)
N = 10  補間       C_D = 5.6827  C_L = 0.0118  (最後の変化 1.4e-03)
N = 20  halfway    C_D = 5.7760  C_L = 0.0105  (最後の変化 1.4e-03)
N = 20  補間       C_D = 5.6569  C_L = 0.0109  (最後の変化 1.4e-03)

流入速度を下げる(N = 20、補間)
umax = 0.060  C_D = 5.6606  C_L = 0.0109
umax = 0.030  C_D = 5.6085  C_L = 0.0108

````

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

