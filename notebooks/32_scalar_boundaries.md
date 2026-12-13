# ScalarField の境界条件: 濃度の固定・流束の指定・流入と流出(issue #102)

`ScalarField` に足した境界条件を、解析解のある問題で確かめる。

- 濃度の固定(`wall_value`): 固体節点と流体節点の中間の壁で anti-bounce-back
  `g_q = -g*_q̄ + 2 w_q φ_w`。
- 流束の指定(`wall_flux`): bounce-back に `2 w_q j / c_s²` を足す。軸に沿った平らな壁なら、
  壁を通る流束はどの格子でもちょうど `j`。
- 流入(`inflow`)と流出(`outflow`): 領域を切り開く。流入は流入節点の半格子外側の面で値を固定
  (anti-bounce-back)、流出は節点自身の同じ向きの分布を写す(勾配ゼロ)。

壁の位置は、固体節点 `i = 1` と流体節点 `i = 2` の中間 `i = 1.5`。流体節点 `i = 2 … N + 1` の
長さは `N`。座標 `x = i - 1.5`。

````julia
using LatticeBoltzmann
using Printf
````

1次元の問題は (N + 2) × 1 の2次元格子(y は周期で、自分自身とつながる)で解く。

````julia
wall1d(N) = (i, j) -> i == 1 || i == N + 2
````

````
wall1d (generic function with 1 method)
````

定常まで進める。`tol` は 1000 ステップでの最大の変化。

````julia
function steady!(field; tol = 1e-13, maxsteps = 2_000_000, update! = nothing)
    φold = scalar(field)
    n = 0
    while n < maxsteps
        for _ in 1:1000
            update! === nothing || update!(field)
            step!(field)
        end
        n += 1000
        φ = scalar(field)
        maximum(abs, φ .- φold) < tol && break
        φold = φ
    end
    return n
end
````

````
steady! (generic function with 1 method)
````

## 1. 2 枚の壁の間の定常拡散(線形分布)

左の壁 φ = 1、右の壁 φ = 0。線形分布は丸め誤差まで再現されるはず。

````julia
function linear_profile(lat, Λ; N = 16)
    field = ScalarField(lat, (N + 2, 1); κ = 0.1, Λ, T = Float64, solid = wall1d(N),
                        wall_value = (i, j) -> i == 1 ? 1.0 : 0.0)
    steady!(field)
    φ = scalar(field)[2:N+1, 1]
    x = (2:N+1) .- 1.5
    return maximum(abs, φ .- (1 .- x ./ N))
end

for lat in (D2Q5(), D2Q9()), Λ in (nothing, 1 / 4)
    @printf("線形分布 %-5s Λ = %-8s 最大誤差 %.2e\n", nameof(typeof(lat)), Λ, linear_profile(lat, Λ))
end
````

````
線形分布 D2Q5  Λ = nothing  最大誤差 3.61e-14
線形分布 D2Q5  Λ = 0.25     最大誤差 2.22e-14
線形分布 D2Q9  Λ = nothing  最大誤差 4.49e-14
線形分布 D2Q9  Λ = 0.25     最大誤差 2.66e-14

````

## 2. 移流つきの 1 次元の定常解(指数分布)

一様な速度 `U` で、壁を通り抜ける流れ(スカラーだけの問題なので、固体節点の速度は使われない)。
`κ φ'' = U φ'`、`φ(0) = 1`、`φ(L) = 0` の解は
`φ = (exp(Pe x / L) - exp(Pe)) / (1 - exp(Pe))`、`Pe = U L / κ`。
`Pe` と `κ` を固定して格子を細かくする(`U = Pe κ / N` は 1/N で小さくなる)。

````julia
function exponential_profile(N; Pe = 4.0, κ = 0.05, Λ = nothing, lat = D2Q5())
    U = Pe * κ / N
    field = ScalarField(lat, (N + 2, 1); κ, Λ, T = Float64, solid = wall1d(N), velocity = (U, 0.0),
                        wall_value = (i, j) -> i == 1 ? 1.0 : 0.0)
    steady!(field)
    φ = scalar(field)[2:N+1, 1]
    x = (2:N+1) .- 1.5
    exact = @. (exp(Pe * x / N) - exp(Pe)) / (1 - exp(Pe))
    return maximum(abs, φ .- exact)
end

for Λ in (nothing, 1 / 4, 3 / 16)
    local errs = [exponential_profile(N; Λ) for N in (8, 16, 32, 64)]
    @printf("指数分布 Λ = %-8s 誤差 %s  次数 %s\n", Λ, join((@sprintf("%.2e", e) for e in errs), " "),
            join((@sprintf("%.2f", log2(errs[k] / errs[k+1])) for k in 1:3), " "))
end
````

````
指数分布 Λ = nothing  誤差 2.19e-02 6.56e-03 1.80e-03 4.73e-04  次数 1.74 1.86 1.93
指数分布 Λ = 0.25     誤差 2.19e-02 6.56e-03 1.80e-03 4.73e-04  次数 1.74 1.86 1.93
指数分布 Λ = 0.1875   誤差 2.19e-02 6.56e-03 1.80e-03 4.73e-04  次数 1.74 1.86 1.93

````

## 3. 一定の流束(Neumann)

左の壁から流束 `j` を入れ、右の壁は φ = 0。定常解は `φ = j (L - x) / κ`(線形なので丸め誤差まで)。

````julia
function constant_flux(lat, Λ; N = 16, j = 1e-3, κ = 0.1)
    field = ScalarField(lat, (N + 2, 1); κ, Λ, T = Float64, solid = wall1d(N),
                        wall_value = (i, jj) -> i == N + 2 ? 0.0 : nothing,
                        wall_flux = (i, jj) -> i == 1 ? j : nothing)
    steady!(field)
    φ = scalar(field)[2:N+1, 1]
    x = (2:N+1) .- 1.5
    fl = boundary_flux(field)
    return maximum(abs, φ .- j .* (N .- x) ./ κ) / (j * N / κ), fl[2, 1], fl[N+1, 1]
end

for lat in (D2Q5(), D2Q9()), Λ in (nothing, 1 / 4)
    err, fin, fout = constant_flux(lat, Λ)
    @printf("一定の流束 %-5s Λ = %-8s 相対誤差 %.2e  左の壁から入る流束 %.6e  右の壁から入る流束 %.6e\n",
            nameof(typeof(lat)), Λ, err, fin, fout)
end
````

````
一定の流束 D2Q5  Λ = nothing  相対誤差 2.85e-13  左の壁から入る流束 1.000000e-03  右の壁から入る流束 -1.000000e-03
一定の流束 D2Q5  Λ = 0.25     相対誤差 2.67e-13  左の壁から入る流束 1.000000e-03  右の壁から入る流束 -1.000000e-03
一定の流束 D2Q9  Λ = nothing  相対誤差 3.03e-13  左の壁から入る流束 1.000000e-03  右の壁から入る流束 -1.000000e-03
一定の流束 D2Q9  Λ = 0.25     相対誤差 2.63e-13  左の壁から入る流束 1.000000e-03  右の壁から入る流束 -1.000000e-03

````

2 次元の格子(D2Q9)では斜めのリンクも壁を通るが、重み `2 w_q / c_s²` の和が 1 なので、壁を通る
流束は `j` になる。

## 4. 定常の生成項: 放物線分布と Λ

一様な生成項 `S` と、両側の壁 φ = 0。解は `φ = S x (L - x) / (2κ)`。
halfway の壁で放物線が厳密になる Λ があるかを確かめる(流体の bounce-back では Poiseuille 流が
Λ = 3/16 で厳密になる)。

````julia
function parabola(Λ; N = 16, κ = 0.1, S = 1e-4, lat = D2Q5())
    field = ScalarField(lat, (N + 2, 1); κ, Λ, T = Float64, solid = wall1d(N),
                        wall_value = (i, j) -> 0.0, source = S)
    steady!(field; tol = 1e-15)
    φ = scalar(field)[2:N+1, 1]
    x = (2:N+1) .- 1.5
    exact = @. S * x * (N - x) / (2κ)
    return maximum(abs, φ .- exact) / maximum(exact)
end

for Λ in (nothing, 1 / 4, 3 / 16, 1 / 6, 1 / 12)
    @printf("放物線 Λ = %-20s 相対誤差 N=8: %.2e  N=16: %.2e\n", Λ, parabola(Λ; N = 8), parabola(Λ; N = 16))
end
````

````
放物線 Λ = nothing              相対誤差 N=8: 8.25e-03  N=16: 2.04e-03
放物線 Λ = 0.25                 相対誤差 N=8: 5.29e-03  N=16: 1.31e-03
放物線 Λ = 0.1875               相対誤差 N=8: 1.74e-14  N=16: 3.83e-14
放物線 Λ = 0.16666666666666666  相対誤差 N=8: 1.76e-03  N=16: 4.36e-04
放物線 Λ = 0.08333333333333333  相対誤差 N=8: 8.82e-03  N=16: 2.18e-03

````

## 5. 流入と流出: 1 次元の指数分布

左端を流入(値 1)にし、右は φ = 0 の壁。流入の値は流入節点の半格子外側 `i = 0.5` で固定される
ので、長さは `N + 1`(流入節点 `i = 1` から壁 `i = N + 1.5` の手前まで)、`x = i - 0.5`。

````julia
function inflow_exponential(N; Pe = 4.0, κ = 0.05, lat = D2Q5())
    L = N + 1
    U = Pe * κ / L
    # 流入節点 i = 1、流体 i = 2 … N + 1、壁 i = N + 2。外側(周期で i = N + 2)は壁なので切れている
    field = ScalarField(lat, (N + 2, 1); κ, T = Float64, solid = (i, j) -> i == N + 2,
                        velocity = (U, 0.0), wall_value = (i, j) -> 0.0,
                        inflow = (i, j) -> i == 1 ? 1.0 : nothing)
    steady!(field)
    φ = scalar(field)[1:N+1, 1]
    x = (1:N+1) .- 0.5
    exact = @. (exp(Pe * x / L) - exp(Pe)) / (1 - exp(Pe))
    return maximum(abs, φ .- exact)
end

errs = [inflow_exponential(N) for N in (8, 16, 32, 64)]
@printf("流入つきの指数分布 誤差 %s  次数 %s\n", join((@sprintf("%.2e", e) for e in errs), " "),
        join((@sprintf("%.2f", log2(errs[k] / errs[k+1])) for k in 1:3), " "))
````

````
流入つきの指数分布 誤差 1.80e-02 5.87e-03 1.70e-03 4.59e-04  次数 1.62 1.79 1.89

````

## 6. 流路の移流拡散: 流入・流出と質量の収支

上下が壁の流路。スカラーは左端の節点を流入(値 1)、右端の節点を流出にする。最初は 0 で、
流入した濃度が流路を満たしていく。速度は 2 通り:

- 自前の速度場(放物線の Poiseuille 流、発散ゼロ)。定常では至るところ φ = 1 のはず。
- 流体の計算と組む: 左端で放物線の速度を与え(`velocity_bc`)、右端で密度を与える(`density_bc`)。

確かめること:
- 1 ステップでの総量の変化が `sum(boundary_flux(field))` に丸め誤差まで一致する(流束は
  ステップの前の分布から求める)。
- 定常で、流入の流束と流出の流束が釣り合う(2 ステップの平均。下の読み方を参照)。

````julia
function channel(; nx = 96, ny = 22, U = 0.05, κ = 0.02, nsteps = 30_000, lat = D2Q5(), coupled = true)
    H = ny - 2
    # 平均流速 U の放物線。壁は j = 1.5 と ny - 0.5
    prof(j) = 6 * U * (j - 1.5) * (ny - 0.5 - j) / H^2
    wall = (i, j) -> j == 1 || j == ny
    sim = Simulation(D2Q9(), (nx, ny); T = Float64, collision = TRT(ν = 0.05), solid = wall,
                     velocity_bc = (i, j) -> i == 1 ? (prof(j), 0.0) : nothing,
                     density_bc = (i, j) -> i == nx ? 1.0 : nothing,
                     velocity = (i, j) -> (prof(j), 0.0))
    bcs = (; inflow = (i, j) -> i == 1 ? 1.0 : nothing, outflow = (i, j) -> i == nx)
    field = coupled ? ScalarField(sim; κ, lattice = lat, bcs...) :
            ScalarField(lat, (nx, ny); κ, T = Float64, solid = wall, velocity = (i, j) -> (prof(j), 0.0), bcs...)
    advance!() = coupled ? (step!(sim); step!(field, sim)) : step!(field)
    fluid = .!issolid(field)
    worst = 0.0
    for n in 1:nsteps
        total = sum(scalar(field)[fluid])
        fl = boundary_flux(field)
        advance!()
        worst = max(worst, abs(sum(scalar(field)[fluid]) - total - sum(fl)))
    end
    # 流束と流量は 2 ステップの平均
    influx = outflux = Qout = 0.0
    for _ in 1:2
        fl = boundary_flux(field)
        influx += sum(fl[1, :]) / 2
        outflux -= sum(fl[nx, :]) / 2
        Qout += (coupled ? sum(velocity(sim)[nx, 2:ny-1, 1]) : sum(prof, 2:ny-1)) / 2
        advance!()
    end
    φ = scalar(field)
    return (; worst, influx, outflux, Qin = sum(prof, 2:ny-1), Qout, φout = φ[nx, ny ÷ 2],
            φerr = maximum(abs, φ[fluid] .- 1), φerrat = Tuple(argmax(abs.(φ .- 1) .* fluid)))
end

for coupled in (false, true), lat in (D2Q5(), D2Q9())
    r = channel(; lat, coupled)
    @printf("流路 %-8s %-5s 収支のずれの最大 %.1e  流入 %.6f  流出 %.6f  流入口の Σu %.6f  出口の Σu %.6f  出口の φ %.5f  max|φ - 1| %.1e(節点 %s)\n",
            coupled ? "流体と組む" : "自前の速度", nameof(typeof(lat)), r.worst, r.influx, r.outflux, r.Qin, r.Qout,
            r.φout, r.φerr, r.φerrat)
end
````

````
流路 自前の速度 D2Q5  収支のずれの最大 1.3e-12  流入 1.001250  流出 1.001250  流入口の Σu 1.001250  出口の Σu 1.001250  出口の φ 1.00000  max|φ - 1| 2.3e-13(節点 (96, 2))
流路 自前の速度 D2Q9  収支のずれの最大 1.1e-12  流入 1.001122  流出 1.001122  流入口の Σu 1.001250  出口の Σu 1.001250  出口の φ 1.00069  max|φ - 1| 1.3e-02(節点 (96, 2))
流路 流体と組む D2Q5  収支のずれの最大 1.4e-12  流入 1.001403  流出 1.001403  流入口の Σu 1.001250  出口の Σu 1.023364  出口の φ 0.97908  max|φ - 1| 2.5e-02(節点 (96, 21))
流路 流体と組む D2Q9  収支のずれの最大 1.3e-12  流入 1.001234  流出 1.001234  流入口の Σu 1.001250  出口の Σu 1.023364  出口の φ 0.97964  max|φ - 1| 3.7e-02(節点 (96, 2))

````

読み方:

- どの場合も、1 ステップでの総量の変化は `sum(boundary_flux(field))` と丸め誤差まで一致する。
- 自前の速度場(発散ゼロ)では、定常で至るところ φ = 1 になり、流入と流出の流束はどちらも
  流量(節点の速度の和)に一致する。
- 流体と組むと、出口の φ が 1 より 2% ほど小さい。流れが弱圧縮で、圧力差(密度差)のぶん速度の
  発散がゼロでない(入口と出口で Σu が 2% 違う)ため。スカラーの式は ∇·(φu) なので、定常では
  φ Σu が保存し、出口の φ は 流入の流束 / 出口の Σu になる。圧力差を小さくする(流速を下げる、
  流路を短くする)と小さくなる。
- 流体の密度を与える出口には、1 ステップごとに符号の変わる小さな振動がある(出口の Σu が
  1 ステップおきに変わる)。そのため流出の流束も 1 ステップおきに変わり、2 ステップの平均を
  取ると流入と釣り合う。

