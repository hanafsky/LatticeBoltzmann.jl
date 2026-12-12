# conservative Allen-Cahn phase field: 界面の輸送

気液二相流(issue #39)の前半。秩序変数 `φ`(0 と 1 が2つの相)を、与えられた速度場で運ぶ:

    ∂φ/∂t + ∇·(φ u) = ∇·[ M (∇φ - (4/W) φ(1 - φ) n) ],   n = ∇φ / |∇φ|

`M` は移動度、`W` は界面幅。右辺の第2項(界面を鋭くする流束)が拡散と釣り合い、界面を
tanh 形 `φ = (1 + tanh(2d/W)) / 2` に保つ。LBM では、移流拡散(`ScalarField`)の平衡分布の
1次のモーメントにこの流束を足すだけでよい(Geier, Fakhari & Lee 2015; Fakhari ら 2017):

    g_q^eq = w_q [ φ + c_q·(φ u + M (4/W) φ(1 - φ) n) / c_s² ],   M = c_s² (τ - 1/2)

法線 `n` は `φ` の差分 `∇φ ≈ (1/c_s²) Σ w_q c_q φ(x + c_q)` から求める。

ここでは `PhaseField` の精度を確かめ、`W` と `M` の選び方を決める。流体への反作用
(表面張力、密度差)はまだ無い。

````julia
using LatticeBoltzmann
using LatticeBoltzmann: KA
using Printf
````

## 道具

誤差は、初期の形(または解析的な形)`φ₀` との差で測る。
- `L2`: `sqrt(Σ(φ - φ₀)² / Σφ₀²)`
- `L1`: `Σ|φ - φ₀| / Σφ₀`(形の面積に対する、ずれた面積の割合)
- はみ出し: `min φ`(0 より下)と `max φ - 1`(1 より上)

````julia
l2(φ, φ0) = sqrt(sum(abs2, φ .- φ0) / sum(abs2, φ0))
l1(φ, φ0) = sum(abs, φ .- φ0) / sum(φ0)
bounds(φ) = (minimum(φ), maximum(φ) - 1)
name(x) = string(nameof(typeof(x)))
````

````
name (generic function with 1 method)
````

円(球)の初期値。中心 `x0`、半径 `R`、内側が 1。

````julia
ball(x0, R, W) = (I...) -> interface_profile(R - sqrt(sum(abs2, I .- x0)), W)
````

````
ball (generic function with 1 method)
````

界面の幅を場から測る。tanh 形なら `∫ 4 φ(1 - φ) dn = W` なので、界面を横切る線に沿った和が
そのまま幅になる。

````julia
width_along(line) = 4 * sum(x -> x * (1 - x), line)
````

````
width_along (generic function with 1 method)
````

## 1. 静止した界面

流れが無ければ、tanh 形の界面は平らでも円でも動かないはず(conservative Allen-Cahn は
曲率で界面を動かさない)。tanh 形から始めて十分進め、形の変化と界面幅を見る。

平らな界面は、格子に沿う向きと 45° の向きの2通り。差分が向きによって違う誤差を持つと、
界面幅が向きによって変わる。

````julia
function flat_interface(lattice, stencil; W, M, N = 64, nsteps = 5000, diagonal = false)
    # 周期領域に帯(界面2枚)を置く。斜めの帯は x + y の関数
    d(i, j) = diagonal ? (N / 4 - abs(mod(i + j - 1, N) - N / 2)) / sqrt(2) : N / 4 - abs(i - (N + 1) / 2)
    phase = PhaseField(lattice, (N, N); mobility = M, width = W, stencil, T = Float64,
                       initial = (i, j) -> interface_profile(d(i, j), W))
    φ0 = scalar(phase)
    step!(phase, nsteps)
    φ = scalar(phase)
    # 界面を垂直に横切る線: 格子に沿う帯は x 方向の1行(界面2枚)、斜めの帯は対角線(格子点の
    # 間隔が √2。x + y が 2N 進むので界面4枚)
    w = diagonal ? width_along([φ[k, k] for k in 1:N]) * sqrt(2) / 4 :
        width_along(φ[:, 1]) / 2
    return maximum(abs, φ .- φ0), w, bounds(φ)
end

println("静止した平らな界面 (M = 0.05, 5000 ステップ): tanh 形からの最大のずれ、測った界面幅 / W")
println("  格子  差分    W    沿う向き: ずれ      幅/W     45°: ずれ        幅/W")
for (lattice, stencil) in ((D2Q5(), D2Q5()), (D2Q5(), D2Q9()), (D2Q9(), D2Q5()), (D2Q9(), D2Q9())),
    W in (3, 4, 5)

    ea, wa, _ = flat_interface(lattice, stencil; W, M = 0.05)
    ed, wd, _ = flat_interface(lattice, stencil; W, M = 0.05, diagonal = true)
    @printf("  %s  %s  %d    %10.3e  %7.4f    %10.3e  %7.4f\n", name(lattice), name(stencil), W,
            ea, wa / W, ed, wd / W)
end
````

````
静止した平らな界面 (M = 0.05, 5000 ステップ): tanh 形からの最大のずれ、測った界面幅 / W
  格子  差分    W    沿う向き: ずれ      幅/W     45°: ずれ        幅/W
  D2Q5  D2Q5  3     9.369e-03   1.0000     5.572e-03   0.9997
  D2Q5  D2Q5  4     5.273e-03   1.0000     2.838e-03   1.0000
  D2Q5  D2Q5  5     3.944e-03   1.0000     3.590e-03   0.9998
  D2Q5  D2Q9  3     9.369e-03   1.0000     5.572e-03   0.9997
  D2Q5  D2Q9  4     5.273e-03   1.0000     2.838e-03   1.0000
  D2Q5  D2Q9  5     3.944e-03   1.0000     3.591e-03   0.9998
  D2Q9  D2Q5  3     9.369e-03   1.0000     1.303e-02   1.0010
  D2Q9  D2Q5  4     5.273e-03   1.0000     6.376e-03   1.0000
  D2Q9  D2Q5  5     3.944e-03   1.0000     5.661e-03   0.9999
  D2Q9  D2Q9  3     9.369e-03   1.0000     1.303e-02   0.9999
  D2Q9  D2Q9  4     5.273e-03   1.0000     6.376e-03   1.0000
  D2Q9  D2Q9  5     3.944e-03   1.0000     4.336e-03   0.9999

````

円形の界面。半径 `R` の円を置いて進め、形の変化、半径(面積から)と、`φ` のはみ出しを見る。

````julia
function static_circle(lattice, stencil; W, M, R = 16, N = 64, nsteps = 5000, T = Float64, Λ = nothing)
    x0 = ((N + 1) / 2, (N + 1) / 2)
    phase = PhaseField(lattice, (N, N); mobility = M, width = W, stencil, T, Λ, initial = ball(x0, R, W))
    φ0 = scalar(phase)
    step!(phase, nsteps)
    φ = scalar(phase)
    # 中心を通る x 方向の線(界面2枚)と対角線で幅を測る
    j = N ÷ 2
    wa = width_along(φ[:, j]) / 2
    wd = width_along([φ[k, k] for k in 1:N]) * sqrt(2) / 2
    return (; l2 = l2(φ, φ0), dmax = maximum(abs, φ .- φ0), wa, wd, bounds = bounds(φ),
            mass = sum(φ) / sum(φ0) - 1, φ)
end

println("\n静止した円 (R = 16, M = 0.05, 5000 ステップ)")
println("  格子  差分    W    L2         最大のずれ  幅/W(軸)  幅/W(対角)  min φ       max φ - 1   総量の変化")
for (lattice, stencil) in ((D2Q5(), D2Q5()), (D2Q5(), D2Q9()), (D2Q9(), D2Q5()), (D2Q9(), D2Q9())),
    W in (3, 4, 5)

    r = static_circle(lattice, stencil; W, M = 0.05)
    @printf("  %s  %s  %d    %.3e  %.3e   %7.4f   %7.4f     %+.2e  %+.2e  %+.1e\n", name(lattice),
            name(stencil), W, r.l2, r.dmax, r.wa / W, r.wd / W, r.bounds..., r.mass)
end
````

````

静止した円 (R = 16, M = 0.05, 5000 ステップ)
  格子  差分    W    L2         最大のずれ  幅/W(軸)  幅/W(対角)  min φ       max φ - 1   総量の変化
  D2Q5  D2Q5  3    3.015e-02  9.248e-02    0.9987    1.0016     +3.58e-13  -1.48e-10  +4.4e-16
  D2Q5  D2Q5  4    1.040e-02  2.821e-02    0.9987    1.0020     +7.04e-13  -8.85e-08  +2.2e-16
  D2Q5  D2Q5  5    4.959e-03  1.198e-02    0.9986    1.0021     +7.25e-11  -3.09e-06  -2.2e-16
  D2Q5  D2Q9  3    5.387e-03  1.591e-02    1.0001    1.0005     +2.90e-13  -1.64e-10  -3.3e-16
  D2Q5  D2Q9  4    3.296e-03  7.390e-03    1.0000    1.0006     +5.70e-13  -9.05e-08  +6.7e-16
  D2Q5  D2Q9  5    2.349e-03  4.873e-03    0.9999    1.0006     +6.40e-11  -3.11e-06  -2.2e-16
  D2Q9  D2Q5  3    3.183e-02  9.079e-02    1.0003    1.0074     -3.47e-05  +1.88e-05  +2.2e-16
  D2Q9  D2Q5  4    1.067e-02  2.641e-02    0.9992    1.0013     -9.99e-09  -1.31e-07  +2.2e-16
  D2Q9  D2Q5  5    5.026e-03  1.135e-02    0.9992    1.0014     +3.98e-11  -2.68e-06  +0.0e+00
  D2Q9  D2Q9  3    6.634e-03  1.463e-02    1.0006    1.0002     -3.15e-05  +3.13e-05  -1.1e-16
  D2Q9  D2Q9  4    4.124e-03  7.558e-03    1.0005    1.0000     -6.54e-09  -1.09e-07  +4.4e-16
  D2Q9  D2Q9  5    2.931e-03  4.611e-03    1.0005    1.0000     +3.51e-11  -2.67e-06  -1.1e-15

````

読み方:
- 平らな界面の幅は、向きによらず `W` に一致する。tanh 形からのずれ(`W = 4` で 5e-3)は、
  離散的な釣り合いの形が tanh とわずかに違うことによる
- 円では、勾配の差分の格子で差がつく。軸方向だけの差分(D2Q5 の重み = 中心差分)は、法線の向きの
  誤差が方向によって違い、円が 1e-2 から 3e-2 ゆがむ。D2Q9 の重みの差分なら 3e-3 から 7e-3
- 分布の格子(D2Q5 か D2Q9)による差は、静止した界面では小さい
- 総量は丸め誤差の範囲で変わらない

## 2. 一様流での円の並進

周期領域 `N × N` に半径 `R = N/4` の円を置き、斜めの一様流 `u = (U, U)` で1周させて、元の形と
比べる(`N / U` ステップ)。

法線を1つ前の時刻の `φ` から求める変種(カーネル1つで済む)。比較のためだけにここで組む。

````julia
function step_lagged!(phase, n)
    kernel! = LatticeBoltzmann.phase_stream_collide_kernel!(phase.backend)
    for _ in 1:n
        macroscopic!(phase)   # 衝突後の分布の和 = 1つ前の時刻の φ
        kernel!(phase.gtmp, phase.g, phase.φ, phase.flags, phase.u, phase.lattice, phase.stencil,
                phase.walls, phase.ωs, phase.ωa, phase.sharpening; ndrange = size(phase))
        phase.g, phase.gtmp = phase.gtmp, phase.g
    end
    KA.synchronize(phase.backend)
    return phase
end
````

````
step_lagged! (generic function with 1 method)
````

周期領域での重心(1次の Fourier 成分の位相から)。

````julia
centroid(φ, d) = (N = size(φ, d); angle(sum(φ[I] * cis(2π * I[d] / N) for I in CartesianIndices(φ))) * N / 2π)

function translate_circle(N; W, M, U = 0.05, lattice = D2Q9(), stencil = D2Q9(), Λ = nothing,
                          T = Float64, lagged = false, R = N / 4, direction = (1, 1), relax = 2000)
    x0 = ((N + 1) / 2, (N + 1) / 2)
    phase = PhaseField(lattice, (N, N); mobility = M, width = W, stencil, Λ, T,
                       velocity = U .* direction, initial = ball(x0, R, W))
    # 静止させて離散的な釣り合いの形にしてから測る(tanh 形との差を並進の誤差に混ぜない)
    step!(phase, zero(phase.u), relax)
    φ0 = scalar(phase)
    nsteps = round(Int, N / U)
    advance!(n) = lagged ? step_lagged!(phase, n) : step!(phase, n)
    advance!(nsteps)
    φ1 = scalar(phase)
    advance!(nsteps)
    φ2 = scalar(phase)
    return (; l2 = l2(φ1, φ0), l1 = l1(φ1, φ0), lap = l2(φ2, φ1), shift = centroid(φ1, 1) - centroid(φ0, 1),
            bounds = bounds(φ1), mass = sum(φ2) / sum(φ0) - 1, φ = φ1, φ0)
end

println("\n円の斜めの並進 (N = 128, R = 32, U = 0.05 × (1, 1), W = 4, M = 0.05): 格子と法線の時刻")
println("  格子  法線の時刻   1周目 L2    2周目-1周目 L2   重心のずれ    min φ       max φ - 1")
for lattice in (D2Q9(), D2Q5()), lagged in (false, true)
    r = translate_circle(128; W = 4, M = 0.05, lattice, lagged)
    @printf("  %s  %s   %.3e   %.3e        %+.4f      %+.2e  %+.2e\n", name(lattice),
            lagged ? "1つ前  " : "同じ時刻", r.l2, r.lap, r.shift, r.bounds...)
end
````

````

円の斜めの並進 (N = 128, R = 32, U = 0.05 × (1, 1), W = 4, M = 0.05): 格子と法線の時刻
  格子  法線の時刻   1周目 L2    2周目-1周目 L2   重心のずれ    min φ       max φ - 1
  D2Q9  同じ時刻   4.212e-03   2.173e-04        -0.0346      -2.38e-07  +2.30e-07
  D2Q9  1つ前     4.856e-03   8.679e-04        -0.0408      -5.06e-07  +1.70e-07
  D2Q5  同じ時刻   6.766e-03   4.486e-03        -0.0360      +1.43e-13  -4.61e-13
  D2Q5  1つ前     7.254e-03   4.589e-03        -0.0423      +1.62e-13  -4.35e-13

````

読み方:
- 「1周目」は静止した円との差。ほとんどが位置のずれ(流れ方向に約 `τ U` の遅れ)で、静止した
  分布に急に速度を与えたことによる。流束が立ち上がるまでの `τ` ステップ分で、1回きり
- 「2周目-1周目」が、動いている間にたまる形の誤差。D2Q9 は D2Q5 より1桁以上小さい。D2Q5 は
  速度の2次の項 `u_x u_y` を表せず、拡散が流れの方向で弱くなり(`M (1 - u²/c_s²)`)、鋭くする
  流束との釣り合いが界面の向きによって崩れる。既定の格子を D2Q9(3次元は D3Q19)にした理由
- 法線を1つ前の時刻の `φ` から求めると、1周あたりの形の誤差が約4倍になる。速さの差は CPU で
  0〜3割、Metal では無い(最後の節)ので、同じ時刻の `φ` から求める(カーネル2つ)方を採った

### 格子収束と、W・M・速度への依存

`W` と `M` と `U` を格子単位で固定して `N`(と `R = N/4`)を大きくする。界面の Péclet 数
`Pe = |u| W / M` は変わらない。

````julia
println("\n格子収束 (U = 0.05 × (1, 1), W = 4)")
println("    M      N    1周目 L2    2周目-1周目 L2   1周目 L1    総量の変化")
for M in (0.01, 0.05), N in (32, 64, 128, 256)
    r = translate_circle(N; W = 4, M)
    @printf("  %.2f  %4d   %.3e   %.3e        %.3e   %+.1e\n", M, N, r.l2, r.lap, r.l1, r.mass)
end

println("\nW と M への依存 (N = 128, R = 32, U = 0.05 × (1, 1))。Pe = |u| W / M")
println("    W     M      Pe    1周目 L2    2周目-1周目 L2   min φ       max φ - 1")
for W in (2, 3, 4, 5), M in (0.002, 0.01, 0.05, 0.15)
    r = translate_circle(128; W, M)
    @printf("  %3d   %.3f  %6.1f  %.3e   %.3e        %+.2e  %+.2e\n", W, M, 0.05 * sqrt(2) * W / M,
            r.l2, r.lap, r.bounds...)
end

println("\n速度への依存 (N = 128, W = 4, M = 0.01)")
println("    |u|     向き        Pe    1周目 L2    2周目-1周目 L2   重心のずれ   min φ       max φ - 1")
for (U, direction) in ((0.0125, (1, 1)), (0.05, (1, 1)), (0.1, (1, 1)), (0.2, (1, 1)),
                       (0.0625, (1, 0)), (0.03125, (1, 2)))
    r = translate_circle(128; W = 4, M = 0.01, U, direction)
    speed = U * sqrt(sum(abs2, direction))
    @printf("  %.4f  (%g, %g)    %5.1f  %.3e   %.3e        %+.4f     %+.2e  %+.2e\n", speed, direction...,
            speed * 4 / 0.01, r.l2, r.lap, r.shift, r.bounds...)
end
````

````

格子収束 (U = 0.05 × (1, 1), W = 4)
    M      N    1周目 L2    2周目-1周目 L2   1周目 L1    総量の変化
  0.01    32   6.919e-03   1.540e-04        5.844e-03   +2.2e-16
  0.01    64   4.572e-03   4.416e-05        2.993e-03   +6.7e-16
  0.01   128   3.116e-03   2.132e-05        1.502e-03   -3.3e-16
  0.01   256   2.161e-03   1.190e-05        7.506e-04   +2.2e-16
  0.05    32   1.068e-02   2.040e-03        8.993e-03   -2.2e-16
  0.05    64   6.445e-03   6.318e-04        4.140e-03   +0.0e+00
  0.05   128   4.212e-03   2.173e-04        1.977e-03   -1.1e-16
  0.05   256   2.859e-03   7.764e-05        9.633e-04   -1.1e-16

W と M への依存 (N = 128, R = 32, U = 0.05 × (1, 1))。Pe = |u| W / M
    W     M      Pe    1周目 L2    2周目-1周目 L2   min φ       max φ - 1
    2   0.002    70.7  1.817e-02   2.233e-02        -3.81e-02  +4.01e-02
    2   0.010    14.1  3.651e-02   6.335e-02        -1.79e-02  +2.29e-02
    2   0.050     2.8  7.163e-02   1.004e-01        -1.05e-02  +1.32e-02
    2   0.150     0.9  9.720e-03   8.431e-03        -3.01e-03  +3.23e-03
    3   0.002   106.1  6.988e-03   2.478e-04        -4.74e-03  +5.21e-03
    3   0.010    21.2  3.616e-03   3.818e-04        -1.37e-03  +1.20e-03
    3   0.050     4.2  4.659e-03   1.576e-03        -1.66e-04  +2.20e-04
    3   0.150     1.4  9.840e-03   2.305e-03        +1.42e-13  -1.49e-13
    4   0.002   141.4  4.664e-03   2.399e-04        -1.48e-04  +3.28e-04
    4   0.010    28.3  3.116e-03   2.132e-05        -1.63e-05  +3.18e-05
    4   0.050     5.7  4.212e-03   2.173e-04        -2.38e-07  +2.30e-07
    4   0.150     1.9  8.574e-03   1.895e-03        +3.63e-13  -3.96e-13
    5   0.002   176.8  3.555e-03   2.635e-04        -1.62e-05  +1.55e-05
    5   0.010    35.4  2.759e-03   1.227e-05        -2.54e-07  +2.66e-07
    5   0.050     7.1  3.793e-03   1.898e-04        -3.83e-12  -4.63e-13
    5   0.150     2.4  7.724e-03   1.674e-03        +6.38e-13  -2.93e-12

速度への依存 (N = 128, W = 4, M = 0.01)
    |u|     向き        Pe    1周目 L2    2周目-1周目 L2   重心のずれ   min φ       max φ - 1
  0.0177  (1, 1)      7.1  7.720e-04   3.277e-05        -0.0067     -8.01e-06  +7.91e-06
  0.0707  (1, 1)     28.3  3.116e-03   2.132e-05        -0.0266     -1.63e-05  +3.18e-05
  0.1414  (1, 1)     56.6  6.615e-03   2.973e-05        -0.0532     -1.90e-04  +2.10e-04
  0.2828  (1, 1)    113.1  1.626e-02   3.182e-04        -0.1067     -1.13e-03  +1.20e-03
  0.0625  (1, 0)     25.0  2.744e-03   1.367e-05        -0.0332     -2.03e-05  +1.66e-05
  0.0699  (1, 2)     28.0  3.083e-03   2.683e-05        -0.0167     -2.21e-05  +2.19e-05

````

読み方:
- 1周あたりの形の誤差は、格子を細かくすると減る(界面幅が形に対して細くなる)。`M = 0.05` で
  約 1.5 次。`M = 0.01` は誤差が1桁小さく、1e-5 の手前で減り方が鈍る
- `W = 2` は使えない(誤差が1〜2桁大きく、`φ` が数%はみ出す)。`W = 3` から形は保たれ、はみ出しは
  `M = 0.01` のとき `W = 3` で 1e-3、`W = 4` で 3e-5、`W = 5` で 3e-7
- `M` を大きくすると1周あたりの誤差が増える(`M = 0.01` → `0.05` → `0.15` で約10倍ずつ)。
  平衡分布に入れた鋭くする流束 `s` の時間変化が、流束の誤差 `-(τ - 1/2) ∂s/∂t` として残るためと
  考えている(単位時間あたり `M² |u|` に比例するはずで、計測では `M` の 1.4〜2 乗、`|u|` の1乗。
  項を足して確かめてはいない)。
  `M` を小さくしすぎても(`0.002`)誤差とはみ出しが増える
- 1周あたりの誤差は速さにほとんどよらない(`|u| = 0.28` で増え始める)。1周目の誤差は位置の遅れ
  `τ |u|` で、速さに比例する

BGK と TRT。

````julia
println("\nBGK と TRT (N = 128, W = 4, U = 0.05 × (1, 1))")
println("    M      衝突        1周目 L2    2周目-1周目 L2   min φ       max φ - 1")
for M in (0.001, 0.01, 0.05), Λ in (nothing, 1 / 4, 1 / 12)
    r = translate_circle(128; W = 4, M, Λ)
    @printf("  %.3f  %-10s  %.3e   %.3e        %+.2e  %+.2e\n", M,
            Λ === nothing ? "BGK" : @sprintf("TRT %.3f", Λ), r.l2, r.lap, r.bounds...)
end
````

````

BGK と TRT (N = 128, W = 4, U = 0.05 × (1, 1))
    M      衝突        1周目 L2    2周目-1周目 L2   min φ       max φ - 1
  0.001  BGK         6.995e-03   5.184e-04        -1.36e-03  +2.11e-03
  0.001  TRT 0.250   1.501e-01   8.711e-02        -1.55e-01  +1.85e-01
  0.001  TRT 0.083   8.406e+00   NaN        -1.49e+01  +1.50e+01
  0.010  BGK         3.116e-03   2.132e-05        -1.63e-05  +3.18e-05
  0.010  TRT 0.250   7.434e-02   4.072e-02        -4.13e-02  +5.01e-02
  0.010  TRT 0.083   1.784e-02   7.788e-03        -9.92e-03  +1.07e-02
  0.050  BGK         4.212e-03   2.173e-04        -2.38e-07  +2.30e-07
  0.050  TRT 0.250   1.325e-02   2.449e-03        -9.73e-05  +1.25e-04
  0.050  TRT 0.083   6.542e-03   7.826e-04        -6.36e-12  +3.96e-12

````

読み方: この問題では BGK が一番良い。TRT で `Λ` を固定すると、`M` が小さいとき対称成分の
緩和時間 `τ_s = 1/2 + Λ / (3M)` が大きくなり(`M = 0.01`、`Λ = 1/4` で 8.8)、分布の対称成分が
動く界面に追いつかない。BGK は `τ = 0.503`(`M = 0.001`)でもこの流れでは安定だった。

### 線形の移流拡散との比較

同じ円を、鋭くする流束の無い `ScalarField`(拡散係数 `κ = M`)で運ぶと、界面は `√(2κt)` で
広がり続ける。界面の幅(中心を通る線に沿って測る)で比べる。

````julia
function compare_linear(N; W, M, U = 0.05, laps = 2)
    x0 = ((N + 1) / 2, (N + 1) / 2)
    kwargs = (; T = Float64, velocity = (U, U), initial = ball(x0, N / 4, W))
    phase = PhaseField(D2Q9(), (N, N); mobility = M, width = W, kwargs...)
    linear = ScalarField(D2Q9(), (N, N); κ = M, kwargs...)
    φ0 = scalar(phase)
    nsteps = round(Int, laps * N / U)
    step!(phase, nsteps)
    step!(linear, nsteps)
    measure(φ) = (l2(φ, φ0), width_along(φ[:, N ÷ 2]) / 2, maximum(φ))
    return measure(scalar(phase)), measure(scalar(linear))
end

println("\nphase field と線形の移流拡散 (N = 128, R = 32, W = 4, U = 0.05 × (1, 1)、2周)")
println("    M      phase field: L2  界面幅  max φ     線形: L2     界面幅   max φ")
for M in (0.01, 0.05)
    pf, lin = compare_linear(128; W = 4, M)
    @printf("  %.3f   %.3e       %5.2f   %.4f    %.3e   %6.2f   %.4f\n", M, pf..., lin...)
end
````

````

phase field と線形の移流拡散 (N = 128, R = 32, W = 4, U = 0.05 × (1, 1)、2周)
    M      phase field: L2  界面幅  max φ     線形: L2     界面幅   max φ
  0.010   2.936e-03        4.00   1.0000    3.228e-01    24.00   0.9926
  0.050   3.036e-03        4.00   1.0000    5.830e-01    49.37   0.6334

````

## 3. Zalesak の円盤

切り欠きのある円盤を剛体回転で1周させる(Zalesak 1979)。領域 `N × N`、回転の中心は領域の
中心、円盤は半径 `0.15 N`、中心 `(0.5 N, 0.75 N)`、切り欠きは幅 `0.05 N`、長さ `0.25 N`。
角(曲率が無限大)と細い切り欠きがあるので、界面幅 `W` の範囲で必ず丸まる。円盤の外周
(回転の中心から `0.4 N`)での速さを `U` にする。

````julia
function zalesak_distance(x, y, N)
    cx, cy, R = 0.5N + 0.5, 0.75N + 0.5, 0.15N
    disk = R - hypot(x - cx, y - cy)
    # 切り欠き(長方形)の外側で正になる符号つき距離
    dx, dy = abs(x - cx) - 0.025N, max(y - (cy + 0.1N), (cy - R - 0.05N) - y)
    slot = dx > 0 || dy > 0 ? hypot(max(dx, 0), max(dy, 0)) : max(dx, dy)
    return min(disk, slot)
end

function rotation_field(N, ω)
    u = zeros(N, N, 2)
    c = (N + 1) / 2
    for j in 1:N, i in 1:N
        u[i, j, 1] = -ω * (j - c)
        u[i, j, 2] = ω * (i - c)
    end
    return u
end

function zalesak(N; W, M, U = 0.05, linear = false, Λ = nothing)
    ω = U / (0.4N)
    initial = (i, j) -> interface_profile(zalesak_distance(i, j, N), W)
    u = rotation_field(N, ω)
    field = linear ? ScalarField(D2Q9(), (N, N); κ = M, T = Float64, velocity = u, initial) :
            PhaseField(D2Q9(), (N, N); mobility = M, width = W, Λ, T = Float64, velocity = u, initial)
    φ0 = scalar(field)
    step!(field, round(Int, 2π / ω))
    φ = scalar(field)
    # 鋭い形(φ > 1/2 の領域)どうしの面積の違い。元の鋭い形は距離の符号で決まる
    sharp0 = [zalesak_distance(i, j, N) > 0 for i in 1:N, j in 1:N]
    area = count(xor.(φ .> 0.5, sharp0)) / count(sharp0)
    return (; l1 = l1(φ, φ0), l2 = l2(φ, φ0), area, bounds = bounds(φ), mass = sum(φ) / sum(φ0) - 1, φ, φ0)
end

println("\nZalesak の円盤、1周 (U = 0.05, W = 4, M = 0.01)")
println("    N     切り欠きの幅   L1         L2         φ > 1/2 の面積の違い   min φ      max φ - 1   総量の変化")
for N in (100, 200, 400)
    r = zalesak(N; W = 4, M = 0.01)
    @printf("  %4d   %5.1f          %.3e  %.3e  %.3e              %+.1e   %+.1e    %+.1e\n", N, 0.05N,
            r.l1, r.l2, r.area, r.bounds..., r.mass)
end
let r = zalesak(200; W = 4, M = 0.01, linear = true)
    @printf("  線形の移流拡散 (N = 200, κ = 0.01): L1 = %.3e, L2 = %.3e, 面積の違い = %.3e, max φ = %.3f\n",
            r.l1, r.l2, r.area, 1 + r.bounds[2])
end

println("\nZalesak の円盤 (N = 200, U = 0.05): W と M への依存。Pe = U W / M")
println("    W     M       Pe     L1         面積の違い   min φ      max φ - 1")
for W in (3, 4, 5), M in (0.0005, 0.002, 0.01, 0.05, 0.15)
    r = zalesak(200; W, M)
    @printf("  %3d   %.4f  %5.0f   %.3e  %.3e   %+.1e   %+.1e\n", W, M, 0.05 * W / M, r.l1, r.area,
            r.bounds...)
end
````

````

Zalesak の円盤、1周 (U = 0.05, W = 4, M = 0.01)
    N     切り欠きの幅   L1         L2         φ > 1/2 の面積の違い   min φ      max φ - 1   総量の変化
   100     5.0          5.886e-02  9.586e-02  8.127e-02              -6.1e-05   -1.6e-03    +2.2e-16
   200    10.0          1.704e-02  4.286e-02  1.160e-02              -1.2e-05   +6.6e-06    +2.2e-16
   400    20.0          6.958e-03  2.722e-02  4.835e-03              -1.2e-05   +1.1e-05    -2.2e-16
  線形の移流拡散 (N = 200, κ = 0.01): L1 = 8.590e-01, L2 = 5.742e-01, 面積の違い = 6.929e-01, max φ = 0.645

Zalesak の円盤 (N = 200, U = 0.05): W と M への依存。Pe = U W / M
    W     M       Pe     L1         面積の違い   min φ      max φ - 1
    3   0.0005    300   NaN  1.000e+00   +NaN   +NaN
    3   0.0020     75   1.269e-02  3.436e-03   -2.5e-03   +2.4e-03
    3   0.0100     15   1.750e-02  9.880e-03   -5.5e-04   +4.7e-04
    3   0.0500      3   2.915e-02  2.405e-02   -4.6e-05   +5.7e-05
    3   0.1500      1   5.464e-02  4.811e-02   +8.3e-14   -1.5e-06
    4   0.0005    400   4.912e+01  6.997e+00   -2.2e+02   +1.9e+02
    4   0.0020    100   1.048e-02  3.436e-03   -8.2e-05   +1.3e-04
    4   0.0100     20   1.704e-02  1.160e-02   -1.2e-05   +6.6e-06
    4   0.0500      4   3.362e-02  2.706e-02   -3.0e-08   -4.6e-06
    4   0.1500      1   7.956e-02  7.431e-02   +2.3e-13   -4.2e-06
    5   0.0005    500   5.399e+01  6.570e+00   -3.0e+02   +2.3e+02
    5   0.0020    125   9.444e-03  3.436e-03   -1.8e-05   -4.2e-05
    5   0.0100     25   1.794e-02  1.246e-02   -3.2e-06   -4.0e-05
    5   0.0500      5   4.358e-02  3.995e-02   +1.5e-13   -3.5e-05
    5   0.1500      2   1.185e-01  1.147e-01   +5.0e-13   -1.5e-05

````

読み方:
- 誤差は切り欠きの角と底に集中する。切り欠きの幅が `1.25 W`(`N = 100`)では面積の違いが 8%、
  `2.5 W`(`N = 200`)で 1.2%、`5 W`(`N = 400`)で 0.5%
- `M` が大きいほど角が丸まる。`M` が小さいほど形は保たれるが `φ` のはみ出しが増え、
  `M = 0.0005`(`τ = 0.5015`)では発散する(この流れの速さの最大は領域の角で 0.09)
- 線形の移流拡散では、1周の間に切り欠きが埋まり、円盤も崩れる

## 4. 時間反転する渦(Rider-Kothe の single vortex)

単位正方形に半径 0.15 の円を `(0.5, 0.75)` に置き、流れ関数
`ψ = (1/π) sin²(πx) sin²(πy) cos(πt/T)` の渦で引き伸ばす(Rider & Kothe 1998)。`t = T/2` で
流れが反転し、`t = T` で元に戻るはず。`T = 8` では円が細い帯になり、帯の幅が界面幅より細く
なると、ちぎれて元に戻らない。格子単位では、速さの最大を `U` にして `T N / U` ステップ。

````julia
function vortex_field(N)
    u = zeros(N, N, 2)
    for j in 1:N, i in 1:N
        x, y = (i - 0.5) / N, (j - 0.5) / N
        u[i, j, 1] = sinpi(x)^2 * sinpi(2y)
        u[i, j, 2] = -sinpi(2x) * sinpi(y)^2
    end
    return u
end
````

````
vortex_field (generic function with 1 method)
````

時間とともに変わる速度場で進める。1ステップごとに速度場を書き換えて `step!(phase, u)` を呼ぶ。

````julia
function reversing_flow!(field, u0, U, period)
    nsteps = round(Int, period)
    u = similar(u0)
    for n in 1:nsteps
        u .= (U * cospi((n - 0.5) / nsteps)) .* u0    # ステップの中間の時刻の速度
        step!(field, u)
    end
    return field
end

function single_vortex(N; W, M, period = 8, U = 0.05, linear = false)
    x0 = (0.5N + 0.5, 0.75N + 0.5)
    initial = ball(x0, 0.15N, W)
    field = linear ? ScalarField(D2Q9(), (N, N); κ = M, T = Float64, initial) :
            PhaseField(D2Q9(), (N, N); mobility = M, width = W, T = Float64, initial)
    φ0 = scalar(field)
    reversing_flow!(field, vortex_field(N), U, period * N / U)
    φ = scalar(field)
    return (; l1 = l1(φ, φ0), l2 = l2(φ, φ0), bounds = bounds(φ), mass = sum(φ) / sum(φ0) - 1, φ, φ0)
end

println("\n時間反転する渦 (U = 0.05, W = 4, M = 0.01)")
println("    T     N     L1         L2         min φ      max φ - 1   総量の変化")
for period in (2, 8), N in (64, 128, 256)
    r = single_vortex(N; W = 4, M = 0.01, period)
    @printf("  %3d  %4d   %.3e  %.3e  %+.1e   %+.1e    %+.1e\n", period, N, r.l1, r.l2, r.bounds..., r.mass)
end
let r = single_vortex(128; W = 4, M = 0.01, period = 2, linear = true)
    @printf("  線形の移流拡散 (T = 2, N = 128, κ = 0.01): L1 = %.3e, L2 = %.3e, max φ = %.3f\n", r.l1, r.l2,
            1 + r.bounds[2])
end

println("\n時間反転する渦 (T = 8, N = 128, U = 0.05): W と M への依存")
println("    W     M      Pe     L1         min φ      max φ - 1")
for W in (3, 4, 5), M in (0.001, 0.005, 0.02, 0.05, 0.15)
    r = single_vortex(128; W, M)
    @printf("  %3d   %.3f  %5.0f   %.3e  %+.1e   %+.1e\n", W, M, 0.05 * W / M, r.l1, r.bounds...)
end
````

````

時間反転する渦 (U = 0.05, W = 4, M = 0.01)
    T     N     L1         L2         min φ      max φ - 1   総量の変化
    2    64   1.068e-01  9.851e-02  -4.6e-05   -2.6e-03    +0.0e+00
    2   128   2.945e-02  3.868e-02  -4.3e-05   +2.9e-05    +2.2e-16
    2   256   7.508e-03  1.364e-02  -2.5e-05   +7.4e-05    +2.2e-16
    8    64   6.622e-01  6.186e-01  -2.0e-04   -5.3e-03    -1.3e-15
    8   128   2.358e-01  3.181e-01  -1.6e-04   -1.7e-05    +0.0e+00
    8   256   5.818e-02  1.348e-01  -4.9e-05   +1.5e-05    -5.6e-16
  線形の移流拡散 (T = 2, N = 128, κ = 0.01): L1 = 9.851e-01, L2 = 6.118e-01, max φ = 0.597

時間反転する渦 (T = 8, N = 128, U = 0.05): W と M への依存
    W     M      Pe     L1         min φ      max φ - 1
    3   0.001    150   2.202e-01  -3.6e-03   -8.1e-04
    3   0.005     30   1.470e-01  -8.2e-04   +2.5e-04
    3   0.020      8   2.740e-01  -4.4e-04   +6.1e-04
    3   0.050      3   4.369e-01  -4.1e-05   +1.1e-04
    3   0.150      1   9.465e-01  +2.0e-13   +1.5e-05
    4   0.001    200   3.615e-01  -6.0e-04   -9.6e-03
    4   0.005     40   1.891e-01  -8.4e-04   -9.1e-05
    4   0.020     10   2.921e-01  -3.2e-05   +9.1e-07
    4   0.050      4   4.364e-01  -1.6e-07   +5.1e-06
    4   0.150      1   7.602e-01  +4.6e-13   +7.2e-06
    5   0.001    250   4.780e-01  -2.1e-04   -2.9e-02
    5   0.005     50   2.496e-01  -1.4e-04   -1.4e-03
    5   0.020     12   3.363e-01  -8.6e-06   -5.0e-05
    5   0.050      5   4.318e-01  -6.0e-09   -2.8e-06
    5   0.150      2   7.637e-01  +7.1e-13   -3.3e-06

````

読み方:
- `T = 2`(引き伸ばしが弱い)は約2次で収束する。`T = 8` は、粗い格子では帯が界面幅より細くなって
  ちぎれ(`N = 64` で L1 = 0.66)、`N = 256` で L1 = 0.06 まで減る。ちぎれても総量は保存する
- `M` には最適な範囲がある(ここでは `0.005`)。大きいと細い帯が拡散でならされて早くちぎれ、
  小さすぎる(`M = 0.001`)と引き伸ばされた界面を鋭くする流束が追いつかず、誤差もはみ出しも増える
- `W` は小さいほうが細い帯が残る(`W = 3`)。はみ出しは増える

## 5. 3次元: 球の並進と変形流れ

球を斜めの一様流 `U (1, 1, 1)` で運ぶ。差分は D3Q19。

````julia
function translate_sphere(N; W, M, U = 0.04, lattice = D3Q19(), stencil = D3Q19(), T = Float64, relax = 500)
    x0 = ntuple(_ -> (N + 1) / 2, 3)
    phase = PhaseField(lattice, (N, N, N); mobility = M, width = W, stencil, T, velocity = (U, U, U),
                       initial = ball(x0, N / 4, W))
    step!(phase, zero(phase.u), relax)
    φ0 = scalar(phase)
    step!(phase, round(Int, N / U))
    φ1 = scalar(phase)
    step!(phase, round(Int, N / U))
    φ2 = scalar(phase)
    return (; l2 = l2(φ1, φ0), lap = l2(φ2, φ1), bounds = bounds(φ1), mass = sum(φ2) / sum(φ0) - 1)
end

println("\n球の斜めの並進 (U = 0.04 × (1, 1, 1), R = N/4, W = 4, M = 0.01)")
println("  格子    N    1周目 L2    2周目-1周目 L2   min φ      max φ - 1   総量の変化")
for (lattice, N) in ((D3Q19(), 32), (D3Q19(), 48), (D3Q19(), 64), (D3Q7(), 48), (D3Q27(), 32))
    r = translate_sphere(N; W = 4, M = 0.01, lattice)
    @printf("  %-5s  %3d   %.3e   %.3e        %+.1e   %+.1e    %+.1e\n", name(lattice), N, r.l2, r.lap,
            r.bounds..., r.mass)
end
````

````

球の斜めの並進 (U = 0.04 × (1, 1, 1), R = N/4, W = 4, M = 0.01)
  格子    N    1周目 L2    2周目-1周目 L2   min φ      max φ - 1   総量の変化
  D3Q19   32   7.500e-03   3.733e-04        -1.5e-05   +9.6e-05    +2.2e-16
  D3Q19   48   5.775e-03   1.622e-04        -1.6e-05   +3.9e-05    -2.2e-16
  D3Q19   64   4.839e-03   9.634e-05        -1.6e-05   +5.1e-05    +0.0e+00
  D3Q7    48   1.779e-02   1.204e-02        -5.4e-09   -8.8e-06    -1.1e-16
  D3Q27   32   7.350e-03   3.180e-04        -2.7e-04   -4.2e-04    -2.2e-16

````

LeVeque (1996) の3次元の変形流れ。単位立方体に半径 0.15 の球を `(0.35, 0.35, 0.35)` に置き、

    u = 2 sin²(πx) sin(2πy) sin(2πz),  v = -sin(2πx) sin²(πy) sin(2πz),  w = -sin(2πx) sin(2πy) sin²(πz)

に `cos(πt/T)` を掛けた流れで引き伸ばして戻す。標準の `T = 3` では `t = T/2` で球が薄い膜になり、
粗い格子では膜が界面幅より薄くなって穴があく。引き伸ばしを半分にした `T = 1.5` も測る。

````julia
function leveque_field(N)
    u = zeros(N, N, N, 3)
    for k in 1:N, j in 1:N, i in 1:N
        x, y, z = (i - 0.5) / N, (j - 0.5) / N, (k - 0.5) / N
        u[i, j, k, 1] = 2 * sinpi(x)^2 * sinpi(2y) * sinpi(2z)
        u[i, j, k, 2] = -sinpi(2x) * sinpi(y)^2 * sinpi(2z)
        u[i, j, k, 3] = -sinpi(2x) * sinpi(2y) * sinpi(z)^2
    end
    return u
end

function leveque(N; W, M, U = 0.04, period = 3)
    x0 = ntuple(_ -> 0.35N + 0.5, 3)
    phase = PhaseField(D3Q19(), (N, N, N); mobility = M, width = W, T = Float64, initial = ball(x0, 0.15N, W))
    φ0 = scalar(phase)
    reversing_flow!(phase, leveque_field(N), U, period * N / U)
    φ = scalar(phase)
    return (; l1 = l1(φ, φ0), l2 = l2(φ, φ0), bounds = bounds(φ), mass = sum(φ) / sum(φ0) - 1)
end

println("\nLeVeque の3次元の変形流れ (速さの最大 0.08, W = 4, M = 0.01)")
println("    T     N    L1         L2         min φ      max φ - 1   総量の変化")
for (period, N) in ((1.5, 32), (1.5, 64), (3, 32), (3, 64))
    r = leveque(N; W = 4, M = 0.01, period)
    @printf("  %3.1f  %3d   %.3e  %.3e  %+.1e   %+.1e    %+.1e\n", period, N, r.l1, r.l2, r.bounds..., r.mass)
end
````

````

LeVeque の3次元の変形流れ (速さの最大 0.08, W = 4, M = 0.01)
    T     N    L1         L2         min φ      max φ - 1   総量の変化
  1.5   32   3.985e-01  3.118e-01  -5.1e-03   -2.0e-02    -2.2e-16
  1.5   64   1.872e-01  1.706e-01  -2.4e-03   +8.0e-05    -2.2e-16
  3.0   32   8.911e-01  6.480e-01  -4.0e-03   -1.6e-01    +2.2e-16
  3.0   64   7.310e-01  5.576e-01  -2.1e-03   -2.2e-02    +2.2e-16

````

読み方: 球の並進は2次元と同じ傾向(D3Q19 と D3Q27 はほぼ同じ、D3Q7 は1周あたりの誤差が2桁大きい)。
変形流れは `T = 1.5` なら粗い格子でも収束に向かうが、標準の `T = 3` は `N = 64`(球の半径が
9.6 格子)では膜が破れて元に戻らない(L1 = 0.73)。この解像度での `T = 3` は、界面幅 4 格子の
phase field で表せる薄さを超えている。もっと細かい格子では試していない。

## 6. 壁(中立濡れ)

固体節点との間は bounce-back(流束ゼロ)で、勾配の差分は壁の面で折り返す(壁の法線方向の勾配が
ゼロ = 接触角 90°)。壁に垂直な平らな界面と、壁に乗った半円(接触角 90° の釣り合いの形)が
動かないことを見る。半円の高さと、壁に沿った半径を `φ` の和から測る。

````julia
function wall_shapes(; W = 4, M = 0.01, N = 64, R = 16, nsteps = 10000)
    solid = (i, j) -> j == 1 || j == N
    fluid = [!solid(i, j) for i in 1:N, j in 1:N]
    # 壁の面は節点の中間(j = 1.5)
    shapes = (("壁に垂直な界面", (i, j) -> interface_profile(N / 4 - abs(i - (N + 1) / 2), W)),
              ("壁に乗った半円  ", (i, j) -> interface_profile(R - hypot(i - (N + 1) / 2, j - 1.5), W)))
    for (label, initial) in shapes
        phase = PhaseField(D2Q9(), (N, N); mobility = M, width = W, T = Float64, solid, initial)
        φ0 = scalar(phase)
        step!(phase, nsteps)
        φ = scalar(phase)
        @printf("  %s  最大のずれ %.3e   総量の変化 %+.1e   壁沿いの半幅 %.3f → %.3f   中央の高さ %.3f → %.3f\n",
                label, maximum(abs, (φ .- φ0)[fluid]), sum(φ) / sum(φ0) - 1, sum(φ0[:, 2]) / 2,
                sum(φ[:, 2]) / 2, sum(φ0[N ÷ 2, :]), sum(φ[N ÷ 2, :]))
    end
end

println("\n壁のある領域の静止した界面 (W = 4, M = 0.01, 10000 ステップ)")
wall_shapes()
````

````

壁のある領域の静止した界面 (W = 4, M = 0.01, 10000 ステップ)
  壁に垂直な界面  最大のずれ 5.273e-03   総量の変化 -8.1e-15   壁沿いの半幅 16.000 → 16.000   中央の高さ 62.000 → 62.000
  壁に乗った半円    最大のずれ 7.656e-03   総量の変化 +2.2e-16   壁沿いの半幅 15.992 → 15.994   中央の高さ 15.992 → 15.994

````

## 7. 単精度

Metal は単精度だけなので、同じ計算を Float32 と Float64 で比べる。

````julia
println("\n単精度と倍精度 (円の並進 N = 128, W = 4, M = 0.01, U = 0.05 × (1, 1))")
println("  精度      1周目 L2    2周目-1周目 L2   min φ       max φ - 1   総量の変化(2周)")
for T in (Float64, Float32)
    r = translate_circle(128; W = 4, M = 0.01, T)
    @printf("  %s   %.3e   %.3e        %+.2e  %+.2e   %+.1e\n", T, r.l2, r.lap, r.bounds..., r.mass)
end
````

````

単精度と倍精度 (円の並進 N = 128, W = 4, M = 0.01, U = 0.05 × (1, 1))
  精度      1周目 L2    2周目-1周目 L2   min φ       max φ - 1   総量の変化(2周)
  Float64   3.116e-03   2.132e-05        -1.63e-05  +3.18e-05   -3.3e-16
  Float32   3.116e-03   2.125e-05        -1.63e-05  +3.04e-05   +2.3e-06

````

## 8. 計算の速さ

1ステップは「上流から集めた分布の和で `φ` を書く」と「もう一度集めて衝突する」の2つのカーネル。
法線を1つ前の時刻の `φ` から求める変種(`step_lagged!`)と、鋭くする流束の無い `ScalarField` と
比べる。100万節点更新/秒(MLUPS)。同じマシンで他の計算も走っているので、値は目安。

````julia
function mlups(advance!, n, cells)
    advance!(2)
    return cells * n / minimum(@elapsed(advance!(n)) for _ in 1:3) / 1e6
end

function speed(lattice, dims; T, backend = CPU(), nsteps = 20)
    D = length(dims)
    kwargs = (; T, backend, velocity = ntuple(_ -> 0.03, D), initial = ball(dims ./ 2, dims[1] / 4, 4))
    phase = PhaseField(lattice, dims; mobility = 0.01, width = 4, kwargs...)
    linear = ScalarField(lattice, dims; κ = 0.01, kwargs...)
    cells = prod(dims)
    return mlups(n -> step!(phase, n), nsteps, cells), mlups(n -> step_lagged!(phase, n), nsteps, cells),
           mlups(n -> step!(linear, n), nsteps, cells)
end

println("\n計算の速さ [MLUPS]。CPU は ", Threads.nthreads(), " スレッド")
println("  バックエンド  精度     格子    寸法          PhaseField   法線1つ前   ScalarField")
for T in (Float32, Float64), (lattice, dims) in ((D2Q9(), (1000, 1000)), (D2Q5(), (1000, 1000)),
                                                 (D3Q19(), (120, 120, 120)), (D3Q7(), (120, 120, 120)))
    @printf("  CPU           %s  %-5s   %-12s  %8.0f   %8.0f   %8.0f\n", T, name(lattice), join(dims, "×"),
            speed(lattice, dims; T)...)
end

using Metal
if Metal.functional()
    for (lattice, dims) in ((D2Q9(), (2000, 2000)), (D2Q5(), (2000, 2000)), (D3Q19(), (200, 200, 200)),
                            (D3Q7(), (200, 200, 200)))
        @printf("  Metal         Float32  %-5s   %-12s  %8.0f   %8.0f   %8.0f\n", name(lattice),
                join(dims, "×"), speed(lattice, dims; T = Float32, backend = MetalBackend(), nsteps = 50)...)
    end
else
    println("  Metal は使えない環境なのでスキップ")
end
````

````

計算の速さ [MLUPS]。CPU は 4 スレッド
  バックエンド  精度     格子    寸法          PhaseField   法線1つ前   ScalarField
  CPU           Float32  D2Q9    1000×1000          190        225        218
  CPU           Float32  D2Q5    1000×1000          175        187        792
  CPU           Float32  D3Q19   120×120×120         67         84         84
  CPU           Float32  D3Q7    120×120×120         89         92        552
  CPU           Float64  D2Q9    1000×1000           95         99        199
  CPU           Float64  D2Q5    1000×1000          164        168        382
  CPU           Float64  D3Q19   120×120×120         31         34         56
  CPU           Float64  D3Q7    120×120×120         84         87        254
  Metal         Float32  D2Q9    2000×2000          700        668       1085
  Metal         Float32  D2Q5    2000×2000         1125       1061       1816
  Metal         Float32  D3Q19   200×200×200        234        235        528
  Metal         Float32  D3Q7    200×200×200        813        803       1313

````

読み方:
- D2Q9 / D3Q19 の `PhaseField` は、同じ格子の `ScalarField` の 0.45 から 0.9 倍の速さ(カーネルが
  2つで、勾配のために隣の `φ` を読む)。D2Q5 / D3Q7 は、CPU では `ScalarField` との差が大きい
  (0.2 から 0.45 倍。勾配を D2Q9 / D3Q19 の差分で求めるぶんが効く)
- 法線を1つ前の時刻から求める変種は、CPU で 0〜3割速いだけで、Metal では差が無い
- この表は固体節点の無い領域。固体節点があると勾配の折り返しの分岐が入り、CPU の単精度の D2Q9 で
  約半分の速さになった(別に測った値: 187 → 81 MLUPS。固体節点が無ければ分岐の無い形を使う)

## まとめ: `W` と `M` の選び方

- `W = 4` を標準にする。`W = 5` ははみ出しが2桁減るが細い形が消えやすい。`W = 3` は細い形が
  残りやすいが、はみ出しが 1e-3 程度。`W = 2` は使えない
- 解像したい形の最小の幅は `2.5 W` 以上にする(Zalesak の切り欠き)
- `M = 0.005` から `0.02`(`U = 0.05`、`W = 4` で `Pe = U W / M` が 10 から 40)。`M ≥ 0.05` は
  角が丸まり、細い帯が早くちぎれ、並進でも誤差がたまる。`M ≤ 0.002` は引き伸ばされる界面で
  誤差とはみ出しが増え、`M = 0.0005` は発散した
- 衝突は BGK。格子は D2Q9 / D3Q19(分布も差分も)
- `|u| ≲ 0.1`

## 制約

- 流体への反作用(表面張力、密度差)は無い。接触角は 90° だけ
- 界面幅より細い形(膜、帯、角)は表せない。拡散して消え、その分の `φ` は近くの界面に移る
- `φ` は 0 と 1 の間に厳密には収まらない(上の指針の範囲で 1e-3 以下)
- 平衡分布に入れた鋭くする流束の時間変化によるとみられる誤差(`M` とともに増える)は補正していない
- 速度が時間とともに変わるとき、連成は時間について1次(流体の1ステップ後の速度で界面を進める)
- 固体節点との間は bounce-back なので、斜めの速度を持つ格子では、壁に沿った流束もわずかに妨げる

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

