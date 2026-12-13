# Boussinesq 近似の熱対流: 差温キャビティ(issue #101)

節点ごとの外力(`force` に配列、`set_force!`)と `ScalarField` を組んで、浮力で駆動される流れを解く。
題材は de Vahl Davis の差温キャビティ: 正方形の容器の左の壁を高温 `T_h`、右の壁を低温 `T_c` に保ち、
上下の壁は断熱。Prandtl 数 `Pr = ν/κ = 0.71`、Rayleigh 数 `Ra = g β ΔT H³ / (ν κ)`。

浮力は Boussinesq 近似で `F_y = ρ₀ g β (T - T_m)`(`ρ₀ = 1`、`T_m = (T_h + T_c)/2`)。毎ステップ、
スカラー場(温度)から外力の配列を作り直して `set_force!` で入れる。

## 参照値

壁の平均 Nusselt 数。de Vahl Davis (1983) の値と、より細かい格子の Hortmann et al. (1990) の値を、
両者を並べた表(Fischer らの spectral element の報告、arXiv:physics/0305049 の Table 1)で照合した:

| Ra   | de Vahl Davis | Hortmann et al. |
|------|---------------|-----------------|
| 10⁴  | 2.243         | 2.245           |
| 10⁵  | 4.519         | 4.522           |

Ra = 10³ の 1.118 は記憶による、未照合(上の表には Ra = 10³ が無い)。

## 温度の境界条件

`ScalarField` の固体節点との間は halfway bounce-back で、流束ゼロ(断熱)にしかならない。温度を
与える境界条件(Dirichlet)はまだ無い。そこでこのノートでは、各ステップの直前に、高温・低温の壁に
接する節点の、壁へ向かう分布をその場で書き換えて anti-bounce-back にする:

    g_q(x_f, t+1) = -g*_q̄(x_f, t) + 2 w_q T_w

(`q` は壁から入ってくる向き、`q̄` はその逆。重みを引いた形 `h = g - w φ₀` では
`h_q = -h*_q̄ + 2 w_q (T_w - φ₀)`。)halfway bounce-back は入ってくる分布として `h*_q̄(x_f)` を
そのまま使うので、その場所を `-h*_q̄ + 2 w_q (T_w - φ₀)` に置き換えればよい。この場所を読むのは
`x_f` 自身だけ(下流は固体節点)。壁の位置は流体の壁と同じ、固体節点と流体節点の中間になる。
`field.g`(内部の配列)を直接書き換えるので、ライブラリの API としての温度境界条件は今後の課題。

壁の熱流束も同じ分布から求める: 壁の面を横切る正味の流束は `g_in - g*_out = 2 (w T_w - g*_out)`。
平均 Nusselt 数は `Nu = Σ_j (流束) / (κ ΔT)`(熱伝導だけなら 1)。

````julia
using LatticeBoltzmann
using Printf
````

D2Q5 の +x 方向と -x 方向の番号

````julia
const LAT5 = D2Q5()
const QPX = findfirst(c -> c == LatticeBoltzmann.SVector(1, 0), velocities(LAT5))
const QMX = findfirst(c -> c == LatticeBoltzmann.SVector(-1, 0), velocities(LAT5))
const W5 = weights(LAT5, Float64)
````

````
(0.3333333333333333, 0.16666666666666666, 0.16666666666666666, 0.16666666666666666, 0.16666666666666666)
````

高温の壁(左、i = 1 の固体節点)に接する節点 i = 2 の、壁へ向かう分布(-x 方向)と、
低温の壁(右、i = H + 2)に接する節点 i = H + 1 の、壁へ向かう分布(+x 方向)を書き換える。
書き換える前の分布から壁の熱流束(流体へ入る向きを正)も求めて返す。

````julia
function dirichlet_walls!(field, H, Th, Tc)
    g, φ0 = field.g, field.reference
    flux_hot, flux_cold = 0.0, 0.0
    for j in 2:H+1
        out = g[2, j, QMX]                              # 高温の壁へ向かう(重みを引いた形)
        flux_hot += 2 * (W5[QMX] * (Th - φ0) - out)
        g[2, j, QMX] = -out + 2 * W5[QMX] * (Th - φ0)
        out = g[H+1, j, QPX]                            # 低温の壁へ向かう
        flux_cold += 2 * (W5[QPX] * (Tc - φ0) - out)
        g[H+1, j, QPX] = -out + 2 * W5[QPX] * (Tc - φ0)
    end
    return flux_hot, -flux_cold                         # 低温の壁は流体から出ていく向きを正にする
end
````

````
dirichlet_walls! (generic function with 1 method)
````

1つの Ra、壁の間の節点数 H について定常まで進め、両側の壁の平均 Nusselt 数と、最大の速度を返す。
速度の目安 `U₀ = sqrt(g β ΔT H)` を 0.1 に固定して `ν` を決める(`ν = U₀ H sqrt(Pr/Ra)`)。
定常の判定は、1000 ステップでの Nusselt 数の変化が 1e-7 未満。

````julia
function cavity(Ra, H; Pr = 0.71, U0 = 0.1, T = Float64, maxsteps = 2_000_000, verbose = false)
    Th, Tc = 1.0, 0.0
    Tm, ΔT = (Th + Tc) / 2, Th - Tc
    ν = U0 * H * sqrt(Pr / Ra)
    κ = ν / Pr
    gβ = Ra * ν * κ / (ΔT * H^3)
    N = H + 2
    wall = (i, j) -> i == 1 || i == N || j == 1 || j == N
    # 初期の温度は熱伝導の解(壁は i = 1.5 と i = H + 1.5)
    T0(i, j) = Th - ΔT * (i - 1.5) / H
    F = zeros(T, N, N, 2)
    F[:, :, 2] .= [wall(i, j) ? 0.0 : gβ * (T0(i, j) - Tm) for i in 1:N, j in 1:N]
    sim = Simulation(D2Q9(), (N, N); T, collision = TRT(ν = ν), solid = wall, force = F)
    field = ScalarField(sim; κ, Λ = 3 / 16, lattice = LAT5, initial = T0, reference = Tm)
    Nu_old, Nu, n = Inf, (0.0, 0.0), 0
    while n < maxsteps
        for _ in 1:1000
            φ = scalar(field)
            @. F[:, :, 2] = gβ * (φ - Tm)
            set_force!(sim, F)
            step!(sim)
            fl = dirichlet_walls!(field, H, Th, Tc)
            Nu = fl ./ (κ * ΔT)
            step!(field, sim)
        end
        n += 1000
        verbose && n % 20000 == 0 && @printf("  step %7d  Nu = %.6f %.6f\n", n, Nu...)
        abs(Nu[1] - Nu_old) < 1e-7 && break
        Nu_old = Nu[1]
    end
    # de Vahl Davis の表と同じく、u の最大は鉛直の中心線 x = 1/2 の上、v の最大は水平の中心線 y = 1/2 の
    # 上で取り、`κ/H` で無次元化する。中心線は節点 H/2 + 1 と H/2 + 2 の中間なので、2つの平均を取る
    # (節点の値の最大で、中心線に沿った補間はしない)
    u = velocity(sim)
    c = H ÷ 2 + 1
    umax = maximum(abs, (u[c, :, 1] .+ u[c+1, :, 1]) ./ 2) * H / κ
    vmax = maximum(abs, (u[:, c, 2] .+ u[:, c+1, 2]) ./ 2) * H / κ
    return (; Nu_hot = Nu[1], Nu_cold = Nu[2], umax, vmax, steps = n, ν, κ)
end
````

````
cavity (generic function with 1 method)
````

## 結果

de Vahl Davis の表の速度の最大値(無次元 `u H/κ`、中心線の上)は、記憶による、未照合の値として
Ra = 10³ で u_max ≈ 3.65、v_max ≈ 3.70、Ra = 10⁴ で 16.18、19.62、Ra = 10⁵ で 34.73、68.59。

````julia
println("差温キャビティ(Pr = 0.71、D2Q9 TRT + D2Q5 TRT、Float64)")
println("   Ra      H     Nu(高温)  Nu(低温)  u_max   v_max   steps    ν")
results = Dict{Tuple{Float64,Int},Any}()
for (Ra, Hs) in ((1e3, (32, 64)), (1e4, (32, 64, 128)), (1e5, (64, 128)))
    for H in Hs
        res = cavity(Ra, H)
        results[(Ra, H)] = res
        @printf("  %.0e  %4d   %.4f    %.4f   %6.2f  %6.2f  %7d  %.4f\n", Ra, H, res.Nu_hot, res.Nu_cold,
                res.umax, res.vmax, res.steps, res.ν)
    end
end
````

````
差温キャビティ(Pr = 0.71、D2Q9 TRT + D2Q5 TRT、Float64)
   Ra      H     Nu(高温)  Nu(低温)  u_max   v_max   steps    ν
  1e+03    32   1.1180    1.1180     3.63    3.69     7000  0.0853
  1e+03    64   1.1177    1.1177     3.64    3.70    14000  0.1705
  1e+04    32   2.2540    2.2540    16.18   19.53    18000  0.0270
  1e+04    64   2.2465    2.2465    16.18   19.63    21000  0.0539
  1e+04   128   2.2446    2.2446    16.19   19.64    42000  0.1079
  1e+05    64   4.5390    4.5390    34.79   68.52    61000  0.0171
  1e+05   128   4.5250    4.5250    34.76   68.70   103000  0.0341

````

格子を細かくしたときの Nusselt 数の収束(Ra = 10⁴)。2次収束なら、差の比がおよそ 4。

````julia
r32, r64, r128 = (results[(1e4, H)].Nu_hot for H in (32, 64, 128))
@printf("\nRa = 1e4: Nu(32) - Nu(64) = %.2e, Nu(64) - Nu(128) = %.2e, 比 = %.2f, Richardson 外挿 = %.4f\n",
        r32 - r64, r64 - r128, (r32 - r64) / (r64 - r128), r128 + (r128 - r64) / 3)
````

````

Ra = 1e4: Nu(32) - Nu(64) = 7.54e-03, Nu(64) - Nu(128) = 1.89e-03, 比 = 3.98, Richardson 外挿 = 2.2440

````

参照値との比較(最も細かい格子)

````julia
for (Ra, H, dvd, hort) in ((1e4, 128, 2.243, 2.245), (1e5, 128, 4.519, 4.522))
    Nu = results[(Ra, H)].Nu_hot
    @printf("Ra = %.0e, H = %d: Nu = %.4f, de Vahl Davis との差 %+.2f%%, Hortmann et al. との差 %+.2f%%\n",
            Ra, H, Nu, 100 * (Nu / dvd - 1), 100 * (Nu / hort - 1))
end
````

````
Ra = 1e+04, H = 128: Nu = 2.2446, de Vahl Davis との差 +0.07%, Hortmann et al. との差 -0.02%
Ra = 1e+05, H = 128: Nu = 4.5250, de Vahl Davis との差 +0.13%, Hortmann et al. との差 +0.07%

````

読み方:

- 両側の壁の Nusselt 数は一致する(定常で、熱が保存している)。
- Ra = 10⁴ では格子を倍にするたびに差が 1/4 になり(2次収束)、Richardson 外挿は de Vahl Davis の 2.243 と
  Hortmann et al. の 2.245 の間に入る。
- Ra = 10⁵ の H = 128 は Hortmann et al. の値と 0.1% 以内。
- Ra = 10³ の 1.118(記憶による、未照合)とも合う。
- 中心線上の速度の最大は、記憶による値(未照合)と 0.5% 以内で合う(H = 128)。

浮力を毎ステップ配列で作り直して `set_force!` で入れる使い方で、温度と流れの双方向の連成が正しく
解けている。温度の Dirichlet 境界はこのノートで分布を書き換えて入れたもので、`ScalarField` の機能では
ない(今後の課題)。

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

