# 気液二相流: 圧力・速度ベースの流体LBEと表面張力

気液二相流(issue #39)の後半。界面を運ぶ conservative Allen-Cahn の `PhaseField`
(scripts/16_phase_field.jl)に、流体への反作用を足した `TwoPhase` を検証する(issue #41)。

流体は、密度が `φ` とともに変わる非圧縮の Navier-Stokes 方程式

    ρ (∂u/∂t + u·∇u) = -∇p + ∇·[μ (∇u + ∇uᵀ)] + F_s + ρ g,   ρ = ρ₀ + φ (ρ₁ - ρ₀)

を、Fakhari, Mitchell, Leonardi & Bolster, Phys. Rev. E 96, 053301 (2017) の圧力・速度ベースの
LBE で解く。分布のモーメントは密度で割った圧力 `p* = p/(ρ c_s²)` と速度 `u` で、密度は分布に
入らない(密度比が大きくても分布の大きさが相によって変わらない)。密度の勾配から出る項は力に回す:

    F = μ_φ ∇φ + ρ g - p* c_s² ∇ρ + ν [∇u + ∇uᵀ]·∇ρ
    μ_φ = 4β φ(φ-1)(φ-1/2) - κ ∇²φ,   β = 12σ/W,   κ = 3σW/2

`step!(tp)` 1回で、界面の streaming(`φⁿ⁺¹`)、流体(`φⁿ⁺¹` から密度・粘性・力を決めて `uⁿ⁺¹`)、
界面の衝突(`φⁿ⁺¹` と `uⁿ⁺¹`)の順に進む。

断りのない限り Float64、D2Q9、`W = 4`、`M = 0.02`、衝突は regularized、粘性の補間は `:dynamic`
(どちらも既定)。同じマシンで他の計算も走っているので、速さは目安。

````julia
using LatticeBoltzmann
using LatticeBoltzmann: KA
using Printf
````

## 道具

````julia
speed(u) = sqrt.(dropdims(sum(abs2, u; dims = ndims(u)); dims = ndims(u)))
````

````
speed (generic function with 1 method)
````

## 1. 静止した液滴: Laplace 則と spurious current

周期領域の中央に半径 `R` の円(3次元では球)を置いて、釣り合うまで進める。内外の圧力差は
2次元で `σ/R`、3次元で `2σ/R` になるはず。圧力は中心と領域の隅で測る。残る流れ(spurious
current)は、格子単位の最大値 `|u|max` と、毛管数の形 `Ca = μ |u|max / σ`(`μ` は2つの相の
大きいほう)で見る。

````julia
function static_droplet(; N = 96, R = 24, σ = 1e-3, W = 4, M = 0.02, ρ = (1, 1), ν = (0.1, 0.1),
                        nsteps = 20000, T = Float64, lattice = D2Q9(), backend = CPU(), kwargs...)
    D = spacedim(lattice)
    x0 = ntuple(_ -> N / 2 + 0.5, D)
    tp = TwoPhase(lattice, ntuple(_ -> N, D); density = ρ, viscosity = ν, surface_tension = σ, width = W,
                  mobility = M, T, backend,
                  phase = (I...) -> interface_profile(R - sqrt(sum(abs2, I .- x0)), W), kwargs...)
    φ0 = scalar(tp)
    step!(tp, nsteps)
    φ, p, u = scalar(tp), pressure(tp), speed(velocity(tp))
    c = CartesianIndex(ntuple(_ -> N ÷ 2, D))
    Δp = p[c] - p[CartesianIndex(ntuple(_ -> 1, D))]
    exact = (D - 1) * σ / R
    μmax = max(ρ[1] * ν[1], ρ[2] * ν[2])
    return (; Δp, exact, err = Δp / exact - 1, umax = maximum(u), Ca = maximum(u) * μmax / σ,
            mass = sum(Float64, φ) / sum(Float64, φ0) - 1, finite = all(isfinite, u), tp)
end

println("静止した液滴(N = 96、20000 ステップ、ν = 0.1)")
println("  密度比   σ        R    Δp / (σ/R) - 1   |u|max      Ca          総量の変化")
for ρ in ((1, 1), (10, 1), (1000, 1)), σ in (1e-3, 1e-2), R in (12, 18, 24)
    r = static_droplet(; ρ, σ, R)
    @printf("  %-6d   %.0e   %2d   %+.4f          %.2e    %.2e    %+.1e\n", ρ[1], σ, R, r.err, r.umax, r.Ca,
            r.mass)
end
````

````
静止した液滴(N = 96、20000 ステップ、ν = 0.1)
  密度比   σ        R    Δp / (σ/R) - 1   |u|max      Ca          総量の変化
  1        1e-03   12   -0.0608          2.20e-06    2.20e-04    -3.3e-16
  1        1e-03   18   -0.0668          1.88e-06    1.88e-04    +8.9e-16
  1        1e-03   24   -0.0689          1.84e-06    1.84e-04    +0.0e+00
  1        1e-02   12   -0.0608          2.05e-05    2.05e-04    +0.0e+00
  1        1e-02   18   -0.0669          1.78e-05    1.78e-04    +1.3e-15
  1        1e-02   24   -0.0682          1.78e-05    1.78e-04    -3.3e-16
  10       1e-03   12   -0.0347          5.09e-07    5.09e-04    +8.9e-16
  10       1e-03   18   -0.0305          4.14e-07    4.14e-04    +4.4e-16
  10       1e-03   24   -0.0222          3.75e-07    3.75e-04    +0.0e+00
  10       1e-02   12   -0.0347          4.91e-06    4.91e-04    -6.7e-16
  10       1e-02   18   -0.0306          4.08e-06    4.08e-04    +2.2e-16
  10       1e-02   24   -0.0223          3.65e-06    3.65e-04    -2.2e-16
  1000     1e-03   12   -0.0254          8.36e-09    8.36e-04    +2.2e-16
  1000     1e-03   18   -0.0180          7.06e-09    7.06e-04    -6.7e-16
  1000     1e-03   24   -0.0072          5.95e-09    5.95e-04    +4.4e-16
  1000     1e-02   12   -0.0254          8.28e-08    8.28e-04    +6.7e-16
  1000     1e-02   18   -0.0180          7.03e-08    7.03e-04    +2.2e-16
  1000     1e-02   24   -0.0072          5.92e-08    5.92e-04    -6.7e-16

````

界面幅への依存。

````julia
println("界面幅への依存(N = 128、R = 24)")
println("  密度比   W   Δp / (σ/R) - 1   -16/(15 W²)   |u|max      Ca")
for ρ in ((1, 1), (1000, 1)), W in (3, 4, 5, 6, 8)
    r = static_droplet(; ρ, W, N = 128)
    @printf("  %-6d   %d   %+.4f          %+.4f       %.2e    %.2e\n", ρ[1], W, r.err, -16 / (15 * W^2), r.umax,
            r.Ca)
end
````

````
界面幅への依存(N = 128、R = 24)
  密度比   W   Δp / (σ/R) - 1   -16/(15 W²)   |u|max      Ca
  1        3   -0.1131          -0.1185       6.32e-06    6.32e-04
  1        4   -0.0705          -0.0667       1.87e-06    1.87e-04
  1        5   -0.0460          -0.0427       7.72e-07    7.72e-05
  1        6   -0.0306          -0.0296       3.89e-07    3.89e-05
  1        8   -0.0119          -0.0167       1.64e-07    1.64e-05
  1000     3   +0.0769          -0.1185       3.97e-08    3.97e-03
  1000     4   -0.0073          -0.0667       5.95e-09    5.95e-04
  1000     5   -0.0183          -0.0427       1.86e-09    1.86e-04
  1000     6   -0.0157          -0.0296       8.04e-10    8.04e-05
  1000     8   -0.0053          -0.0167       2.73e-10    2.73e-05

````

読み方は最後の節にまとめる。密度比 1 の圧力差の不足は `∇φ` の差分の誤差で、幅 `W` の tanh 形を
中心差分すると、表面張力にあたる積分 `κ ∫ (dφ/dn)² dn` が `1 - 16/(15 W²)` 倍になることに対応する
(表の3列目)。

衝突の種類と、3次元(球、`2σ/R`)。

````julia
println("衝突の種類(R = 24、密度比 1000)と3次元(D3Q19、N = 48、R = 12、5000 ステップ)")
for collision in (:regularized, :trt, :bgk)
    r = static_droplet(; ρ = (1000, 1), collision)
    @printf("  2D %-12s  Δp 誤差 %s   |u|max %.2e\n", collision, r.finite ? @sprintf("%+.4f", r.err) : "発散",
            r.umax)
end
for ρ in ((1, 1), (1000, 1))
    r = static_droplet(; ρ, lattice = D3Q19(), N = 48, R = 12, nsteps = 5000)
    @printf("  3D 密度比 %-5d       Δp / (2σ/R) - 1 = %+.4f   |u|max %.2e   Ca %.2e\n", ρ[1], r.err, r.umax, r.Ca)
end
````

````
衝突の種類(R = 24、密度比 1000)と3次元(D3Q19、N = 48、R = 12、5000 ステップ)
  2D regularized   Δp 誤差 -0.0072   |u|max 5.95e-09
  2D trt           Δp 誤差 -0.0071   |u|max 6.41e-09
  2D bgk           Δp 誤差 -0.0071   |u|max 6.45e-09
  3D 密度比 1           Δp / (2σ/R) - 1 = -0.0606   |u|max 1.76e-06   Ca 1.76e-04
  3D 密度比 1000        Δp / (2σ/R) - 1 = -0.0384   |u|max 7.73e-09   Ca 7.73e-04

````

## 2. 層状の二相 Poiseuille 流れ

平行平板の間に2つの流体を層状に置き(下が `φ = 1`)、一様な体積力 `G`(圧力勾配)で流す。
鋭い界面の解析解と比べる。壁は y = ±h、界面は y = 0、粘性係数は下が `μ₁`、上が `μ₀`。
定常解は粘性係数 `μ = ρν` だけで決まる。

````julia
function layered_exact(y, h, G, μ1, μ0)
    μ = y < 0 ? μ1 : μ0
    return G * h^2 / (2μ) * (-(y / h)^2 - (y / h) * (μ0 - μ1) / (μ0 + μ1) + 2μ / (μ0 + μ1))
end

function layered_poiseuille(; H = 64, ρ = (1, 1), ν = (0.1, 0.1), W = 4, M = 0.02, σ = 1e-3, U = 1e-3,
                            interpolation = :harmonic, T = Float64, tol = 1e-6, maxsteps = 2_000_000,
                            backend = CPU(), kwargs...)
    n, h = H + 2, H / 2
    μ1, μ0 = ρ[1] * ν[1], ρ[2] * ν[2]
    y(j) = j - 1.5 - h
    # 界面での速度(解析解)が U になる駆動力
    G = U * (μ0 + μ1) / h^2
    tp = TwoPhase(D2Q9(), (4, n); density = ρ, viscosity = ν, surface_tension = σ, width = W, mobility = M,
                  interpolation, T, backend, force = (G, 0),
                  solid = (i, j) -> j == 1 || j == n, phase = (i, j) -> interface_profile(-y(j), W), kwargs...)
    exact = [layered_exact(y(j), h, G, μ1, μ0) for j in 2:n-1]
    prev = zeros(H)
    # 2000 ステップごとの変化が tol 以下になるまで進める
    while tp.nsteps < maxsteps
        step!(tp, 2000)
        u = velocity(tp)[1, 2:n-1, 1]
        all(isfinite, u) || break
        change = maximum(abs, u .- prev) / maximum(abs, u)
        prev = u
        change < tol && break
    end
    u = velocity(tp)[1, 2:n-1, 1]
    return (; l2 = sqrt(sum(abs2, u .- exact) / sum(abs2, exact)), linf = maximum(abs, u .- exact) / maximum(exact),
            u, exact, nsteps = tp.nsteps, finite = all(isfinite, u), tp)
end
````

````
layered_poiseuille (generic function with 1 method)
````

### 粘性の補間

界面の中の粘性の決め方を比べる(H = 64)。`:harmonic` は粘性係数 `μ` の逆数を `φ` で線形に補間、
`:dynamic` は `μ` を線形、`:kinematic` は動粘性係数 `ν`(緩和時間)を線形、`:kinematic_harmonic` は
`ν` の逆数を線形。

````julia
const LAYERED_CASES = (((1, 1), (0.1, 0.01)), ((1, 1), (1.0, 0.01)), ((1, 1), (1.0, 0.001)),
                       ((10, 1), (0.1, 0.1)), ((100, 1), (0.1, 0.1)), ((1000, 1), (0.1, 0.1)),
                       ((1000, 1), (0.01, 0.15)))

println("層状 Poiseuille: 解析解との L2 誤差(H = 64)")
println("  密度 (ρ₁, ρ₀)   動粘性 (ν₁, ν₀)   μ₁/μ₀    harmonic   dynamic    kinematic  kinematic_harmonic")
for (ρ, ν) in LAYERED_CASES
    @printf("  %-14s  %-16s  %-7.4g", ρ, ν, ρ[1] * ν[1] / (ρ[2] * ν[2]))
    for interpolation in (:harmonic, :dynamic, :kinematic, :kinematic_harmonic)
        r = layered_poiseuille(; ρ, ν, interpolation)
        @printf("  %s", r.finite ? @sprintf("%.2e", r.l2) : "発散    ")
    end
    println()
end
````

````
層状 Poiseuille: 解析解との L2 誤差(H = 64)
  密度 (ρ₁, ρ₀)   動粘性 (ν₁, ν₀)   μ₁/μ₀    harmonic   dynamic    kinematic  kinematic_harmonic
  (1, 1)          (0.1, 0.01)       10       1.25e-02  7.56e-02  7.56e-02  1.25e-02
  (1, 1)          (1.0, 0.01)       100      2.54e-02  3.30e-01  3.30e-01  2.54e-02
  (1, 1)          (1.0, 0.001)      1000     2.73e-02  5.02e-01  5.02e-01  2.73e-02
  (10, 1)         (0.1, 0.1)        10       1.18e-02  7.81e-02  7.81e-02  7.81e-02
  (100, 1)        (0.1, 0.1)        100      2.08e-02  3.37e-01  3.37e-01  3.37e-01
  (1000, 1)       (0.1, 0.1)        1000     3.09e-02  5.07e-01  5.07e-01  5.07e-01
  (1000, 1)       (0.01, 0.15)      66.67    3.25e-02  3.07e-01  4.62e-01  4.52e-01

````

界面に平行なせん断では、応力 `μ du/dy` が界面を挟んで連続なので、速度の跳びは `∫ dy/μ` で決まる。
`1/μ` を `φ` で線形に補間する `:harmonic` は、この積分が鋭い界面と同じになる(tanh 形は界面の両側で
対称)。他の補間は、界面幅のぶん粘性の大きい層が厚くなったのと同じになる。

### 格子収束

界面幅 `W = 4` を固定して流路の幅 `H` を増やす(界面の相対的な厚さ `W/H` を減らす)。

````julia
println("格子収束(L2 誤差)")
println("  密度       動粘性          補間        H = 32     64         128        256")
for (ρ, ν) in (((1, 1), (1.0, 0.01)), ((1000, 1), (0.1, 0.1)), ((1000, 1), (0.01, 0.15))),
    interpolation in (:harmonic, :dynamic)

    @printf("  %-9s  %-14s  %-9s", ρ, ν, interpolation)
    for H in (32, 64, 128, 256)
        @printf("  %.2e", layered_poiseuille(; ρ, ν, interpolation, H).l2)
    end
    println()
end
````

````
格子収束(L2 誤差)
  密度       動粘性          補間        H = 32     64         128        256
  (1, 1)     (1.0, 0.01)     harmonic   7.96e-02  2.54e-02  8.37e-03  2.82e-03
  (1, 1)     (1.0, 0.01)     dynamic    5.37e-01  3.30e-01  1.82e-01  9.56e-02
  (1000, 1)  (0.1, 0.1)      harmonic   7.85e-02  3.09e-02  2.68e-02  1.75e-02
  (1000, 1)  (0.1, 0.1)      dynamic    7.75e-01  5.07e-01  2.89e-01  1.54e-01
  (1000, 1)  (0.01, 0.15)    harmonic   6.74e-02  3.25e-02  3.56e-02  3.50e-02
  (1000, 1)  (0.01, 0.15)    dynamic    4.80e-01  3.07e-01  1.78e-01  1.05e-01

````

### 密度の勾配の求め方

粘性の補正 `F_μ/ρ = ν [∇u + ∇uᵀ]·∇ρ/ρ` の `∇ρ/ρ` には `ln ρ` の差分を使う(`density_gradient = :log`、
既定)。論文の形 `(ρ₁ - ρ₀)∇φ/ρ`(`:linear`)は、密度比が大きいと界面の軽い側の裾で過大になる:
裾の密度は指数関数 `e^(4x/W)` で、その中心差分を自分の値で割ると `sinh(4/W)`(`W = 4` で本来の
1.18 倍)。1行目は2つの相の粘性係数が等しい場合(`μ₁ = μ₀`)で、解は単相の放物線。誤差はすべて
密度勾配の項から来る。

````julia
println("密度勾配の求め方(:harmonic、L2 誤差)")
println("  密度       動粘性          H     log        linear")
for (ρ, ν, H) in (((100, 1), (0.005, 0.5), 64), ((100, 1), (0.1, 0.1), 64), ((100, 1), (0.1, 0.1), 128),
                  ((1000, 1), (0.01, 0.15), 64))
    @printf("  %-9s  %-14s  %-4d  %.2e   %.2e\n", ρ, ν, H,
            layered_poiseuille(; ρ, ν, H, density_gradient = :log).l2,
            layered_poiseuille(; ρ, ν, H, density_gradient = :linear).l2)
end
````

````
密度勾配の求め方(:harmonic、L2 誤差)
  密度       動粘性          H     log        linear
  (100, 1)   (0.005, 0.5)    64    1.83e-02   6.09e-02
  (100, 1)   (0.1, 0.1)      64    2.08e-02   8.59e-02
  (100, 1)   (0.1, 0.1)      128   9.90e-03   6.44e-02
  (1000, 1)  (0.01, 0.15)    64    3.25e-02   2.05e-01

````

## 3. 液滴の対角方向の並進

一様な流れ `U (1, 1)` の周期領域で、半径 `N/4` の液滴を1周させる。速度は一様なまま、形と質量が
保たれるはず。
- 形: 1周後の `φ` と初期値の差の L2(`sqrt(Σ(φ - φ₀)² / Σφ₀²)`)
- 速度: `max|u - U| / U`
- 総量: `Σφ` の相対変化(質量 `Σρ` も同じだけ変わる)

````julia
function droplet_translation(; N = 128, R = N / 4, U = 0.02, ρ = (1, 1), ν = (0.1, 0.1), σ = 1e-3, W = 4,
                             M = 0.02, laps = 1, T = Float64, backend = CPU(), kwargs...)
    x0 = (N / 2 + 0.5, N / 2 + 0.5)
    tp = TwoPhase(D2Q9(), (N, N); density = ρ, viscosity = ν, surface_tension = σ, width = W, mobility = M,
                  T, backend, velocity = (U, U),
                  phase = (i, j) -> interface_profile(R - hypot(i - x0[1], j - x0[2]), W), kwargs...)
    φ0 = scalar(tp)
    nsteps = round(Int, laps * N / U)
    step!(tp, nsteps)
    φ, u = scalar(tp), velocity(tp)
    return (; l2 = sqrt(sum(abs2, φ .- φ0) / sum(abs2, φ0)), mass = sum(Float64, φ) / sum(Float64, φ0) - 1,
            du = maximum(abs, u .- U) / U, bounds = (minimum(φ), maximum(φ) - 1),
            finite = all(isfinite, u), nsteps, tp)
end

println("液滴の並進(U = 0.02 × (1, 1)、1周)")
println("  密度比   N     形の L2    max|u-U|/U   総量の変化   φ のはみ出し(下 / 上)")
for ρ in ((1, 1), (10, 1), (1000, 1)), N in (64, 128)
    r = droplet_translation(; ρ, N)
    @printf("  %-6d   %-3d   %.2e   %.2e     %+.1e     %+.1e / %+.1e\n", ρ[1], N, r.l2, r.du, r.mass, r.bounds...)
end
````

````
液滴の並進(U = 0.02 × (1, 1)、1周)
  密度比   N     形の L2    max|u-U|/U   総量の変化   φ のはみ出し(下 / 上)
  1        64    4.47e-03   5.84e-04     -1.1e-16     -3.9e-06 / +2.2e-06
  1        128   4.17e-03   7.15e-04     +0.0e+00     -4.5e-06 / -2.0e-06
  10       64    4.35e-03   2.73e-04     +4.4e-16     -3.9e-06 / +4.4e-06
  10       128   3.18e-03   2.51e-04     -3.3e-16     -4.6e-06 / +4.5e-06
  1000     64    4.18e-03   4.53e-06     +4.4e-16     -3.9e-06 / +4.0e-06
  1000     128   2.85e-03   3.65e-06     -5.6e-16     -4.7e-06 / +4.0e-06

````

形の誤差は、流体と連成しない `PhaseField` の値(scripts/16_phase_field.jl、N = 128、M = 0.05 で
1周目 4.2e-3)と同じ大きさで、ほとんどが動き出しの位置の遅れ。

速さ、表面張力、粘性、衝突の種類を変える(密度比 1000、N = 64、2周)。

````julia
println("条件を変えた並進(密度比 1000、N = 64、2周)")
for kw in ((;), (; U = 0.05), (; U = 0.1), (; U = 0.15), (; σ = 1e-4), (; σ = 1e-2), (; σ = 0.1), (; M = 0.002),
           (; M = 0.1), (; W = 3), (; W = 5), (; ν = (0.001, 0.015)), (; ν = (0.001, 0.001)), (; ρ = (1, 1000)),
           (; ρ = (10000, 1)), (; collision = :trt), (; collision = :bgk), (; collision = :bgk, ν = (0.01, 0.01)),
           (; interpolation = :harmonic), (; interpolation = :harmonic, ρ = (100, 1)))
    r = droplet_translation(; N = 64, ρ = (1000, 1), laps = 2, kw...)
    @printf("  %-45s %s\n", isempty(kw) ? "(既定)" : string(kw)[2:end-1],
            r.finite ? @sprintf("形 %.1e  速度 %.1e  はみ出し %.0e", r.l2, r.du, max(-r.bounds[1], r.bounds[2])) :
            "発散")
end
````

````
条件を変えた並進(密度比 1000、N = 64、2周)
  (既定)                                        形 4.2e-03  速度 8.4e-06  はみ出し 4e-06
  U = 0.05,                                     形 4.2e-03  速度 4.0e-06  はみ出し 2e-05
  U = 0.1,                                      形 4.6e-03  速度 3.2e-06  はみ出し 5e-05
  U = 0.15,                                     形 1.1e-02  速度 3.4e-06  はみ出し 2e-04
  σ = 0.0001,                                   形 4.2e-03  速度 8.4e-07  はみ出し 4e-06
  σ = 0.01,                                     形 4.3e-03  速度 8.4e-05  はみ出し 4e-06
  σ = 0.1,                                      形 8.6e-03  速度 8.3e-04  はみ出し 3e-06
  M = 0.002,                                    形 4.7e-03  速度 2.3e-05  はみ出し 9e-05
  M = 0.1,                                      形 7.0e-03  速度 1.1e-05  はみ出し -5e-13
  W = 3,                                        形 6.9e-03  速度 2.0e-05  はみ出し 3e-04
  W = 5,                                        形 3.0e-03  速度 5.0e-06  はみ出し 9e-09
  ν = (0.001, 0.015),                           形 4.2e-03  速度 8.8e-04  はみ出し 4e-06
  ν = (0.001, 0.001),                           形 2.3e-01  速度 2.0e+00  はみ出し 3e-05
  ρ = (1, 1000),                                形 4.2e-03  速度 8.4e-07  はみ出し 4e-06
  ρ = (10000, 1),                               形 4.2e-03  速度 8.5e-07  はみ出し 4e-06
  collision = :trt,                             形 4.2e-03  速度 8.4e-06  はみ出し 4e-06
  collision = :bgk,                             形 4.2e-03  速度 8.4e-06  はみ出し 4e-06
  collision = :bgk, ν = (0.01, 0.01)            発散
  interpolation = :harmonic,                    形 4.2e-03  速度 5.8e-03  はみ出し 4e-06
  interpolation = :harmonic, ρ = (100, 1)       形 4.3e-03  速度 1.3e-04  はみ出し 4e-06

````

## 4. Rayleigh-Taylor 不安定

標準の設定(He, Chen & Zhang, J. Comput. Phys. 152, 642 (1999) の系統): 幅 `L`、高さ `4L` の領域の
上半分に重い流体、Atwood 数 `At = (ρ_h - ρ_l)/(ρ_h + ρ_l) = 0.5`(密度比 3)、界面の初期の形は
`y = 2L + 0.1 L cos(2πx/L)`、上下は壁、左右は周期。`Re = L √(gL) / ν`、`√(gL) = 0.04`、両相の
動粘性係数は同じ。Péclet 数 `Pe = L √(gL) / M = 1000`。表面張力は、ゼロ(`Ca = μ_h √(gL) / σ = ∞`。
He ら (1999) の表面張力の無い計算に合わせたつもりだが、原論文は見ていない)と、`Ca = 0.26` の2通り。
領域・初期の界面・`At = 0.5`・`Re = 3000`・
`Pe = 1000`・`Ca = 0.26` は Fakhari ら (2017) の設定と同じ(著者最終稿の Sec. III B、式 (39)〜(45) で確認)。
ただし Fakhari らは粘性(μ)の比を 1 にしていて(`μ* = 1`)、ここでは動粘性係数を等しくしている
(μ の比は 3)。界面の幅も Fakhari らの `ξ = 5` に対してここでは `W = 4`。He ら (1999) の原論文の
設定は確かめていない(`docs/references.md`)。

泡(軽い流体の上端、x = 0)とスパイク(重い流体の下端、x = L/2)の高さを、時間 `t / √(L/g)` に
対して出す。時間の単位に `√(L/(g At))` を使う文献とは、時間を `√At = 0.707` 倍して比べる。

初期の圧力は静水圧にする(ゼロから始めると、重力で全体が縮む音波が出て、初期の成長が変わる)。

列 `col`(y 方向の φ の並び)で φ = 1/2 を横切る高さ(節点の添字、線形補間)。
`fromtop` なら上から、そうでなければ下から探す。

````julia
function crossing(col; fromtop = false)
    for j in (fromtop ? (length(col)-1:-1:1) : (1:length(col)-1))
        (col[j] - 0.5) * (col[j+1] - 0.5) <= 0 && col[j] != col[j+1] &&
            return j + (0.5 - col[j]) / (col[j+1] - col[j])
    end
    return NaN
end

function rayleigh_taylor(; L = 128, Re = 256, At = 0.5, Ca = 0.26, Pe = 1000, Ug = 0.04, W = 4, tmax = 5.0,
                         dt = 0.5, T = Float64, backend = CPU(), hydrostatic = true, kwargs...)
    ρh, ρl = (1 + At) / (1 - At), 1.0
    g = Ug^2 / L
    ν = Ug * L / Re
    σ = ρh * ν * Ug / Ca
    M = Ug * L / Pe
    ny = 4L + 2
    # 壁は j = 1 と j = ny の節点。流体の高さは y = j - 3/2(0 から 4L)、x = i - 1/2
    interface(i) = 2L + 0.1L * cospi(2 * (i - 0.5) / L)
    # 界面が平らな場合の静水圧(上端がゼロ)
    ρflat(j) = ρl + (ρh - ρl) * interface_profile((j - 1.5) - 2L, W)
    hydro = zeros(ny)
    hydrostatic && for j in ny-1:-1:1
        hydro[j] = hydro[j+1] + g * (ρflat(j) + ρflat(j + 1)) / 2
    end
    tp = TwoPhase(D2Q9(), (L, ny); density = (ρh, ρl), viscosity = (ν, ν), surface_tension = σ, width = W,
                  mobility = M, gravity = (0, -g), T, backend, solid = (i, j) -> j == 1 || j == ny,
                  pressure = (i, j) -> hydro[j],
                  phase = (i, j) -> interface_profile((j - 1.5) - interface(i), W), kwargs...)
    φ0 = scalar(tp)
    t0 = sqrt(L / g)             ## 時間の単位 √(L/g)
    rows = NamedTuple[]
    for k in 0:round(Int, tmax / dt)
        k > 0 && step!(tp, round(Int, k * dt * t0) - tp.nsteps)
        φ = scalar(tp)
        all(isfinite, φ) || break
        # 節点は x = i - 1/2 にあるので、x = 0 と x = L/2 を挟む2列の平均を取る。泡の上端は上から、
        # スパイクの下端は下から探す(巻き込まれた界面を拾わないように)
        bubble = (crossing(φ[1, 2:ny-1]; fromtop = true) + crossing(φ[L, 2:ny-1]; fromtop = true)) / 2 - 0.5
        spike = (crossing(φ[L÷2, 2:ny-1]) + crossing(φ[L÷2+1, 2:ny-1])) / 2 - 0.5
        push!(rows, (; t = k * dt, bubble = bubble / L, spike = spike / L,
                     mass = sum(Float64, φ) / sum(Float64, φ0) - 1,
                     umax = maximum(speed(velocity(tp))) / Ug, bounds = (minimum(φ), maximum(φ) - 1)))
    end
    return (; rows, tp, ν, σ, M, g)
end

function show_rayleigh_taylor(results, labels)
    println("  t/√(L/g)  ", join((@sprintf("%-26s", l) for l in labels), ""))
    println("            ", join(("泡 y/L    スパイク y/L    " for _ in labels), ""))
    for k in eachindex(results[1].rows)
        @printf("  %-8.1f", results[1].rows[k].t)
        for r in results
            k <= length(r.rows) ? @printf("  %.4f    %.4f          ", r.rows[k].bubble, r.rows[k].spike) :
            print("  発散                      ")
        end
        println()
    end
end

println("Rayleigh-Taylor 不安定(At = 0.5、Re = 256、表面張力なし)")
rt = [rayleigh_taylor(; L, Re = 256, Ca = Inf) for L in (64, 128)]
show_rayleigh_taylor(rt, ("L = 64", "L = 128"))
@printf("  L = 128: 総量の変化 %+.1e、φ のはみ出し %.1e、max|u|/√(gL) = %.2f\n", rt[2].rows[end].mass,
        maximum(x -> max(-x.bounds[1], x.bounds[2]), rt[2].rows), maximum(x -> x.umax, rt[2].rows))
````

````
Rayleigh-Taylor 不安定(At = 0.5、Re = 256、表面張力なし)
  t/√(L/g)  L = 64                    L = 128                   
            泡 y/L    スパイク y/L    泡 y/L    スパイク y/L    
  0.0       2.0998    1.9002            2.1000    1.9000          
  0.5       2.1276    1.8739            2.1291    1.8710          
  1.0       2.1971    1.7928            2.2009    1.7830          
  1.5       2.2868    1.6576            2.2940    1.6415          
  2.0       2.3816    1.4835            2.3906    1.4658          
  2.5       2.4745    1.2927            2.4840    1.2774          
  3.0       2.5653    1.1101            2.5751    1.0985          
  3.5       2.6560    0.9419            2.6661    0.9294          
  4.0       2.7474    0.7708            2.7579    0.7533          
  4.5       2.8403    0.5858            2.8509    0.5583          
  5.0       2.9355    0.3786            2.9455    0.3375          
  L = 128: 総量の変化 -1.1e-16、φ のはみ出し 4.0e-03、max|u|/√(gL) = 1.58

````

格子を細かくした計算と Re = 3000 は、GPU(Metal、Float32)があれば走らせる。

````julia
using Metal
const GPU_KW = Metal.functional() ? (; T = Float32, backend = MetalBackend()) : nothing

if GPU_KW !== nothing
    println("Rayleigh-Taylor 不安定(Metal Float32、L = 256)")
    rtg = [rayleigh_taylor(; L = 256, Re, Ca, GPU_KW...) for (Re, Ca) in ((256, Inf), (3000, Inf), (256, 0.26), (3000, 0.26))]
    show_rayleigh_taylor(rtg, ("Re = 256、σ = 0", "Re = 3000、σ = 0", "Re = 256、Ca = 0.26", "Re = 3000、Ca = 0.26"))
    @printf("  Re = 3000、Ca = 0.26: 総量の変化 %+.1e、φ のはみ出し %.1e、max|u|/√(gL) = %.2f\n", rtg[4].rows[end].mass,
            maximum(x -> max(-x.bounds[1], x.bounds[2]), rtg[4].rows), maximum(x -> x.umax, rtg[4].rows))
else
    println("  Metal は使えない環境なのでスキップ")
end
````

````
Rayleigh-Taylor 不安定(Metal Float32、L = 256)
  t/√(L/g)  Re = 256、σ = 0           Re = 3000、σ = 0          Re = 256、Ca = 0.26       Re = 3000、Ca = 0.26      
            泡 y/L    スパイク y/L    泡 y/L    スパイク y/L    泡 y/L    スパイク y/L    泡 y/L    スパイク y/L    
  0.0       2.1000    1.9000            2.1000    1.9000            2.1000    1.9000            2.1000    1.9000          
  0.5       2.1294    1.8694            2.1329    1.8664            2.1054    1.8950            2.1301    1.8694          
  1.0       2.2027    1.7785            2.2159    1.7607            2.1275    1.8701            2.2077    1.7718          
  1.5       2.2975    1.6352            2.3159    1.5978            2.1635    1.8297            2.3046    1.6164          
  2.0       2.3949    1.4597            2.4119    1.4154            2.2173    1.7674            2.3998    1.4369          
  2.5       2.4884    1.2729            2.5050    1.2417            2.2894    1.6764            2.4924    1.2629          
  3.0       2.5797    1.0952            2.5977    1.0737            2.3746    1.5537            2.5847    1.0944          
  3.5       2.6711    0.9253            2.6913    0.8964            2.4643    1.4024            2.6778    0.9163          
  4.0       2.7632    0.7462            2.7884    0.6959            2.5520    1.2338            2.7739    0.7134          
  4.5       2.8566    0.5467            2.8914    0.4532            2.6370    1.0675            2.8873    0.4661          
  5.0       2.9522    0.3213            2.9971    0.1545            2.7223    0.9203            3.0155    0.1548          
  Re = 3000、Ca = 0.26: 総量の変化 +2.0e-07、φ のはみ出し 2.6e-03、max|u|/√(gL) = 2.43

````

表面張力が無ければ、泡とスパイクの位置は Re にほとんどよらない(`t ≲ 3.5`)。`Ca = 0.26` を固定すると
`σ ∝ ν` なので、Re = 256 では表面張力が強く効いて成長が遅れる: 線形の成長率
`γ² = At g k - σ k³/(ρ_h + ρ_l)`(`k = 2π/L`)の2項が、`g/L` を単位に 3.14 と 2.79 になる
(Re = 3000 では 3.14 と 0.24)。

Re = 3000 では、後半に界面が巻き込まれてちぎれるので、泡とスパイクの位置は `t ≲ 4` までが目安。

文献との比較は最後の節に書く。

## 5. 2次元の上昇気泡

Hysing ら(Int. J. Numer. Meth. Fluids 60, 1259 (2009))のベンチマーク。幅 1、高さ 2 の領域の
底から 0.5 の高さに直径 0.5 の気泡を置く。上下は滑りなしの壁。左右は元の設定では滑りありの壁で、
ここでは周期にする(気泡が中央にあって流れが左右対称なら同じ)。

- ケース1: 密度比 10、粘性比 10、`Re = ρ₁ √(gD) D / μ₁ = 35`、`Eo = ρ₁ g D² / σ = 10`
- ケース2: 密度比 1000、粘性比 100、`Re = 35`、`Eo = 125`

文献の単位(長さ 2D = 1、g = 0.98)で、重心の高さ `y_c`、上昇速度 `V`、円形度(同じ面積の円の周長を
気泡の周長で割ったもの)を出す。周長は `Σ|∇φ|` で測る(tanh 形の界面では `∫|∇φ| dn = 1`)。

````julia
function rising_bubble(; N = 160, Ug = 0.005, ρratio = 10, νratio = 1, Re = 35, Eo = 10, W = 4, M = 0.02,
                       tmax = 3.0, dt = 0.1, T = Float64, backend = CPU(), p_offset = -1.5, kwargs...)
    D = N / 2                          ## 気泡の直径。領域は 2D × 4D
    g = Ug^2 / D
    ρ1, ρ0 = Float64(ρratio), 1.0      ## φ = 1 が液体、φ = 0 が気泡
    ν1 = Ug * D / Re
    σ = ρ1 * Ug^2 * D / Eo
    ny = 2N + 2
    c = (N / 2 + 0.5, N / 2 + 1.5)     ## 気泡の中心。底の壁から D の高さ
    # 初期の圧力は液体の静水圧。上端をゼロとした値に `p_offset`(領域の幅 N ぶんの静水圧 ρ₁ g N が単位)を
    # 足す。既定の -1.5 で、気泡の初期の高さがゼロになる(圧力の基準の選び方は9節)
    tp = TwoPhase(D2Q9(), (N, ny); density = (ρ1, ρ0), viscosity = (ν1, ν1 * νratio), surface_tension = σ,
                  width = W, mobility = M, gravity = (0, -g), T, backend,
                  pressure = (i, j) -> ρ1 * g * (ny - 0.5 - j + p_offset * N),
                  solid = (i, j) -> j == 1 || j == ny,
                  phase = (i, j) -> interface_profile(hypot(i - c[1], j - c[2]) - D / 2, W), kwargs...)
    # 文献の単位(長さ 2D = 1、g = 0.98)への換算。速度 √(gD) が 0.7、時間 D/√(gD) が 0.5/0.7 に
    # あたるので、文献の時間 1 は (D/Ug) × (0.7/0.5) ステップ
    tunit = (D / Ug) * (0.7 / 0.5)
    y = [j - 1.5 for i in 1:N, j in 1:ny]
    fluid = .!issolid(tp)
    rows = NamedTuple[]
    area0 = sum(Float64, (1 .- scalar(tp)) .* fluid)
    for k in 0:round(Int, tmax / dt)
        k > 0 && step!(tp, round(Int, k * dt * tunit) - tp.nsteps)
        φ, u = Float64.(scalar(tp)), Float64.(velocity(tp))
        all(isfinite, u) || break
        gas = (1 .- φ) .* fluid
        area = sum(gas)
        perimeter = sum(hypot((φ[mod1(i + 1, N), j] - φ[mod1(i - 1, N), j]) / 2, (φ[i, j+1] - φ[i, j-1]) / 2)
                        for i in 1:N, j in 3:ny-2)
        push!(rows, (; t = k * dt, yc = sum(gas .* y) / area / N, vc = sum(gas .* u[:, :, 2]) / area / Ug * 0.7,
                     circularity = 2 * sqrt(π * area) / perimeter, area = area / area0 - 1,
                     bounds = (minimum(φ), maximum(φ) - 1)))
    end
    return (; rows, tp, ν = ν1, σ, g, finished = length(rows) == round(Int, tmax / dt) + 1)
end

function bubble_summary(label, r)
    r.finished || return @printf("  %-24s 発散(t = %.1f の後)\n", label, r.rows[end].t)
    # 上昇速度の最大は、動き出しの過渡(t < 0.2)を除いて探す
    vm = argmax(x -> x.vc, filter(x -> x.t >= 0.2, r.rows))
    cm = argmin(x -> x.circularity, r.rows)
    @printf("  %-24s y_c(3) = %.4f   V_max = %.4f (t = %.2f)   円形度の最小 %.4f (t = %.2f)   面積 %+.1e\n", label,
            r.rows[end].yc, vm.vc, vm.t, cm.circularity, cm.t, r.rows[end].area)
end

println("上昇気泡 ケース1(密度比 10、Re = 35、Eo = 10)")
for N in (80, 160)
    bubble_summary("N = $N", rising_bubble(; N, dt = 0.02))
end

println("上昇気泡 ケース2(密度比 1000、粘性比 100、Re = 35、Eo = 125)")
bubble_summary("N = 160", rising_bubble(; N = 160, ρratio = 1000, νratio = 10, Eo = 125, dt = 0.02))
if GPU_KW !== nothing
    bubble_summary("N = 320(Metal Float32)",
                   rising_bubble(; N = 320, ρratio = 1000, νratio = 10, Eo = 125, dt = 0.02, GPU_KW...))
end
````

````
上昇気泡 ケース1(密度比 10、Re = 35、Eo = 10)
  N = 80                   y_c(3) = 1.0746   V_max = 0.2378 (t = 0.94)   円形度の最小 0.8975 (t = 1.92)   面積 +2.0e-15
  N = 160                  y_c(3) = 1.0795   V_max = 0.2421 (t = 0.94)   円形度の最小 0.8951 (t = 1.92)   面積 -3.2e-15
上昇気泡 ケース2(密度比 1000、粘性比 100、Re = 35、Eo = 125)
  N = 160                  y_c(3) = 1.1121   V_max = 0.2507 (t = 0.66)   円形度の最小 0.5177 (t = 3.00)   面積 -5.6e-16
  N = 320(Metal Float32)   y_c(3) = 1.1232   V_max = 0.2525 (t = 0.78)   円形度の最小 0.5107 (t = 3.00)   面積 -4.0e-06

````

## 6. 安定な範囲

密度比 1000 の上昇気泡(ケース2)を粗い格子(N = 64、気泡の直径 32)で、設定を変えて走らせる。
粗い格子では液体の動粘性係数が小さく(`ν = √(gD) D / Re`、`√(gD) = 0.005` で 0.0046、緩和時間
0.514)、界面のせん断も強いので、発散しやすい条件になる。`t = 3` まで走れば「安定」とする。
最後の4行は、初期の圧力の基準を「上端でゼロ」にしたもの(`p_offset = 0`。9節)。

````julia
println("安定性(上昇気泡 ケース2、N = 64)")
for kw in ((;), (; collision = :trt), (; collision = :bgk), (; M = 0.002), (; M = 0.005), (; M = 0.05), (; M = 0.1),
           (; Ug = 0.0025), (; Ug = 0.01), (; Ug = 0.02), (; W = 3), (; W = 5), (; Re = 100), (; Re = 300),
           (; Re = 1000), (; interpolation = :kinematic), (; interpolation = :harmonic),
           (; density_gradient = :linear), (; ρratio = 10000), (; p_offset = 0.0), (; p_offset = 0.0, collision = :trt),
           (; p_offset = 0.0, M = 0.005), (; p_offset = 0.0, Ug = 0.01))
    r = rising_bubble(; N = 64, ρratio = 1000, νratio = 10, Eo = 125, dt = 0.5, kw...)
    @printf("  %-32s ν = %.4f   %s\n", isempty(kw) ? "(既定)" : string(kw)[2:end-1], r.ν,
            r.finished ? @sprintf("安定  y_c(3) = %.3f  はみ出し %.0e", r.rows[end].yc,
                                  maximum(x -> max(-x.bounds[1], x.bounds[2]), r.rows)) :
            @sprintf("発散(t = %.1f の後)", r.rows[end].t))
end
````

````
安定性(上昇気泡 ケース2、N = 64)
  (既定)                           ν = 0.0046   安定  y_c(3) = 1.096  はみ出し 6e-05
  collision = :trt,                ν = 0.0046   安定  y_c(3) = 1.097  はみ出し 6e-05
  collision = :bgk,                ν = 0.0046   発散(t = 0.0 の後)
  M = 0.002,                       ν = 0.0046   発散(t = 0.0 の後)
  M = 0.005,                       ν = 0.0046   安定  y_c(3) = 1.086  はみ出し 3e-04
  M = 0.05,                        ν = 0.0046   安定  y_c(3) = 1.105  はみ出し 4e-05
  M = 0.1,                         ν = 0.0046   安定  y_c(3) = 1.118  はみ出し 3e-05
  Ug = 0.0025,                     ν = 0.0023   安定  y_c(3) = 1.103  はみ出し 5e-05
  Ug = 0.01,                       ν = 0.0091   安定  y_c(3) = 1.090  はみ出し 4e-04
  Ug = 0.02,                       ν = 0.0183   安定  y_c(3) = 1.086  はみ出し 2e-03
  W = 3,                           ν = 0.0046   発散(t = 0.0 の後)
  W = 5,                           ν = 0.0046   安定  y_c(3) = 1.080  はみ出し 6e-05
  Re = 100,                        ν = 0.0016   安定  y_c(3) = 1.023  はみ出し 8e-05
  Re = 300,                        ν = 0.0005   発散(t = 2.5 の後)
  Re = 1000,                       ν = 0.0002   発散(t = 1.5 の後)
  interpolation = :kinematic,      ν = 0.0046   安定  y_c(3) = 1.039  はみ出し 7e-05
  interpolation = :harmonic,       ν = 0.0046   安定  y_c(3) = 1.055  はみ出し 1e-04
  density_gradient = :linear,      ν = 0.0046   安定  y_c(3) = 1.095  はみ出し 6e-05
  ρratio = 10000,                  ν = 0.0046   安定  y_c(3) = 1.097  はみ出し 6e-05
  p_offset = 0.0,                  ν = 0.0046   安定  y_c(3) = 0.997  はみ出し 9e-05
  p_offset = 0.0, collision = :trt ν = 0.0046   安定  y_c(3) = 1.008  はみ出し 1e-04
  p_offset = 0.0, M = 0.005        ν = 0.0046   安定  y_c(3) = 0.996  はみ出し 3e-04
  p_offset = 0.0, Ug = 0.01        ν = 0.0091   安定  y_c(3) = 0.978  はみ出し 6e-04

````

## 7. 保存と精度

`φ` の総量は phase field が保存する(分布の和で、固体節点との間は bounce-back)。密度は
`ρ = ρ₀ + φ (ρ₁ - ρ₀)` なので質量も同じだけ保存する。ただし密度の計算では `φ` のはみ出しを切り詰めて
いるので、はみ出しのぶんだけ `Σρ` と `Σφ` の対応がずれる。運動量は保存形ではない(圧力・速度ベースの
定式化は `u` の式を解く)。

単精度と倍精度、CPU と Metal を、上昇気泡 ケース1(N = 80、t = 1 まで)で比べる。

````julia
function precision_run(; kwargs...)
    r = rising_bubble(; N = 80, tmax = 1.0, dt = 1.0, kwargs...)
    return (; φ = Float64.(scalar(r.tp)), u = Float64.(velocity(r.tp)), row = r.rows[end])
end

let a = precision_run(), b = precision_run(; T = Float32)
    println("精度の比較(上昇気泡 ケース1、N = 80、t = 1)")
    @printf("  CPU Float64:    y_c = %.5f  V = %.5f  面積の変化 %+.1e\n", a.row.yc, a.row.vc, a.row.area)
    @printf("  CPU Float32:    y_c = %.5f  V = %.5f  面積の変化 %+.1e   Float64 との差: max|Δφ| = %.1e  max|Δu|/√(gD) = %.1e\n",
            b.row.yc, b.row.vc, b.row.area, maximum(abs, a.φ .- b.φ), maximum(abs, a.u .- b.u) / 0.005)
    if GPU_KW !== nothing
        c = precision_run(; GPU_KW...)
        @printf("  Metal Float32:  y_c = %.5f  V = %.5f  面積の変化 %+.1e   CPU Float32 との差: max|Δφ| = %.1e  max|Δu|/√(gD) = %.1e\n",
                c.row.yc, c.row.vc, c.row.area, maximum(abs, b.φ .- c.φ), maximum(abs, b.u .- c.u) / 0.005)
    end
end
````

````
精度の比較(上昇気泡 ケース1、N = 80、t = 1)
  CPU Float64:    y_c = 0.66630  V = 0.23595  面積の変化 +0.0e+00
  CPU Float32:    y_c = 0.66630  V = 0.23595  面積の変化 +2.4e-08   Float64 との差: max|Δφ| = 8.5e-04  max|Δu|/√(gD) = 2.8e-05
  Metal Float32:  y_c = 0.66630  V = 0.23595  面積の変化 +2.4e-08   CPU Float32 との差: max|Δφ| = 0.0e+00  max|Δu|/√(gD) = 0.0e+00

````

## 8. 速さ

界面と流体を合わせた1ステップの速さ [MLUPS]。単相の `Simulation`(TRT)と、界面だけの `PhaseField` と
比べる。

````julia
function mlups(make, nsteps)
    obj = make()
    step!(obj, 5)
    t = @elapsed step!(obj, nsteps)
    return prod(size(obj)) * nsteps / t / 1e6
end

two_phase(lattice, dims; T, backend) = () -> TwoPhase(
    lattice, dims; density = (1000, 1), viscosity = (0.1, 0.1), surface_tension = 1e-3, width = 4,
    mobility = 0.02, T, backend,
    phase = (I...) -> interface_profile(dims[1] / 4 - sqrt(sum(abs2, I .- dims[1] / 2)), 4))
single_phase(lattice, dims; T, backend) = () -> Simulation(lattice, dims; collision = TRT(ν = 0.1), T, backend)
phase_only(lattice, dims; T, backend) = () -> PhaseField(
    lattice, dims; mobility = 0.02, width = 4, T, backend, velocity = ntuple(_ -> 0.02, length(dims)),
    initial = (I...) -> interface_profile(dims[1] / 4 - sqrt(sum(abs2, I .- dims[1] / 2)), 4))

println("速さ [MLUPS](CPU は ", Threads.nthreads(), " スレッド)")
println("  バックエンド  精度     格子    寸法          TwoPhase   Simulation   PhaseField")
for (lattice, dims, n) in ((D2Q9(), (512, 512), 40), (D3Q19(), (96, 96, 96), 10)), T in (Float32, Float64)
    kw = (; T, backend = CPU())
    @printf("  CPU           %-7s  %-5s   %-12s  %8.1f   %8.1f     %8.1f\n", T, nameof(typeof(lattice)),
            join(dims, "×"), mlups(two_phase(lattice, dims; kw...), n), mlups(single_phase(lattice, dims; kw...), 2n),
            mlups(phase_only(lattice, dims; kw...), 2n))
end
if GPU_KW !== nothing
    for (lattice, dims, n) in ((D2Q9(), (2000, 2000), 50), (D3Q19(), (200, 200, 200), 20))
        kw = (; T = Float32, backend = MetalBackend())
        @printf("  Metal         Float32  %-5s   %-12s  %8.0f   %8.0f     %8.0f\n", nameof(typeof(lattice)),
                join(dims, "×"), mlups(two_phase(lattice, dims; kw...), n),
                mlups(single_phase(lattice, dims; kw...), 2n), mlups(phase_only(lattice, dims; kw...), 2n))
    end
end
````

````
速さ [MLUPS](CPU は 4 スレッド)
  バックエンド  精度     格子    寸法          TwoPhase   Simulation   PhaseField
  CPU           Float32  D2Q9    512×512           47.6      218.0         96.8
  CPU           Float64  D2Q9    512×512           25.7      118.7         48.2
  CPU           Float32  D3Q19   96×96×96          17.6       93.1         35.7
  CPU           Float64  D3Q19   96×96×96          10.7       57.0         19.7
  Metal         Float32  D2Q9    2000×2000          377       1223          700
  Metal         Float32  D3Q19   200×200×200         85        576          234

````

## 9. 圧力の基準

(注: この節は PR #75 の形(今の `pressure_coupling = :force, bulk_relaxation = nothing`)での記録。
既定は issue #76 の対策で基準によらない形になった。基準の選び方の指針と数値は今の既定には当てはまらない。
scripts/23_two_phase_pressure_gauge.jl を参照)

圧力に定数を足しても流れは変わらないはず。ただし分布が持つのは `p* = p/(ρ c_s²)` なので、定数を足すと
`p*` は界面で `1/ρ` に比例して変わり、その勾配を圧力の補正 `-p* c_s² ∇ρ/ρ` が打ち消す必要がある。
密度比が大きいと `1/ρ` は界面の軽い側の裾で1節点ごとに数倍変わるので、この打ち消しは差分では
厳密にならない。

平らな界面(重い相の帯)を、一様な圧力 `p₀` の静止状態から進めて、落ち着いた状態を見る(表面張力は
ゼロ)。

````julia
function pressure_offset(; p0 = 1e-3, ρ = (1000, 1), N = 64, W = 4, nsteps = 20000, T = Float64, kwargs...)
    tp = TwoPhase(D2Q9(), (N, 6); density = ρ, viscosity = (0.1, 0.1), surface_tension = 0, width = W,
                  mobility = 0.02, T, pressure = p0,
                  phase = (i, j) -> interface_profile(N / 4 - abs(i - (N + 1) / 2), W), kwargs...)
    step!(tp, 3)
    early = maximum(speed(velocity(tp)))
    step!(tp, nsteps - 3)
    p = pressure(tp)
    return (; early, late = maximum(speed(velocity(tp))), heavy = p[N÷2, 3] / p0, light = p[1, 3] / p0)
end

println("一様な圧力 p₀ を足した静止状態(平らな界面、σ = 0、20000 ステップ)")
println("  密度比   W   p₀       |u|max(3 ステップ)   |u|max(最後)   重い相の p / p₀   軽い相の p / p₀")
for ρ in ((10, 1), (1000, 1)), (W, p0) in ((4, 1e-3), (4, 1e-1), (6, 1e-3), (8, 1e-3))
    r = pressure_offset(; ρ, W, p0)
    @printf("  %-6d   %d   %.0e   %.2e             %.2e       %.3f             %.3f\n", ρ[1], W, p0, r.early, r.late,
            r.heavy, r.light)
end
````

````
一様な圧力 p₀ を足した静止状態(平らな界面、σ = 0、20000 ステップ)
  密度比   W   p₀       |u|max(3 ステップ)   |u|max(最後)   重い相の p / p₀   軽い相の p / p₀
  10       4   1e-03   4.11e-05             2.13e-09       0.935             1.018
  10       4   1e-01   4.10e-03             2.64e-08       0.934             1.018
  10       6   1e-03   1.50e-05             2.92e-12       0.973             1.011
  10       8   1e-03   7.22e-06             2.09e-13       0.987             1.007
  1000     4   1e-03   8.96e-05             2.01e-09       0.248             1.019
  1000     4   1e-01   8.95e-03             6.97e-08       0.248             1.017
  1000     6   1e-03   2.72e-05             8.97e-11       0.626             1.027
  1000     8   1e-03   8.85e-06             3.52e-10       0.806             1.003

````

流れは残らないが、落ち着いた状態の圧力は一様ではない: 重い相の圧力が軽い相の圧力の定数倍になる
(`p₀` によらない比。密度比 1000、`W = 4` で約 1/4)。つまりこの定式化は、**軽い相の圧力(計算の中の
値)がゼロから離れているぶんだけ、界面に見かけの圧力差を作る**。密度比が小さいか、界面が厚ければ
小さい。

動く界面への影響を、上昇気泡の初期の圧力に定数を足して見る。単位は領域の幅ぶんの静水圧 `ρ₁ g N`
で、-1.5 が「気泡の初期の高さでゼロ」(5節・6節の設定)、0 が「上端でゼロ」。最後の行は、重力を
`(ρ - ρ₁) g` の形(`gravity` と、打ち消す向きの一様な `force = ρ₁ g`)で入れて、初期の圧力を
ゼロにしたもの(液体の圧力はゼロのまま、気泡の中の圧力に `ρ₁ g y` の勾配が付く)。

````julia
function bubble_buoyancy_form(; N, Ug = 0.005, ρratio, kwargs...)
    g = Ug^2 / (N / 2)
    bubble_summary("(ρ - ρ₁) g の形", rising_bubble(; N, Ug, ρratio, dt = 0.02, force = (0, ρratio * g), pressure = 0,
                                                 kwargs...))
end

println("圧力の基準を変えた上昇気泡 ケース1(密度比 10、N = 80)")
for offset in (-1.5, -1.0, 0.0, 2.0, 10.0)
    bubble_summary(@sprintf("定数 %+.1f", offset), rising_bubble(; N = 80, dt = 0.02, p_offset = offset))
end
bubble_buoyancy_form(; N = 80, ρratio = 10)

if GPU_KW !== nothing
    println("圧力の基準を変えた上昇気泡 ケース2(密度比 1000、N = 160、Metal Float32)")
    for offset in (-1.5, -1.0, 0.0, 2.0)
        bubble_summary(@sprintf("定数 %+.1f", offset),
                       rising_bubble(; N = 160, ρratio = 1000, νratio = 10, Eo = 125, dt = 0.02, p_offset = offset,
                                     GPU_KW...))
    end
    bubble_buoyancy_form(; N = 160, ρratio = 1000, νratio = 10, Eo = 125, GPU_KW...)
end
````

````
圧力の基準を変えた上昇気泡 ケース1(密度比 10、N = 80)
  定数 -1.5                y_c(3) = 1.0746   V_max = 0.2378 (t = 0.94)   円形度の最小 0.8975 (t = 1.92)   面積 +2.0e-15
  定数 -1.0                y_c(3) = 1.0742   V_max = 0.2369 (t = 0.94)   円形度の最小 0.9006 (t = 1.96)   面積 -3.6e-15
  定数 +0.0                y_c(3) = 1.0734   V_max = 0.2351 (t = 0.94)   円形度の最小 0.9065 (t = 1.98)   面積 -2.2e-16
  定数 +2.0                y_c(3) = 1.0720   V_max = 0.2327 (t = 1.02)   円形度の最小 0.9168 (t = 2.04)   面積 +2.0e-15
  定数 +10.0               y_c(3) = 1.0635   V_max = 0.2247 (t = 1.02)   円形度の最小 0.9457 (t = 2.38)   面積 +0.0e+00
  (ρ - ρ₁) g の形          y_c(3) = 1.0521   V_max = 0.2275 (t = 0.98)   円形度の最小 0.9071 (t = 2.02)   面積 -5.2e-15
圧力の基準を変えた上昇気泡 ケース2(密度比 1000、N = 160、Metal Float32)
  定数 -1.5                y_c(3) = 1.1122   V_max = 0.2507 (t = 0.66)   円形度の最小 0.5177 (t = 3.00)   面積 +2.3e-08
  定数 -1.0                y_c(3) = 1.0951   V_max = 0.2499 (t = 0.76)   円形度の最小 0.5323 (t = 3.00)   面積 +3.4e-06
  定数 +0.0                y_c(3) = 1.0668   V_max = 0.2571 (t = 0.82)   円形度の最小 0.5623 (t = 3.00)   面積 +5.8e-06
  定数 +2.0                y_c(3) = 1.0075   V_max = 0.2685 (t = 0.82)   円形度の最小 0.6255 (t = 3.00)   面積 +2.5e-06
  (ρ - ρ₁) g の形          y_c(3) = 0.8120   V_max = 0.1308 (t = 1.68)   円形度の最小 0.8698 (t = 3.00)   面積 +8.9e-06

````

密度比 10 では基準の影響は小さい(上端でゼロにしても `y_c(3)` が 0.1% 変わる程度)。密度比 1000 では、
基準を `ρ₁ g N` 動かすと `y_c(3)` が約 3% 変わり、`(ρ - ρ₁) g` の形(気泡の中の圧力に大きな勾配が
付く)では上昇速度が半分になる。**密度比が大きいときは、軽い相の圧力が界面の近くでゼロに近くなる
ように基準を選ぶ**(気泡が昇って周りの静水圧が下がると、気泡の中の圧力もゼロから離れていくので、
この誤差は残る)。

## まとめ

### 文献との比較

参照値は Hysing ら (2009) の原論文(Table I、XII、XVI)で確認した(2026-12-13)。FEATFLOW の
ベンチマークのページで配布されている各グループの時系列(`c1g1l7.txt` など)から読み取った値とも一致する。
出典と照合の状態は `docs/references.md`。

- 上昇気泡 ケース1(Table XII、3グループ): `y_c(3)` = 1.0799〜1.0817、`V_max` = 0.2417〜0.2421
  (`t` = 0.921〜0.931)、円形度の最小 0.9011〜0.9013(`t` = 1.875〜1.904)。上の N = 160 の結果
  (1.0795、0.2421、0.8951)は、円形度が 0.7% 小さいほかは 0.2% 以内
- 上昇気泡 ケース2(Table XVI、3グループ): `y_c(3)` = 1.1249〜1.1380、`V_max`(1つ目の極大)= 0.2502〜0.2524
  (`t` = 0.728〜0.733)、円形度の最小 0.4647〜0.5869(2グループは窓の終わりの `t = 3` で最小)。
  上の結果の `y_c(3)`(N = 160 で 1.112、N = 320 で 1.123)はこの範囲のわずかに下(範囲の下端 1.1249 より
  N = 160 で 1.1%、N = 320 で 0.15% 低い)。9節の圧力の基準への依存(基準を `ρ₁ g N` 動かすと約3%)より
  小さい差。`V_max`(0.2507、0.2525)は N = 160 が範囲の中、N = 320 が上限を 0.0001 上回る。その時刻
  (`t` = 0.66、0.78)はどちらも範囲(0.728〜0.733)の外。円形度の最小(0.518、0.511、`t = 3`)は範囲の中
- Rayleigh-Taylor: 表面張力なしで、泡とスパイクの位置が Re にほとんどよらないのは、このリポジトリの
  計算で見えた性質で、文献とは比べていない。Fakhari ら (2017) の結果(`Ca = 0.26`、`Re = 3000`)は図でしか
  示されておらず、数値では比べていない(上の表が比較用の出力)

### 設定の指針

- `W = 4`〜`5`、`M = 0.02`〜`0.1`、`|u| ≲ 0.1`、重力のある流れは `√(gL)` を 0.005〜0.04
- 衝突は既定の regularized、粘性の補間は既定の `:dynamic`。層状のせん断流れだけは `:harmonic`
- 密度比が大きいときは、軽い相の圧力が界面の近くでゼロに近くなるように初期の圧力を決める

### 制約と未解決点

- 圧力の基準への依存(9節)。`p* = p/(ρ c_s²)` を分布に持つ定式化に固有で、格子を細かくしても
  減らない(`W` を大きくすると減る)
- Laplace 則の圧力差が `W = 4` で 1〜7% 小さい(`∇φ` の差分の誤差)
- `:dynamic` の補間は、界面に沿うせん断の流れで誤差が大きい(層状 Poiseuille で 1次収束)
- 二格子、周期境界、halfway bounce-back の壁(中立濡れ)だけ。接触角、開境界、補間 bounce-back、
  `EsotericPull` は未対応

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*

