# 電極反応: Butler–Volmer の流束境界(issue #106)

酸化還元対 `O + n e⁻ ⇌ R` が電極の壁で反応する。単位面積あたりの正味の酸化の速さ(物質量)は

    r = j₀/(nF) [ (c_R,w/c_R*) exp(α_a n η/V_T) - (c_O,w/c_O*) exp(-α_c n η/V_T) ]

電流密度は `i = n F r`(酸化を正、anodic positive)。O は流体へ `r`、R は `-r` の流束で入る。

## 式の出典と導出

- Bazant, Acc. Chem. Res. 46, 1144 (2013) の Eq. 27: `I = I₀ (e^{-α_c n e η/kT} - e^{α_a n e η/kT})`
  (還元電流を正とする向き)。単一段階の反応では `α_a = 1 - α`、`α_c = α`。交換電流は希薄溶液で
  `I₀ ∝ c_O^{α_a} c_R^{α_c}`(Eq. 29 では `(c̃_O)^{1-α} c̃_R^α`)。書誌は Crossref で確認した。
  Bard & Faulkner と Newman の本文は手元になく、照合していない(Bazant が Eq. 27 の出典として引用)。
- 表面濃度の比の形は自分で導出した: η を局所濃度の Nernst 電位から測ると
  `η_loc = η - (V_T/n) ln[(c_O,w/c_O*)/(c_R,w/c_R*)]`(η は基準濃度の平衡電位から)。
  `I₀(loc) = I₀* (c_O,w/c_O*)^{1-α} (c_R,w/c_R*)^α` を Eq. 27 に入れると、第1項は
  `(c_O,w/c_O*)^{1-α+α} (c_R,w/c_R*)^{α-α} e^{-α n η/V_T}`、第2項は同様に `(c_R,w/c_R*) e^{(1-α) n η/V_T}`
  になり、上の形(符号は逆向き)になる。`α_a + α_c ≠ 1` の場合は、質量作用
  `r = k_a' c_R e^{α_a n η'/V_T} - k_c' c_O e^{-α_c n η'/V_T}` を基準濃度の平衡で `j₀/(nF)` に揃えた現象論の形として使う。

## 数値の扱い

壁は固体節点と流体節点の中間。既存の流束壁(`BC_WALL`、bounce-back に `2 w_q j/c_s²` を足す)に、
各ステップの前(`react!`)に `r` を書き込む。表面濃度は隣の流体節点から `c_w = c_1 + j/(2κ)` で外挿する。
速さは表面濃度について1次なので、外挿と連立しても閉じた形で解ける:

    r = (k_a c_R,1 - k_c c_O,1) / (1 + k_a/(2κ_R) + k_c/(2κ_O))

時間については陽的(時刻 n の濃度から n → n+1 の流束)。反応が速い極限で `r → -2κ_O c_O,1` になり、
壁で `c_O = 0` に固定したときの流束(拡散律速)を超えないので、反応定数が時間刻みを縛らない。
ただし拡散律速の流束 `2κ c_1` は、`κ > 1/2` で1ステップに節点の中身より多くを取り出す。安定に使える
拡散係数の範囲は 5b 節で調べる(`κ ≤ 1/2`)。

## 0. 前提の確認

流束を指定した壁(`wall_flux`)の定常の線形分布で、壁の濃度が
`c_w = c_1 + j / (2κ)`(`c_1` は壁の隣の流体節点、`j` は流体へ入る流束)で丸めまで再現されるか。

````julia
using LatticeBoltzmann
using Printf

wall1d(N) = (i, j) -> i == 1 || i == N + 2

function steady!(field; tol = 1e-14, maxsteps = 2_000_000)
    φold = scalar(field)
    n = 0
    while n < maxsteps
        step!(field, 1000)
        n += 1000
        φ = scalar(field)
        maximum(abs, φ .- φold) < tol && break
        φold = φ
    end
    return n
end

function check_extrapolation(lat, Λ; N = 16, κ = 0.1, j = 1e-3, cb = 1.0)
    field = ScalarField(lat, (N + 2, 1); κ, Λ, T = Float64, solid = wall1d(N),
                        wall_flux = (i, k) -> i == 1 ? j : nothing,
                        wall_value = (i, k) -> i == N + 2 ? cb : nothing)
    steady!(field)
    φ = scalar(field)[2:N+1, 1]
    cw_exact = cb + j * N / κ           # 線形分布: c(x) = cb + j (N - x) / κ, x = i - 1.5
    cw = φ[1] + j / (2κ)
    return cw - cw_exact
end

for lat in (D2Q5(), D2Q9()), Λ in (nothing, 1 / 4)
    @printf("%-5s Λ = %-6s c_1 + j/(2κ) - c_w = %.2e\n", nameof(typeof(lat)), Λ, check_extrapolation(lat, Λ))
end
````

````
D2Q5  Λ = nothing c_1 + j/(2κ) - c_w = -3.35e-13
D2Q5  Λ = 0.25   c_1 + j/(2κ) - c_w = -2.03e-13
D2Q9  Λ = nothing c_1 + j/(2κ) - c_w = -3.95e-13
D2Q9  Λ = 0.25   c_1 + j/(2κ) - c_w = -2.79e-13

````

丸め(定常の判定 1e-14 の積み上げ)の大きさで一致する。外挿は線形分布に対して厳密。

## 1. 1次元の定常解(電流と過電圧の曲線全体)

電極 `i = 1`、溜め(`wall_value = c_b`)が `i = N + 2`。壁の間の距離 `L = N`。
定常の拡散では O の分布は直線で、流体へ入る流束 `r = κ_O (c_O,w - c_O,b)/L`、R は
`-r = κ_R (c_R,w - c_R,b)/L`。BV の式と連立すると、どの η でも厳密に

    r = (k_a c_R,b - k_c c_O,b) / (1 + k_a L/κ_R + k_c L/κ_O)

(R を一定にしたときは `k_a L/κ_R` の項がない)。`c_O,b = c_O*`、`c_R,b = c_R*` とし、
限界電流 `i_lim = n F κ_O c_O*/L` を使うと(R 一定)

    i = j₀ (e^{α_a n η/V_T} - e^{-α_c n η/V_T}) / (1 + (j₀/i_lim) e^{-α_c n η/V_T})

小さい η では `η/i → V_T/(n (α_a+α_c)) · (1/j₀ + 1/i_lim)`(`α_a + α_c = 1` なら `R_ct + R_mt`、
`R_ct = V_T/(n j₀)`、`R_mt = V_T/(n i_lim)`。R も場なら `1/i_lim,R` も足す)。大きい負の η では `i → -i_lim`。

````julia
struct Cell1D
    N::Int
    κO::Float64
    κR::Float64
    cO::Float64          # 溜めの濃度 = 基準濃度 c_O*
    cR::Float64          # c_R*
    j0::Float64
    αa::Float64
    αc::Float64
    n::Float64
end

function exact_rate(c::Cell1D, η; R_field = true)
    ka = c.j0 / (c.n * c.cR) * exp(c.αa * c.n * η)
    kc = c.j0 / (c.n * c.cO) * exp(-c.αc * c.n * η)
    L = c.N
    return (ka * c.cR - kc * c.cO) / (1 + (R_field ? ka * L / c.κR : 0.0) + kc * L / c.κO)
end

function build_cell(c::Cell1D, η; R_field = true, lat = D2Q5(), Λ = 1 / 4, T = Float64)
    N = c.N
    solid = (i, k) -> i == 1 || i == N + 2
    O = ScalarField(lat, (N + 2, 1); κ = c.κO, Λ, T, solid, initial = c.cO,
                    wall_value = (i, k) -> i == N + 2 ? c.cO : nothing)
    R = R_field ? ScalarField(lat, (N + 2, 1); κ = c.κR, Λ, T, solid, initial = c.cR,
                              wall_value = (i, k) -> i == N + 2 ? c.cR : nothing) : c.cR
    el = ButlerVolmerElectrode(; nodes = (i, k) -> i == 1, oxidized = O, reduced = R,
                               exchange_current = c.j0, overpotential = η, αa = c.αa, αc = c.αc,
                               electrons = c.n, reference = (c.cO, c.cR))
    return el, O, R
end

function steady_electrode!(el; tol = 1e-15, maxsteps = 5_000_000, chunk = 1000)
    rold = sum(electrode_current(el))
    n = 0
    while n < maxsteps
        step!(el, chunk)
        n += chunk
        r = sum(electrode_current(el))
        abs(r - rold) < tol * max(abs(r), 1e-30) * chunk && break
        rold = r
    end
    return n
end

cell = Cell1D(32, 0.1, 0.05, 1.0, 1.0, 2e-3, 0.5, 0.5, 1.0)
ilim = cell.n * cell.κO * cell.cO / cell.N
@printf("i_lim = %.4e, j₀/i_lim = %.3f\n", ilim, cell.j0 / ilim)

ηs = [-12.0, -8.0, -5.0, -3.0, -2.0, -1.0, -0.3, -0.1, -0.01, 0.01, 0.1, 0.3, 1.0, 2.0, 3.0]
curve = map(ηs) do η
    el, O, R = build_cell(cell, η)
    steps = steady_electrode!(el)
    i = sum(electrode_current(el))
    iex = cell.n * exact_rate(cell, η)
    (; η, i, iex, err = abs(i - iex) / abs(iex), steps)
end
println("  η        i (LBM)        i (exact)      rel. error   steps")
for c in curve
    @printf("%6.2f  %13.6e  %13.6e  %.2e  %d\n", c.η, c.i, c.iex, c.err, c.steps)
end
````

````
i_lim = 3.1250e-03, j₀/i_lim = 0.640
  η        i (LBM)        i (exact)      rel. error   steps
-12.00  -3.112886e-03  -3.112886e-03  7.55e-12  107000
 -8.00  -3.035058e-03  -3.035058e-03  7.67e-12  140000
 -5.00  -2.718623e-03  -2.718623e-03  7.52e-12  164000
 -3.00  -2.050397e-03  -2.050397e-03  7.05e-12  175000
 -2.00  -1.464158e-03  -1.464158e-03  6.93e-12  174000
 -1.00  -7.361297e-04  -7.361297e-04  5.93e-12  166000
 -0.30  -2.116672e-04  -2.116672e-04  3.88e-12  157000
 -0.10  -6.922372e-05  -6.922372e-05  7.13e-12  150000
 -0.01  -6.856802e-06  -6.856802e-06  8.05e-11  134000
  0.01   6.841789e-06   6.841789e-06  6.45e-11  134000
  0.10   6.772353e-05   6.772353e-05  7.04e-12  146000
  0.30   1.982397e-04   1.982397e-04  5.54e-12  144000
  1.00   5.957855e-04   5.957855e-04  4.20e-12  131000
  2.00   9.970224e-04   9.970224e-04  3.54e-12  115000
  3.00   1.238067e-03   1.238067e-03  3.33e-12  104000

````

両方の種を場にしたとき、どの η でも厳密解と収束判定の大きさ(1e-11)で一致する。定常の拡散の
分布は直線で、外挿 `c_1 + j/(2κ)` と流束壁が直線に対して厳密なので、格子の細かさによらない。

## 2. 小さい過電圧の線形の極限(電荷移動抵抗)

R を一定(大過剰)にし、O だけを場にする。`η/i` を η → 0 で見ると `V_T/(n (α_a+α_c)) · (1/j₀ + 1/i_lim)`
(`α_a + α_c = 1` なら `R_ct + R_mt`、`R_ct = V_T/(n j₀)`、`R_mt = V_T/(n i_lim)`)。`j₀ ≪ i_lim` なら `R_ct` だけになる。

````julia
Rct_rows = map([(2e-3, 0.5, 0.5), (1e-5, 0.5, 0.5), (1e-5, 0.3, 0.7), (1e-5, 0.3, 0.5)]) do (j0, αa, αc)
    c = Cell1D(32, 0.1, 0.05, 1.0, 1.0, j0, αa, αc, 1.0)
    il = c.n * c.κO * c.cO / c.N
    η = 1e-3
    el, O, R = build_cell(c, η; R_field = false)
    steady_electrode!(el)
    i = sum(electrode_current(el))
    pred = (1 / j0 + 1 / il) / (c.n * (αa + αc))      # V_T = 1
    iex = c.n * exact_rate(c, η; R_field = false)
    (; j0, αa, αc, ratio = η / i, exact = η / iex, pred, Rct = 1 / (c.n * j0), err = abs(η / i - pred) / pred)
end
println("  j₀       αa   αc   η/i (LBM)     η/i (厳密解)   線形化の予測      R_ct = V_T/(n j₀)  LBM と線形化の差")
for r in Rct_rows
    @printf("%.0e  %.1f  %.1f  %.6e  %.6e  %.6e        %.6e       %.1e\n", r.j0, r.αa, r.αc, r.ratio, r.exact,
            r.pred, r.Rct, r.err)
end
````

````
  j₀       αa   αc   η/i (LBM)     η/i (厳密解)   線形化の予測      R_ct = V_T/(n j₀)  LBM と線形化の差
2e-03  0.5  0.5  8.198400e+02  8.198400e+02  8.200000e+02        5.000000e+02       2.0e-04
1e-05  0.5  0.5  1.003198e+05  1.003198e+05  1.003200e+05        1.000000e+05       1.6e-06
1e-05  0.3  0.7  1.003398e+05  1.003398e+05  1.003200e+05        1.000000e+05       2.0e-04
1e-05  0.3  0.5  1.254123e+05  1.254123e+05  1.254000e+05        1.000000e+05       9.8e-05

````

LBM は厳密解(η を有限にしたもの)と丸めの範囲で一致し、線形化 `R_ct + R_mt` との差は η の1次の項
(指数の展開の `(α_a - α_c) n η/2` と、物質移動の項 `(j₀/i_lim) e^{-α_c n η}` の η 依存)。
`j₀ ≪ i_lim` で `α_a = α_c` のとき、差は η² の大きさ(1.6e-6)まで小さくなり、`η/i` は
`R_ct = V_T/(n j₀)` に `R_mt` を足したものになる。`α_a + α_c ≠ 1` では傾きが `j₀ (α_a + α_c) n / V_T` になる。

## 3. 大きな過電圧の限界電流と、大きな η での振る舞い

R を一定にすると、`i → -i_lim = -n F κ_O c_O*/L` に近づく。速さは速度定数の対数から、分母の最大の項で割って作るので、
Float32 で `η = ±200 V_T` でも NaN にならない(`α = 0.5` で `e^{100} ≈ 2.7e43` は Float32 の最大値
`3.4e38` を超えるので、割らずに作ると Inf/Inf になる)。

````julia
lim_rows = map([(Float64, -10.0, false), (Float64, -30.0, false), (Float64, -200.0, false),
                (Float32, -200.0, false), (Float32, 200.0, true)]) do (T, η, R_field)
    c = Cell1D(32, 0.1, 0.05, 1.0, 1.0, 2e-3, 0.5, 0.5, 1.0)
    il = R_field && η > 0 ? c.n * c.κR * c.cR / c.N : c.n * c.κO * c.cO / c.N
    el, O, R = build_cell(c, η; R_field, T)
    steady_electrode!(el; tol = T == Float32 ? 1e-6 : 1e-15)
    i = sum(electrode_current(el))
    (; T, η, i, ilim = il * sign(η), ex = c.n * exact_rate(c, η; R_field))
end
println("  T        η       i (LBM)        i (exact)      ±i_lim")
for r in lim_rows
    @printf("%-8s %6.1f  %13.6e  %13.6e  %13.6e\n", r.T, r.η, r.i, r.ex, r.ilim)
end
````

````
  T        η       i (LBM)        i (exact)      ±i_lim
Float64   -10.0  -3.092302e-03  -3.092302e-03  -3.125000e-03
Float64   -30.0  -3.124999e-03  -3.124999e-03  -3.125000e-03
Float64  -200.0  -3.125000e-03  -3.125000e-03  -3.125000e-03
Float32  -200.0  -3.126205e-03  -3.125000e-03  -3.125000e-03
Float32   200.0   1.564872e-03   1.562500e-03   1.562500e-03

````

最後の行は R も場にした酸化側で、R の限界電流 `n F κ_R c_R*/L` に近づく。R を一定のまま酸化側に
大きな η をかけると、R が律速しないので電流は指数で増え続ける(一定の種は物質移動の限界を持たない)。

## 4. 過渡の応答と格子の収束

定常の1次元では誤差が丸めになり、収束の次数は測れない。そこで、時刻 0 に電位をかけたときの
過渡の電流を、半無限の領域の解析解と比べる。

不可逆の還元(R の濃度 0、逆反応なし)では BV は `r = -k_c c_O,w`(Robin 条件)。
`c_t = κ c_xx`、`c(x, 0) = c_b`、`κ c_x(0, t) = k_c c(0, t)` の解の表面濃度は

    c(0, t) / c_b = exp(H² t) erfc(H √t),   H = k_c / √κ

(熱伝導で表面から放熱する問題と同じ形。記憶で書かず、下で差分法の数値解と照合する)。
`k_c → ∞`(大きな過電圧)では `c(0, t) = 0` になり、電流は Cottrell 型の
`r = -c_b √(κ/(π t))`、`i = -n F c_b √(κ/(π t))`(拡散方程式の誤差関数の解の勾配)になる。

`erfcx(x) = exp(x²) erfc(x) = (2/√π) ∫₀^∞ exp(-s² - 2 x s) ds` を Simpson 則で求める。

````julia
function erfcx_quad(x; S = 12.0, n = 24_000)
    h = S / n
    f(s) = exp(-s^2 - 2x * s)
    acc = f(0.0) + f(S)
    for k in 1:n-1
        acc += (isodd(k) ? 4 : 2) * f(k * h)
    end
    return 2 / sqrt(π) * acc * h / 3
end
````

````
erfcx_quad (generic function with 1 method)
````

差分法(Crank–Nicolson、Robin 条件を ghost 点で2次)で解析解を確かめる。

````julia
function robin_fd(κ, kc, tf; L = 0.6, M = 3000, nt = 6000)
    dx = L / M
    dt = tf / nt
    x = (0:M) .* dx
    c = ones(M + 1)
    # 行列 A = I - dt/2 κ Δ、B = I + dt/2 κ Δ(三重対角、x=0 は ghost c_{-1} = c_1 - 2dx kc/κ c_0、x=L は c=1)
    a = κ * dt / (2dx^2)
    n = M + 1
    lower, diag, upper = fill(-a, n - 1), fill(1 + 2a, n), fill(-a, n - 1)
    upper[1] = -2a
    diag[1] = 1 + 2a + 2a * dx * kc / κ
    lower[end] = 0.0; diag[end] = 1.0
    for _ in 1:nt
        rhs = similar(c)
        rhs[1] = (1 - 2a - 2a * dx * kc / κ) * c[1] + 2a * c[2]
        for k in 2:n-1
            rhs[k] = a * c[k-1] + (1 - 2a) * c[k] + a * c[k+1]
        end
        rhs[n] = 1.0
        # Thomas 法
        cp, dp = zeros(n), zeros(n)
        cp[1] = upper[1] / diag[1]; dp[1] = rhs[1] / diag[1]
        for k in 2:n
            m = diag[k] - lower[k-1] * cp[k-1]
            k < n && (cp[k] = upper[k] / m)
            dp[k] = (rhs[k] - lower[k-1] * dp[k-1]) / m
        end
        c[n] = dp[n]
        for k in n-1:-1:1
            c[k] = dp[k] - cp[k] * c[k+1]
        end
    end
    return c[1]
end

let κ = 1.0, kc = 10.0, tf = 0.01
    H = kc / sqrt(κ)
    @printf("表面濃度 t = %.3f: erfcx の式 %.8f, 差分法 %.8f\n", tf, erfcx_quad(H * sqrt(tf)), robin_fd(κ, kc, tf))
end
````

````
表面濃度 t = 0.010: erfcx の式 0.42758358, 差分法 0.42758357

````

格子: 物理の長さ 1 を N 節点(`Δx = 1/N`)、`κ_phys = 1`、格子の `κ = 0.1` で固定する拡散の
スケーリング(`Δt = 0.1 Δx²`)。`k_c,lat = k_c Δt/Δx`。終わりの時刻 `t_f = 0.01`(拡散の長さ 0.1、
領域の端の影響は `e^{-25}` で無視できる)。`t ≥ t_f/4` の時刻で電流の相対誤差の最大を取る。
電極は R を一定 0、`j₀ = k_c c_O*`(`n = F = 1`、`η = 0`)で `k_c` を与える。Cottrell は `η = -60`。

比較のため、外挿を使わず `c_1` をそのまま表面濃度にした版(`1/(2κ)` を 0 にする)も回す。

````julia
function react_without_extrapolation!(el)
    LB = LatticeBoltzmann
    O = el.oxidized
    macroscopic!(O)
    s = LB._ElectrodeSpecies(O.φ, O.boundary.kind, O.boundary.value, O.g, 0.0)
    nF = el.electrons * el.charge
    A, C = el.exchange_current / (nF * el.reference[2]), el.exchange_current / (nF * el.reference[1])
    ga, gc = el.αa * el.electrons / el.thermal_voltage, el.αc * el.electrons / el.thermal_voltage
    LB.butler_volmer_kernel!(O.backend)(el.rate, el.nodes, el.neighbors, el.neighbor_weights, el.overpotential,
                                        s, el.reduced, A, C, ga, gc, O.lattice; ndrange = length(el.host_nodes))
    return el
end

function transient_error(N; kc = 10.0, η = 0.0, cottrell = false, extrapolate = true, Λ = 1 / 4, tf = 0.01)
    κl, κp = 0.1, 1.0
    dx = 1 / N
    dt = κl * dx^2 / κp
    nsteps = round(Int, tf / dt)
    kcl = kc * dt / dx
    O = ScalarField(D2Q5(), (N + 2, 1); κ = κl, Λ, T = Float64, solid = (i, k) -> i == 1 || i == N + 2,
                    initial = 1.0, wall_flux = (i, k) -> nothing)
    el = ButlerVolmerElectrode(; nodes = (i, k) -> i == 1, oxidized = O, reduced = 0.0,
                               exchange_current = cottrell ? 1.0 : kcl, overpotential = η)
    err = 0.0
    H = kc / sqrt(κp)
    for n in 0:nsteps-1
        extrapolate ? react!(el) : react_without_extrapolation!(el)
        if n >= nsteps ÷ 4 && n % (nsteps ÷ 16) == 0
            t = n * dt
            rl = Array(el.rate)[1] * dx / dt          # 物理の単位の流束
            rex = cottrell ? -sqrt(κp / (π * t)) : -kc * erfcx_quad(H * sqrt(t))
            err = max(err, abs(rl - rex) / abs(rex))
        end
        step!(O)
    end
    return err
end

conv = map((32, 64, 128, 256, 512)) do N
    (; N, robin = transient_error(N), cottrell = transient_error(N; cottrell = true, η = -60.0),
     robin_c1 = transient_error(N; extrapolate = false), cottrell_c1 = transient_error(N; cottrell = true, η = -60.0, extrapolate = false))
end
order(e, k) = k == 1 ? NaN : log2(e[k-1] / e[k])
for key in (:robin, :cottrell, :robin_c1, :cottrell_c1)
    e = [getfield(c, key) for c in conv]
    println(key)
    for (k, c) in enumerate(conv)
        @printf("  N = %4d  error %.3e  order %.2f\n", c.N, e[k], order(e, k))
    end
end
````

````
robin
  N =   32  error 5.167e-03  order NaN
  N =   64  error 1.255e-03  order 2.04
  N =  128  error 3.109e-04  order 2.01
  N =  256  error 7.800e-05  order 1.99
  N =  512  error 1.954e-05  order 2.00
cottrell
  N =   32  error 7.881e-03  order NaN
  N =   64  error 1.660e-03  order 2.25
  N =  128  error 3.957e-04  order 2.07
  N =  256  error 9.802e-05  order 2.01
  N =  512  error 2.443e-05  order 2.00
robin_c1
  N =   32  error 8.931e-02  order NaN
  N =   64  error 4.367e-02  order 1.03
  N =  128  error 2.160e-02  order 1.02
  N =  256  error 1.077e-02  order 1.00
  N =  512  error 5.375e-03  order 1.00
cottrell_c1
  N =   32  error NaN  order NaN
  N =   64  error NaN  order NaN
  N =  128  error NaN  order NaN
  N =  256  error NaN  order NaN
  N =  512  error NaN  order NaN

````

外挿 `c_1 + j/(2κ)` を入れると、Robin 型(有限の `k_c`)も Cottrell 型(拡散律速)も2次で収束する。
外挿なしで `c_1` をそのまま使うと、Robin 型は1次に落ち(壁の位置が半格子ずれるのと同じ)、
Cottrell 型(`k_c` がとても大きい)は陽的な流束 `-k_c c_1` が1ステップで節点を空にする以上に
引き抜くので発散する(NaN)。外挿を連立して解いた形では流束が `2κ c_1` を超えないので発散しない。

## 5. 2つの種の保存

O と R をどちらも場にし、両端を流束ゼロの壁にした閉じた箱で反応させる。流束は時刻 n の濃度から
一度だけ計算して O に `+r`、R に `-r` を入れるので、`O + R` の総量は丸めまで保存する。
箱の中では、平衡 `c_R,w/c_R* · e^{α_a n η/V_T} = c_O,w/c_O*· e^{-α_c n η/V_T}` に近づく。

````julia
let N = 32, η = 0.5
    solid = (i, k) -> i == 1 || i == N + 2
    O = ScalarField(D2Q5(), (N + 2, 1); κ = 0.1, Λ = 1 / 4, T = Float64, solid, initial = 1.0,
                    wall_flux = (i, k) -> nothing)
    R = ScalarField(D2Q5(), (N + 2, 1); κ = 0.05, Λ = 1 / 4, T = Float64, solid, initial = 0.2,
                    wall_flux = (i, k) -> nothing)
    el = ButlerVolmerElectrode(; nodes = (i, k) -> i == 1, oxidized = O, reduced = R, exchange_current = 1e-2,
                               overpotential = η, reference = (1.0, 1.0))
    total() = sum(scalar(O)[2:N+1, :]) + sum(scalar(R)[2:N+1, :])
    t0 = total()
    step!(el, 200_000)
    cO, cR = scalar(O)[2, 1], scalar(R)[2, 1]
    @printf("O + R の総量の変化 %.2e(初め %.3f)、平衡の比 c_O/c_R = %.6f(予測 e^{n η/V_T} = %.6f)\n",
            total() - t0, t0, cO / cR, exp(η))
end
````

````
O + R の総量の変化 -2.48e-10(初め 38.400)、平衡の比 c_O/c_R = 1.648721(予測 e^{n η/V_T} = 1.648721)

````

平衡では `c_O/c_R = (c_O*/c_R*) e^{(α_a + α_c) n η/V_T}`(Nernst の式)。

## 5b. 陽的な流束の安定性と拡散係数の上限

反応が速い極限(η = -60 V_T)で、流束は拡散律速の `-2κ c_1` になる。1ステップで電極の隣の節点から
`2κ c_1` を取り出すので、`2κ > 1` では中身より多くを取り出し、濃度が負になりうる。
1次元のセル(N = 16、右端で c = 1)で、拡散係数 κ を変えて次を調べる。

- 過渡: 一様な `c = 1` から 200 ステップ、内部の濃度が負にならないか
- 定常: 40000 ステップ後の速さが厳密な `-κ/N` に 1e-8 まで一致するか

````julia
function bv_stable(lat, κ, Λ; steady)
    D = lat isa Union{D2Q5,D2Q9} ? 2 : 3
    dims = D == 2 ? (18, 1) : (18, 1, 1)
    O = ScalarField(lat, dims; κ, Λ, T = Float64, solid = (i, _...) -> i == 1 || i == 18, initial = 1.0,
                    wall_value = (i, _...) -> i == 18 ? 1.0 : nothing)
    # κ > 1/2 での警告は、ここでは調べるために承知で使うので出さない
    el = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        ButlerVolmerElectrode(; nodes = (i, _...) -> i == 1, oxidized = O, reduced = 0.0,
                              exchange_current = 1.0, overpotential = -60.0)
    end
    if steady
        step!(el, 40_000)
        r = Array(el.rate)[1]
        return isfinite(r) && abs(r + κ / 16) < 1e-8
    end
    for _ in 1:200
        step!(el, 1)
        c = scalar(O)
        (all(isfinite, c) && minimum(c[2:17, 1]) > -1e-12) || return false
    end
    true
end

κs = 0.05:0.05:1.2
println("lattice  Λ          transient c ≥ 0 up to   steady converges up to")
for (lat, Λ) in ((D2Q5(), nothing), (D2Q5(), 1 / 4), (D2Q9(), nothing), (D2Q9(), 1 / 4),
                 (D3Q7(), nothing), (D3Q7(), 1 / 4))
    tr = findlast(κ -> all(k -> bv_stable(lat, k, Λ; steady = false), 0.05:0.05:κ), κs)
    st = findlast(κ -> all(k -> bv_stable(lat, k, Λ; steady = true), 0.05:0.05:κ), κs)
    @printf("%-8s %-10s %-23s %s\n", nameof(typeof(lat)), Λ === nothing ? "BGK" : "TRT 1/4",
            κs[tr], κs[st])
end
````

````
lattice  Λ          transient c ≥ 0 up to   steady converges up to
D2Q5     BGK        0.5                     0.6
D2Q5     TRT 1/4    0.5                     0.9
D2Q9     BGK        0.5                     0.6
D2Q9     TRT 1/4    0.5                     0.9
D3Q7     BGK        0.5                     0.55
D3Q7     TRT 1/4    0.5                     0.9

````

どの格子でも、過渡で濃度が負にならないのは `κ ≤ 1/2` まで。それを超えると最初のステップで電極の隣の
節点が負になる。定常へ収束する範囲は BGK で `κ ≈ 0.55–0.6` まで、TRT(Λ = 1/4)で `κ ≈ 0.9` まで
広がるが、過渡の濃度は負になる。電極を使うときは反応する種の拡散係数を `κ ≤ 1/2`(D2Q5 / D3Q7 で
`τ ≤ 2`)にする。反応定数(`j₀`、`η`)はこの範囲を変えない。上限を超える κ を渡すと、
`ButlerVolmerElectrode` は警告を出す。

## 6. チャネル流れの中の電極(Lévêque の解)

平行平板の間の Poiseuille 流れ `u = 4U y (H - y)/H²`(壁のずり速度 `γ = 4U/H`)。下の壁の
一部を電極にし、拡散律速(大きな過電圧)で反応させる。境界層が薄いと、壁の近くの流れは
`u = γ y` で、軸方向の拡散を無視すると(導出)

    γ y ∂c/∂x = κ ∂²c/∂y²,   c(0, y) = c_b,   c(x, 0) = 0

は相似変数 `ξ = y (γ/(9 κ x))^{1/3}` で `c = c_b F(ξ)`、`F'' + 3 ξ² F' = 0` になる
(代入すると `γ y c_x = -γ ξ² (9κx/γ)^{1/3} F'/(3x)` と `κ c_yy = κ F'' (γ/(9κx))^{2/3}` が
係数 `(9κx/γ)^{2/3}/κ` を掛けて `F'' + 3ξ² F' = 0` にそろう)。
`F(0) = 0`、`F(∞) = 1` から `F' = e^{-ξ³}/Γ(4/3)`(`Γ(4/3) = ∫₀^∞ e^{-s³} ds`)。局所の流束は
`κ c_b (γ/(9κx))^{1/3}/Γ(4/3)`、長さ `L_e` の電極での平均は(`∫ x^{-1/3} = (3/2) L^{2/3}`)

    j̄ = (3/2) κ c_b (γ/(9 κ L_e))^{1/3} / Γ(4/3)

Lévêque の解は境界層が薄い極限の近似なので、有限の格子と Pe では近似そのものの差が残る。
格子の収束は、`Pe = U H/κ` と形を固定して `H` を細かくし、Richardson 外挿で見る。

````julia
function simpson(f, a, b; n = 20_000)
    h = (b - a) / n
    acc = f(a) + f(b)
    for k in 1:n-1
        acc += (isodd(k) ? 4 : 2) * f(a + k * h)
    end
    return acc * h / 3
end
Γ43 = simpson(s -> exp(-s^3), 0.0, 8.0)
@printf("Γ(4/3) = ∫ e^{-s³} = %.12f\n", Γ43)

function leveque(H; Pe = 800.0, U = 0.05, tol = 1e-9)
    κ = U * H / Pe
    nx = round(Int, 2.5H)
    ny = H + 2
    xs, xe = H ÷ 2 + 1, H ÷ 2 + H            # 電極の節点 i = xs … xe(長さ H)
    solid = (i, j) -> j == 1 || j == ny
    vel = (i, j) -> (4U * (j - 1.5) * (H - (j - 1.5)) / H^2, 0.0)
    O = ScalarField(D2Q5(), (nx, ny); κ, Λ = 1 / 4, T = Float64, solid, velocity = vel, initial = 1.0,
                    inflow = (i, j) -> i == 1 ? 1.0 : nothing, outflow = (i, j) -> i == nx)
    el = ButlerVolmerElectrode(; nodes = (i, j) -> j == 1 && xs <= i <= xe, oxidized = O, reduced = 0.0,
                               exchange_current = 1.0, overpotential = -60.0)
    jold = 0.0
    n = 0
    while true
        step!(el, 1000)
        n += 1000
        jbar = -sum(electrode_current(el)) / H
        abs(jbar - jold) < tol * jbar && break
        jold = jbar
    end
    jbar = -sum(electrode_current(el)) / H
    γ = 4U / H
    jlev = 1.5 * κ * (γ / (9κ * H))^(1 / 3) / Γ43
    # 無次元の Sherwood 数 Sh = j̄ H / (κ c_b)
    return (; H, Sh = jbar * H / κ, Sh_lev = jlev * H / κ, steps = n)
end

lev = [leveque(H) for H in (32, 64, 128, 256)]
for (k, r) in enumerate(lev)
    e = abs(r.Sh - r.Sh_lev) / r.Sh_lev
    @printf("H = %3d  Sh = %.5f  Lévêque %.5f  差 %.2e  次数 %.2f  steps %d\n", r.H, r.Sh, r.Sh_lev, e,
            k == 1 ? NaN : log2(abs(lev[k-1].Sh - r.Sh_lev) / abs(r.Sh - r.Sh_lev)), r.steps)
end
p_obs = log2(abs(lev[end-1].Sh - lev[end-2].Sh) / abs(lev[end].Sh - lev[end-1].Sh))
Sh_inf = lev[end].Sh + (lev[end].Sh - lev[end-1].Sh) / (2^p_obs - 1)
@printf("隣どうしの差からの次数 %.2f、その次数での Richardson 外挿 Sh = %.5f(Lévêque との差 %+.2f%%)\n",
        p_obs, Sh_inf, 100 * (Sh_inf / lev[end].Sh_lev - 1))
````

````
Γ(4/3) = ∫ e^{-s³} = 0.892979511569
H =  32  Sh = 11.77601  Lévêque 11.90015  差 1.04e-02  次数 NaN  steps 9000
H =  64  Sh = 11.79920  Lévêque 11.90015  差 8.48e-03  次数 0.30  steps 16000
H = 128  Sh = 11.82750  Lévêque 11.90015  差 6.10e-03  次数 0.47  steps 31000
H = 256  Sh = 11.84522  Lévêque 11.90015  差 4.62e-03  次数 0.40  steps 58000
隣どうしの差からの次数 0.68、その次数での Richardson 外挿 Sh = 11.87490(Lévêque との差 -0.21%)

````

H = 32 から 256 で、Lévêque との差は 1.0% から 0.46% に減る。ただし減り方は 1 次より遅く、
隣どうしの比から出した次数は 0.3〜0.7 で一定しない(漸近域に入っていない)。考えられる理由は2つ
ある(どちらも確かめていない)。(1) 局所の流束が電極の前縁で `x^{-1/3}` と特異になり、最初の格子の幅
`h` での積分 `∫₀^h x^{-1/3} dx ∝ h^{2/3}` が誤差を決める。(2) Lévêque の近似(壁の近くの流れを直線とみる、
軸方向の拡散を無視する)そのものの差が、`Pe = 800`、`δ/H ≈ 0.14` で 0.2% 程度ある。(2) のため、
格子を細かくしても差は 0 にはならない。

## 7. 曲がった電極(`shape` で与えた円柱)

`Simulation` の `shape`(SDF の円)の固体節点をそのまま電極にする。外側の円 `r > r₂` の固体節点は
溜め(`wall_value = c_b`)。同心円の間の定常の拡散で、内側が拡散律速なら単位長さあたりの電流は
`I = 2π κ c_b / ln(r₂/r₁)`(`c = c_b ln(r/r₁)/ln(r₂/r₁)`)。スカラーの壁は中間の位置の階段なので、
電極の面積(リンクの数)と壁の位置に格子の大きさの誤差が残る。

````julia
function annulus(r1; ratio = 3.0, κ = 0.1)
    r2 = ratio * r1
    n = ceil(Int, 2r2) + 4
    c = (n / 2, n / 2)
    grid = Grid((n, n))
    outer(i, j) = hypot(i - 0.5 - c[1], j - 0.5 - c[2]) > r2
    sim = Simulation(D2Q9(), (n, n); T = Float64, collision = BGK(ν = 0.1), shape = Sphere(c, r1), grid,
                     solid = outer)
    O = ScalarField(sim; κ, Λ = 1 / 4, initial = 1.0, wall_value = (i, j) -> outer(i, j) ? 1.0 : nothing)
    el = ButlerVolmerElectrode(; nodes = (i, j) -> !outer(i, j) && issolid(sim)[i, j], oxidized = O,
                               reduced = 0.0, exchange_current = 1.0, overpotential = -60.0)
    Iold = 0.0
    while true
        step!(el, sim, 2000)
        I = -sum(electrode_current(el))
        abs(I - Iold) < 1e-10 * I && break
        Iold = I
    end
    I = -sum(electrode_current(el))
    Iex = 2π * κ / log(ratio)
    return (; r1, I, Iex, err = (I - Iex) / Iex)
end

ann = [annulus(r1) for r1 in (4.0, 8.0, 16.0)]
for (k, a) in enumerate(ann)
    @printf("r₁ = %4.1f  I = %.5f  解析 %.5f  相対誤差 %+.2e  次数 %.2f\n", a.r1, a.I, a.Iex, a.err,
            k == 1 ? NaN : log2(abs(ann[k-1].err) / abs(a.err)))
end
````

````
r₁ =  4.0  I = 0.58264  解析 0.57192  相対誤差 +1.87e-02  次数 NaN
r₁ =  8.0  I = 0.58241  解析 0.57192  相対誤差 +1.83e-02  次数 0.03
r₁ = 16.0  I = 0.57533  解析 0.57192  相対誤差 +5.95e-03  次数 1.62

````

曲がった電極も動くが、壁の位置はリンクの中間の階段で、誤差は 0.6〜1.9% と格子に対して
規則的に減らない。補間の壁(壁までの距離)を使った電極や、面積の補正は入れていない。

## 8. 図(ラベルは英語。CairoMakie の既定のフォントに日本語がないため)

````julia
using CairoMakie
figure_path(name) = basename(pwd()) == "notebooks" ? joinpath(mkpath("figures"), name) : joinpath(mktempdir(), name)

let
    fig = Figure(size = (900, 480))
    ax = Axis(fig[1, 1]; xlabel = "η / V_T", ylabel = "i / i_lim", title = "current vs overpotential (1D, steady)")
    ηf = range(-12, 3; length = 400)
    lines!(ax, ηf, [cell.n * exact_rate(cell, η) / ilim for η in ηf]; label = "exact")
    scatter!(ax, [c.η for c in curve], [c.i / ilim for c in curve]; color = :black, label = "LBM")
    lines!(ax, [-2.0, 2.0], [-2.0, 2.0] .* (cell.j0 / ilim); linestyle = :dash, label = "j₀ (αa+αc) n η / V_T")
    hlines!(ax, [-1.0]; color = :gray, linestyle = :dot)
    Legend(fig[2, 1], ax; orientation = :horizontal, nbanks = 2, framevisible = false)
    ax2 = Axis(fig[1, 2]; xscale = log2, yscale = log10, xlabel = "N (or H)", ylabel = "relative error",
               title = "grid convergence")
    Ns = [c.N for c in conv]
    for (key, lab) in ((:robin, "finite k_c"), (:cottrell, "diffusion-limited (Cottrell)"),
                       (:robin_c1, "finite k_c, c_w = c_1"))
        scatterlines!(ax2, Ns, [getfield(c, key) for c in conv]; label = lab)
    end
    scatterlines!(ax2, [r.H for r in lev], [abs(r.Sh - r.Sh_lev) / r.Sh_lev for r in lev]; label = "Lévêque (vs H)")
    lines!(ax2, Ns, 5e-3 .* (32 ./ Ns) .^ 2; color = :gray, linestyle = :dash, label = "2nd order")
    Legend(fig[2, 2], ax2; orientation = :horizontal, nbanks = 3, framevisible = false)
    save(figure_path("58_butler_volmer.png"), fig)
end
````

![電流と過電圧、格子の収束](figures/58_butler_volmer.png)

## 9. 多孔質電極の検討(実装はしない)

多孔質電極では、反応は細孔の壁の面積で起こり、連続体の平均では体積あたりの源になる
(比表面積 `a` を掛けて `S = -a r`)。この package で考えられる道は2つ。

- 細孔を解像する: 多孔体の固体節点を `nodes` に選べば、表面の節点すべてで BV が働く(7 節と同じ
  使い方)。細孔が数節点以上で解像できる小さな領域向け。階段の面積の誤差は 7 節のとおり残る。
- 平均化する: 流れは `Brinkman`(多孔度のモデル)で抵抗を与え、反応は `ScalarField` の `source` に
  `S = -a r(c, η)` を毎ステップ `set_source!` で入れる。このとき `η` は固体(電極の母材)の電位と
  電解質の電位の差で、どちらも場所によって変わる。固体の電位はオームの法則 `∇·(σ_s ∇φ_s) = a n F r`、
  電解質は `∇·(κ_e ∇φ_e) = -a n F r` を解く必要があり(Newman の多孔質電極理論の骨組み)、
  `PoissonSolver` 2つを源で結ぶ形になる。BV の速さは表面濃度でなく細孔内の平均濃度で評価する
  ので、この PR の壁の外挿は使わない。`r` は `η` について強く非線形なので、源を陽的に1ステップ遅らせる
  と `a j₀ n Δt / V_T` が大きいときに不安定になりうる。局所で `S` を `c` について線形化して
  (`S ≈ S⁰ + (∂S/∂c)(c - c⁰)`)半陰的に入れるのが候補。
- 有効拡散係数(Bruggeman など)や多孔度の場所による変化も、平均化の側で必要になる。

いずれも別の issue で扱う。

