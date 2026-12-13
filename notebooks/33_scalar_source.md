# ScalarField の生成項(issue #103)

移流拡散に生成項 `S` を足す: `∂φ/∂t + ∇·(φu) = κ∇²φ + S`。

入れ方は流体の Guo の外力項と同じ考え方で、半ステップのずれを考慮する。

- 衝突の平衡分布には `φ = Σ g + S/2` を使う。
- 衝突後の分布に `R_q = w_q S [(1 - ω_s/2) + (1 - ω_a/2) c_q·u / c_s²]` を足す。
- 衝突後の分布の和は `φ + S/2` になるので、`scalar(field)` は `Σ g* - S/2` を返す。

係数は自分で Chapman–Enskog 展開から求めた(`scalar_source_term` の docstring)。0 次のモーメントで
`(1 - ω_s/2)` が `∂_t S` の項を消し、1 次のモーメントの `(1 - ω_a/2) u S` が、生成項が `∂_t(φu)` に
持ち込む `(κ/c_s²) ∇·(uS)` を消す。文献の式(Shi & Guo 2009、Chai & Zhao 2013 などに同様の形が
あったはず)とは照合していない(記憶による、未照合)。

時刻の約束: 時刻 `n` の状態を作るステップは、その前に `set_source!` で入れた生成項を使う。
一様な場に時間で変わる生成項 `S(t)` を入れると、`φ(n) - φ(0)` は台形則
`S(0)/2 + S(1) + … + S(n-1) + S(n)/2` になる(`S(k)` は時刻 `k` を作るステップの生成項、
`S(0)` は構築時の生成項)。

````julia
using LatticeBoltzmann
using Printf

wall1d(N) = (i, j) -> i == 1 || i == N + 2
````

````
wall1d (generic function with 1 method)
````

## 1. 一様な場と時間で変わる生成項

`S(t) = A sin(ω t)`、周期領域で一様。厳密解は `φ = A (1 - cos ωt) / ω`。台形則なので誤差は
`(ωΔt)²` に比例するはず(周期の途中 `ωt ≈ 2` で比べる。1 周期ちょうどでは台形則の誤差が打ち消し合う)。

````julia
function uniform_source(ω; A = 1e-3, nsteps = round(Int, 2 / ω))
    field = ScalarField(D2Q5(), (4, 4); κ = 0.1, T = Float64, source = 0.0)
    for n in 1:nsteps
        set_source!(field, A * sin(ω * n))
        step!(field)
    end
    t = nsteps
    exact = A * (1 - cos(ω * t)) / ω
    return abs(scalar(field)[1, 1] - exact) / (2A / ω)
end

errs = [uniform_source(ω) for ω in (0.2, 0.1, 0.05, 0.025)]
@printf("時間で変わる一様な生成項 誤差 %s  次数 %s\n", join((@sprintf("%.2e", e) for e in errs), " "),
        join((@sprintf("%.2f", log2(errs[k] / errs[k+1])) for k in 1:3), " "))
````

````
時間で変わる一様な生成項 誤差 2.36e-03 5.90e-04 1.48e-04 3.69e-05  次数 2.00 2.00 2.00

````

`set_source!` の直後でも `scalar(field)` は今の時刻の値のまま(半ステップのずれは、その時刻を作った
ステップの生成項で引く)。

````julia
field = ScalarField(D2Q5(), (4, 4); κ = 0.1, T = Float64, source = zeros(4, 4), initial = 0.3)
before = scalar(field)
set_source!(field, fill(0.05, 4, 4))
@printf("構築直後 φ = %.15f、set_source! の直後 φ = %.15f、1 ステップ後 φ = %.15f(0.3 + 0.025 のはず)\n",
        before[1, 1], scalar(field)[1, 1], scalar(step!(field))[1, 1])
````

````
構築直後 φ = 0.300000000000000、set_source! の直後 φ = 0.300000000000000、1 ステップ後 φ = 0.325000000000000(0.3 + 0.025 のはず)

````

## 2. 一次反応つき拡散の定常解(cosh 分布)

`κ φ'' - λ φ = 0`、両側の壁で φ = 1。解は `φ = cosh(m (x - L/2)) / cosh(m L / 2)`、`m = sqrt(λ/κ)`。
生成項 `S = -λ φ` を毎ステップ `scalar(field)` から作り直して `set_source!` で入れる(1 ステップ
遅れるが、定常解には影響しない)。`mL = 4` と `κ` を固定して格子を細かくする。

````julia
function cosh_profile(N; mL = 4.0, κ = 0.1, Λ = nothing)
    λ = (mL / N)^2 * κ
    field = ScalarField(D2Q5(), (N + 2, 1); κ, Λ, T = Float64, solid = wall1d(N),
                        wall_value = (i, j) -> 1.0, initial = 1.0, source = zeros(N + 2, 1))
    φold = scalar(field)
    for k in 1:10_000
        for _ in 1:100
            set_source!(field, -λ .* scalar(field))
            step!(field)
        end
        φ = scalar(field)
        maximum(abs, φ .- φold) < 1e-14 && break
        φold = φ
    end
    x = (2:N+1) .- 1.5
    m = sqrt(λ / κ)
    exact = @. cosh(m * (x - N / 2)) / cosh(m * N / 2)
    return maximum(abs, scalar(field)[2:N+1, 1] .- exact)
end

for Λ in (nothing, 1 / 4, 3 / 16)
    local errs = [cosh_profile(N; Λ) for N in (8, 16, 32, 64)]
    @printf("cosh 分布 Λ = %-8s 誤差 %s  次数 %s\n", Λ, join((@sprintf("%.2e", e) for e in errs), " "),
            join((@sprintf("%.2f", log2(errs[k] / errs[k+1])) for k in 1:3), " "))
end
````

````
cosh 分布 Λ = nothing  誤差 1.03e-02 3.23e-03 9.05e-04 2.40e-04  次数 1.68 1.84 1.92
cosh 分布 Λ = 0.25     誤差 7.78e-03 2.28e-03 6.11e-04 1.58e-04  次数 1.77 1.90 1.95
cosh 分布 Λ = 0.1875   誤差 2.61e-03 6.64e-04 1.67e-04 4.17e-05  次数 1.97 1.99 2.00

````

## 3. 一次反応つきの移流拡散: 流れに乗って減衰する正弦波

周期領域、一様な速度 `u`、`S = -λφ`。解は `φ = sin(k(x - ut)) exp(-(κk² + λ)t)`。
`Pe = uL/κ = 4`、`λ = κk²`(反応と拡散が同じ速さ)を固定し、拡散の時間 `1/(κk²)` の半分まで
進める。速度に比例する `(1 - ω_a/2) c·u` の項が抜けていると、ここで差が出るはず(静止した
場では効かない)。

````julia
function advected_sine(N; κ = 0.05, Pe = 4.0, Λ = nothing)
    k = 2π / N
    u = Pe * κ / N
    λ = κ * k^2
    tend = round(Int, 0.5 / (κ * k^2))
    φ0(i) = sin(k * (i - 1))
    field = ScalarField(D2Q5(), (N, 1); κ, Λ, T = Float64, velocity = (u, 0.0),
                        initial = (i, j) -> φ0(i), source = (i, j) -> -λ * φ0(i))
    for n in 1:tend
        set_source!(field, -λ .* scalar(field))
        step!(field)
    end
    exact = [sin(k * (i - 1 - u * tend)) * exp(-(κ * k^2 + λ) * tend) for i in 1:N]
    return maximum(abs, scalar(field)[:, 1] .- exact) / exp(-(κ * k^2 + λ) * tend)
end

for Λ in (nothing, 1 / 4)
    local errs = [advected_sine(N; Λ) for N in (16, 32, 64, 128)]
    @printf("流れに乗る正弦波 Λ = %-8s 相対誤差 %s  次数 %s\n", Λ, join((@sprintf("%.2e", e) for e in errs), " "),
            join((@sprintf("%.2f", log2(errs[k] / errs[k+1])) for k in 1:3), " "))
end
````

````
流れに乗る正弦波 Λ = nothing  相対誤差 8.19e-03 1.98e-03 4.93e-04 1.23e-04  次数 2.05 2.01 2.00
流れに乗る正弦波 Λ = 0.25     相対誤差 6.20e-03 1.61e-03 4.07e-04 1.02e-04  次数 1.94 1.99 2.00

````

## 4. 複数のスカラー場の間の反応: A + B → C(operator splitting)

3 つの場を移流拡散で別々に進め、反応だけを別に進める(Lie splitting: 輸送 1 ステップ → 反応
1 ステップ)。反応は `r = k a b` を 1 ステップ分、厳密に解く: A と B の差 `d = a - b` は反応で
変わらないので、`a(t+1) = d a / (a - b exp(-k d))`(d = 0 なら `a / (1 + k a)`)。反応の結果は
`set_scalar!` で場に戻す(分布の対称な部分に `w_q Δφ` を足す)。

検証: 一様な初期値 `a = b = 1`、`c = 0` なら拡散は効かず、`a = 1 / (1 + k t)`。さらに A と B の初期値に
逆向きの正弦波を足すと、`a - b` は純粋な拡散で減衰する(反応で変わらない)。

````julia
function react!(A, B, C, k)
    a, b, c = scalar(A), scalar(B), scalar(C)
    d = a .- b
    anew = @. ifelse(abs(d) < 1e-12, a / (1 + k * a), d * a / (a - b * exp(-k * d)))
    r = a .- anew
    set_scalar!(A, anew)
    set_scalar!(B, b .- r)
    set_scalar!(C, c .+ r)
    return nothing
end

function reaction_ab(; N = 64, κ = 0.05, k = 1e-3, nsteps = 2000, ε = 0.0)
    kw = (; κ, T = Float64)
    A = ScalarField(D2Q5(), (N, 1); kw..., initial = (i, j) -> 1 + ε * sin(2π * (i - 1) / N))
    B = ScalarField(D2Q5(), (N, 1); kw..., initial = (i, j) -> 1 - ε * sin(2π * (i - 1) / N))
    C = ScalarField(D2Q5(), (N, 1); kw..., initial = 0)
    for _ in 1:nsteps
        foreach(step!, (A, B, C))
        react!(A, B, C, k)
    end
    a, b, c = scalar(A), scalar(B), scalar(C)
    # 総量: a + c と b + c は保存する
    mass = maximum(abs, (sum(a .+ c), sum(b .+ c)) .- N)
    # a - b は拡散だけで減衰する
    kk = 2π / N
    diff_exact = [2ε * sin(kk * (i - 1)) * exp(-κ * kk^2 * nsteps) for i in 1:N]
    return (; a_mean = sum(a) / N, exact = 1 / (1 + k * nsteps), mass, diff_err = maximum(abs, (a .- b) .- diff_exact))
end

r = reaction_ab()
@printf("A + B → C(一様): a = %.12f、厳密解 1/(1 + kt) = %.12f、保存のずれ %.1e\n", r.a_mean, r.exact, r.mass)
r = reaction_ab(; ε = 0.1)
@printf("A + B → C(正弦波を足す): a の平均 %.6f、a - b の拡散の解とのずれ %.1e、保存のずれ %.1e\n",
        r.a_mean, r.diff_err, r.mass)
````

````
A + B → C(一様): a = 0.333333333333、厳密解 1/(1 + kt) = 0.333333333333、保存のずれ 1.3e-11
A + B → C(正弦波を足す): a の平均 0.334885、a - b の拡散の解とのずれ 5.4e-05、保存のずれ 1.0e-11

````

