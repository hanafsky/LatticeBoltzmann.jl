# 二相流: 圧力の基準への依存(issue #76)

`TwoPhase`(scripts/18_two_phase_flow.jl)で、密度比が大きいと、初期の圧力に足す定数(圧力の基準)で
結果が変わっていた。圧力 `p → p + p₀` は非圧縮の流れでは何も変えないはずなので、これは離散化の誤差。
ここでは原因を切り分け、対策を比べ、採用した形を既存の検証で確かめる。

断りのない限り Float64、D2Q9、`W = 4`、`M = 0.02`、衝突は regularized、粘性の補間は `:dynamic`。
同じマシンで他の計算も走っているので、速さは目安。

## 比べる形

分布のモーメントは密度で割った圧力 `p* = p/(ρ c_s²)` と速度 `u`(Fakhari ら, PRE 96, 053301 (2017))。
節点 `I` に送り手 `J` から届く分布の圧力の部分は `w_q p*_J` で、送り手の密度で割ってある。
`TwoPhase` のキーワード `pressure_coupling` で、これの扱いを選ぶ:

- `:force`(PR #75 までの既定): 届いた分布をそのまま使い、圧力の補正 `F_p = -p* c_s² ∇ρ` を力で
  入れる(`∇ρ/ρ` は密度の差分を密度で割る)。節点の密度が変わったら `p*` を密度の比で直す
- `:force_reciprocal`: `:force` の `∇ρ/ρ` を `-ρ ∇(1/ρ)` の差分にしたもの
- 残りの3つは、届いた分布の圧力の部分を `w_q [p_I/(ρ_I c_s²) + κ (p_J - p_I)/c_s²]` に置き換え、
  `F_p` は使わない。一様な `p₀` を足しても各方向に `w_q p₀/(ρ_I c_s²)`(平衡分布の圧力の部分)が
  足されるだけなので、streaming と衝突を通して厳密に(丸め誤差まで)基準によらない
  - `:transport`: `κ = 1/ρ_I`(圧力 `p` そのものを流す)
  - `:sender`: `κ = 1/ρ_J`(圧力の差を送り手の密度で割る)
  - `:invariant`(この PR の既定): `κ = 2/(ρ_I + ρ_J)`(リンクの中点の密度で割る)

もう一つのキーワード `bulk_relaxation` は、応力の非平衡部分のトレース(`∇·u` に比例する部分)の
緩和率。`nothing` はせん断と同じ緩和率(PR #75 まで)。1 にすると音波を減衰させる(体積粘性。
非圧縮の流れでは `∇·u ≈ 0` なので、流れは主要な次数で変わらない)。この PR の既定は `:auto` で、
届いた分布の圧力の部分を置き換える扱いで両相の密度が違うときだけ 1、それ以外は `nothing`
(密度が同じなら `κ = 1/ρ` で `:force` と同じ計算になり、体積粘性は要らない。理由は2節と5節)。
「PR #75」と書いた行は `pressure_coupling = :force, bulk_relaxation = nothing`。

実装では、置き換える扱いのとき分布 `tp.g` は圧力の部分 `w_q p*` を除いて持ち、圧力は
`tp.p`(`P = p/c_s²`)が持つ。隣から読むのは除いた分布と `P` だけになる(速さのため。7節)。

````julia
using LatticeBoltzmann
using LinearAlgebra
using Printf

speed(u) = sqrt.(dropdims(sum(abs2, u; dims = ndims(u)); dims = ndims(u)))
maxdiff(a, b) = maximum(abs, a .- b)
const PR75 = (; pressure_coupling = :force, bulk_relaxation = nothing)
````

````
(pressure_coupling = :force, bulk_relaxation = nothing)
````

## 1. 平らな静止した界面

周期領域に重い相の帯(幅 N/2)を置き、静止状態から進める(表面張力 1e-3。平らなので圧力差は
生じない)。一様な圧力 `p₀ = 0` と `p₀ = 0.01` の2回を走らせ、速度と `φ` の差と、`p₀ = 0.01` の
計算で足した圧力が重い相と軽い相に残っている比を見る。基準によらないなら、差は丸め誤差で、比は 1。

````julia
function flat(; p0, ρ = (1000, 1), W = 4, N = 64, nsteps = 5000, ν = (0.1, 0.1), T = Float64, kwargs...)
    tp = TwoPhase(D2Q9(), (N, 4); density = ρ, viscosity = ν, surface_tension = 1e-3, width = W,
                  mobility = 0.02, T, pressure = p0,
                  phase = (i, j) -> interface_profile(N / 4 - abs(i - (N + 1) / 2), W), kwargs...)
    step!(tp, nsteps)
    return tp
end

function flat_gauge(; P = 1e-2, N = 64, kwargs...)
    a, b = flat(; p0 = 0.0, N, kwargs...), flat(; p0 = P, N, kwargs...)
    pb = pressure(b) .- pressure(a)
    return (; du = maxdiff(velocity(a), velocity(b)), dφ = maxdiff(scalar(a), scalar(b)),
            ratio = pb[N÷2, 2] / pb[1, 2], umax = maximum(speed(velocity(b))))
end

const COUPLINGS = ((:force, PR75), (:force_reciprocal, (; pressure_coupling = :force_reciprocal)),
                   (:transport, (; pressure_coupling = :transport)), (:sender, (; pressure_coupling = :sender)),
                   (:invariant, (;)))

println("平らな静止した界面(N = 64、5000 ステップ、p₀ = 0 と 0.01 の差)")
println("  扱い               密度比   W   max|Δu|    max|Δφ|    重い相/軽い相の p₀ の比   max|u|")
for (name, kw) in COUPLINGS, ρ in ((10, 1), (100, 1), (1000, 1)), W in (4, 6, 8)
    r = flat_gauge(; ρ, W, kw...)
    @printf("  %-17s  %-6d   %d   %.2e   %.2e   %.4f                  %.1e\n", name, ρ[1], W, r.du, r.dφ,
            r.ratio, r.umax)
end
````

````
平らな静止した界面(N = 64、5000 ステップ、p₀ = 0 と 0.01 の差)
  扱い               密度比   W   max|Δu|    max|Δφ|    重い相/軽い相の p₀ の比   max|u|
  force              10       4   2.63e-07   5.15e-04   0.9191                  2.6e-07
  force              10       6   4.12e-07   7.89e-07   0.9631                  4.1e-07
  force              10       8   2.26e-07   3.55e-07   0.9794                  2.3e-07
  force              100      4   1.34e-07   1.42e-04   0.5761                  1.3e-07
  force              100      6   3.54e-07   3.87e-07   0.8025                  3.5e-07
  force              100      8   2.46e-07   6.05e-08   0.8933                  2.5e-07
  force              1000     4   3.47e-08   7.85e-05   0.2510                  3.5e-08
  force              1000     6   7.31e-08   1.15e-07   0.6077                  7.3e-08
  force              1000     8   3.82e-08   7.73e-08   0.8061                  3.8e-08
  force_reciprocal   10       4   9.50e-07   7.84e-04   0.9179                  9.5e-07
  force_reciprocal   10       6   2.87e-07   1.13e-06   0.9632                  2.9e-07
  force_reciprocal   10       8   2.44e-07   2.68e-07   0.9796                  2.4e-07
  force_reciprocal   100      4   4.75e-07   5.17e-04   0.5691                  4.8e-07
  force_reciprocal   100      6   2.74e-07   6.82e-07   0.8047                  2.7e-07
  force_reciprocal   100      8   1.09e-07   4.52e-07   0.8919                  1.1e-07
  force_reciprocal   1000     4   1.66e-07   7.45e-05   0.2417                  1.7e-07
  force_reciprocal   1000     6   6.67e-08   1.33e-07   0.6126                  6.7e-08
  force_reciprocal   1000     8   1.39e-08   1.14e-07   0.7953                  1.4e-08
  transport          10       4   9.90e-18   4.94e-15   1.0000                  1.1e-06
  transport          10       6   1.81e-17   1.43e-14   1.0000                  2.4e-07
  transport          10       8   2.38e-17   4.83e-15   1.0000                  7.8e-08
  transport          100      4   1.47e-17   5.66e-15   1.0000                  2.4e-07
  transport          100      6   1.42e-17   6.88e-15   1.0000                  5.5e-08
  transport          100      8   2.05e-17   5.11e-15   1.0000                  1.8e-08
  transport          1000     4   1.06e-17   3.22e-15   1.0000                  2.6e-08
  transport          1000     6   2.40e-17   4.44e-15   1.0000                  4.1e-08
  transport          1000     8   2.65e-12   3.19e-14   1.0000                  2.0e-09
  sender             10       4   1.88e-17   1.83e-14   1.0000                  1.1e-06
  sender             10       6   2.52e-17   1.04e-14   1.0000                  2.4e-07
  sender             10       8   1.82e-17   1.55e-14   1.0000                  7.7e-08
  sender             100      4   8.41e-18   1.43e-14   1.0000                  2.4e-07
  sender             100      6   1.26e-17   1.37e-14   1.0000                  5.5e-08
  sender             100      8   6.03e-18   7.77e-15   1.0000                  1.8e-08
  sender             1000     4   9.66e-18   1.57e-14   1.0000                  2.6e-08
  sender             1000     6   5.00e-18   1.69e-14   1.0000                  6.0e-09
  sender             1000     8   4.22e-18   3.22e-15   1.0000                  2.0e-09
  invariant          10       4   1.45e-17   8.88e-15   1.0000                  3.9e-09
  invariant          10       6   1.72e-17   6.99e-15   1.0000                  2.2e-10
  invariant          10       8   1.07e-17   3.11e-15   1.0000                  2.5e-10
  invariant          100      4   1.03e-17   8.88e-15   1.0000                  3.4e-10
  invariant          100      6   1.00e-17   9.66e-15   1.0000                  1.1e-10
  invariant          100      8   3.60e-18   1.39e-14   1.0000                  7.8e-11
  invariant          1000     4   8.85e-18   8.66e-15   1.0000                  3.6e-11
  invariant          1000     6   6.71e-18   6.05e-15   1.0000                  1.3e-11
  invariant          1000     8   5.11e-18   5.16e-15   1.0000                  9.0e-12

````

`:force` と `:force_reciprocal` では、重い相の圧力が軽い相の定数倍に落ち着く(issue #76 の症状。
密度比 1000、W = 4 で約 1/4)。`∇ρ/ρ` の差分の形を替えても変わらない。残りの3つでは比が 1 で、
速度と `φ` の差は丸め誤差。

`:force` で緩和率を `ω = 1`(`ν = 1/6`。衝突後の分布に応力の非平衡部分が残らない)にしても比は
1 にならない。非平衡部分ではなく、平衡部分の `p*` の流れ方が原因。

````julia
for ρ in ((10, 1), (1000, 1))
    r = flat_gauge(; ρ, W = 4, ν = (1 / 6, 1 / 6), PR75...)
    @printf("  PR #75、ν = 1/6、密度比 %-5d W = 4: 比 %.4f\n", ρ[1], r.ratio)
end
````

````
  PR #75、ν = 1/6、密度比 10    W = 4: 比 0.9184
  PR #75、ν = 1/6、密度比 1000  W = 4: 比 0.2442

````

### 原因

連続の式では、`:force` の運動量の式は基準によらない(`-c_s² ∇p*` と `F_p/ρ` の和が `-∇p/ρ`)。
壊れるのは離散化で、2か所ある。

1. **0次のモーメント(圧力の式)**: streaming のあと、節点の `p*` は隣の `p*_J = p_J/(ρ_J c_s²)` の
   重み付きの和になる。一様な `p₀` でも `p₀/ρ_J` は界面で1節点ごとに数倍変わるので、和は `p₀/ρ_I` に
   戻らない(`p₀ ∇²(1/ρ)` にあたる量が毎ステップ残る)。力は0次のモーメントを変えないので、`F_p` を
   どう差分しても直せない
2. **1次のモーメント(運動量)**: streaming が作る `-c_s² D p*`(差分)と `F_p/ρ = -p* c_s² Dρ/ρ` の
   和は、差分では積の微分の公式が成り立たないので `-D p/ρ` にならない。さらに `F_p` は台形則で
   入るので、半分は隣の節点に平滑化されて効く

どちらも `1/ρ` が1節点で数倍変わる界面の軽い側で O(1) の誤差になる。W を大きくすると減るが、W を
格子単位で固定して格子を細かくしても減らない。PR #75 の「`p*` を `ρ_old/ρ_new` 倍に直す処理」は、
時間方向の同じ問題(節点の密度が変わると `p = p* ρ c_s²` が変わる)だけを直していた。

届いた分布の圧力の部分を直接置き換える形(`:transport`、`:sender`、`:invariant`)は、0次・1次・2次の
モーメントをまとめて基準によらなくする。置き換えた分布の1次のモーメントは `-κ` で重みを付けた
`∇p` の差分で、`F_p` は要らない。問題は安定性で、次の節で比べる。

## 2. 線形安定性

周期の 32×1 の格子に平らな界面の帯を置き(表面張力ゼロ、基準の状態は静止・圧力ゼロ)、分布の各成分に
小さな値を入れて1ステップ進め、1ステップの写像の行列を作る(`φ` は毎回元に戻す。表面張力ゼロ・静止の
状態のまわりでは `φ` の変化は2次の量)。固有値の絶対値の最大から 1 を引いた値が正なら、その割合で
1ステップごとに増幅する(負の値 -1e-10 程度は、固有値 1 の圧力の一様なモード)。

````julia
function step_matrix(; N = 32, ρ = (1000, 1), W = 4, ν = (0.01, 0.01), ε = 1e-8, kwargs...)
    tp = TwoPhase(D2Q9(), (N, 1); density = ρ, viscosity = ν, surface_tension = 0, width = W, mobility = 0.02,
                  T = Float64, phase = (i, j) -> interface_profile(N / 4 - abs(i - (N + 1) / 2), W), kwargs...)
    f = tp.phase
    saved = (copy(f.g), copy(f.gtmp), copy(f.φ), copy(tp.ρ))
    # 状態は分布 `tp.g` と圧力 `tp.p`(`P = p/c_s²`)の組。`:invariant` などでは `tp.g` は圧力の部分を
    # 除いた分布で、圧力は `tp.p` が持つ。`:force` では `tp.p` は読まれない(その列はゼロ)
    ng, np = length(tp.g), length(tp.p)
    M = zeros(ng + np, ng + np)
    for k in 1:ng+np
        tp.g .= 0
        tp.p .= 0
        k <= ng ? (tp.g[k] = ε) : (tp.p[k-ng] = ε)
        f.g .= saved[1]
        f.gtmp .= saved[2]
        f.φ .= saved[3]
        tp.ρ .= saved[4]
        f.u .= 0
        step!(tp)
        M[:, k] = [vec(tp.g); vec(tp.p)] ./ ε
    end
    return M
end

growth(; kwargs...) = maximum(abs, eigvals(step_matrix(; kwargs...))) - 1

const STABILITY_CASES = (((10, 1), (0.01, 0.01)), ((1000, 1), (0.03, 0.03)), ((1000, 1), (0.01, 0.01)),
                         ((1000, 1), (0.005, 0.05)), ((1000, 1), (0.003, 0.003)))
println("1ステップの写像の固有値の絶対値の最大 - 1(N = 32、W = 4、ν = (重い相, 軽い相)。状態は分布と P)")
println("  扱い          bulk     ", join((@sprintf("%-4d %-13s", ρ[1], string(ν)) for (ρ, ν) in STABILITY_CASES), ""))
for pc in (:force, :transport, :sender, :invariant), ωb in (nothing, 1)
    g = [growth(; ρ, ν, pressure_coupling = pc, bulk_relaxation = ωb) for (ρ, ν) in STABILITY_CASES]
    @printf("  %-12s  %-7s  %s\n", pc, string(ωb), join((@sprintf("%+.1e          ", x) for x in g), ""))
end
````

````
1ステップの写像の固有値の絶対値の最大 - 1(N = 32、W = 4、ν = (重い相, 軽い相)。状態は分布と P)
  扱い          bulk     10   (0.01, 0.01) 1000 (0.03, 0.03) 1000 (0.01, 0.01) 1000 (0.005, 0.05)1000 (0.003, 0.003)
  force         nothing  -5.3e-11          -1.0e-10          +4.4e-04          +6.2e-04          +7.0e-04          
  force         1        -7.5e-11          -1.3e-10          -1.4e-10          -1.4e-10          -1.4e-10          
  transport     nothing  +6.3e-03          +3.9e-02          +4.4e-02          +4.4e-02          +4.6e-02          
  transport     1        +1.1e-11          +2.1e-02          +2.4e-02          +2.4e-02          +2.5e-02          
  sender        nothing  -2.7e-12          -1.3e-11          -5.2e-12          -2.9e-12          +2.2e-02          
  sender        1        -1.1e-11          -4.1e-11          -4.2e-11          -4.2e-11          -4.2e-11          
  invariant     nothing  +2.0e-03          +1.2e-02          +1.8e-02          +1.8e-02          +2.0e-02          
  invariant     1        -2.0e-15          -5.6e-16          -1.8e-15          -2.2e-16          -4.0e-15          

````

- `bulk_relaxation = nothing` では、`:transport` と `:invariant` はどの場合も増幅する(界面をはさむ
  音波の定在波)。`:sender` は密度比 1000、ν = 0.003 で増幅する。`:force` の増幅はそれより小さい
- トレースを `ω_b = 1` で緩和すると(体積粘性で音波を減衰させると)、`:transport` 以外はこの範囲で
  増幅しなくなる。`:force` も同じく安定になる

動く界面では事情が違う。平らな帯を一様な速度 U = 0.05 で流したときの、速度の乱れ
`max|u - U|` の時間変化(250 ステップごと):

````julia
function flat_move(; U = 0.05, ρ = (1000, 1), kwargs...)
    tp = flat(; p0 = 0.0, nsteps = 0, ρ, velocity = (U, 0.0), kwargs...)
    out = Float64[]
    for _ in 1:8
        step!(tp, 250)
        push!(out, maximum(abs, velocity(tp)[:, :, 1] .- U))
    end
    return join((@sprintf("%.1e", x) for x in out), " ")
end

println("動く平らな界面(密度比 1000、U = 0.05、ν = 0.1)")
for pc in (:force, :transport, :sender, :invariant), ωb in (nothing, 1)
    @printf("  %-10s bulk %-7s  %s\n", pc, string(ωb), flat_move(; pressure_coupling = pc, bulk_relaxation = ωb))
end
````

````
動く平らな界面(密度比 1000、U = 0.05、ν = 0.1)
  force      bulk nothing  2.4e-08 2.9e-08 4.1e-08 4.8e-08 5.9e-08 6.6e-08 7.6e-08 8.6e-08
  force      bulk 1        2.3e-08 2.8e-08 4.0e-08 4.8e-08 5.8e-08 6.6e-08 7.6e-08 8.6e-08
  transport  bulk nothing  3.7e-07 4.2e-07 5.2e-07 6.3e-07 7.0e-07 7.7e-07 8.6e-07 1.0e-06
  transport  bulk 1        5.3e-08 6.6e-08 8.2e-08 9.6e-08 1.1e-07 1.3e-07 1.5e-07 1.6e-07
  sender     bulk nothing  5.4e-08 4.5e-05 4.6e-02 NaN NaN NaN NaN NaN
  sender     bulk 1        4.4e-08 6.1e-06 3.2e-03 NaN NaN NaN NaN NaN
  invariant  bulk nothing  3.0e-08 4.0e-08 6.0e-08 7.3e-08 9.1e-08 1.0e-07 1.2e-07 1.4e-07
  invariant  bulk 1        2.9e-08 4.0e-08 5.9e-08 7.2e-08 8.9e-08 1.0e-07 1.2e-07 1.4e-07

````

`:sender` は界面が動くと発散する(界面の重い側で格子の幅で振動するモードが育つ)。圧力の差を
軽い送り手の密度で割るので、重い節点の加速度の係数が大きすぎる。`:invariant` は係数が
有界(`ρ_I κ ≤ 2`)で、動く界面でも安定。

**採用**: `pressure_coupling = :invariant` と、密度が違うときの `bulk_relaxation = 1` の組。どちらか
一方では足りない(下の上昇気泡で確かめる)。

## 3. 静止した液滴と並進する液滴

基準を `p₀ = 0` と `p₀ = 0.01` にした2回の計算の差。Laplace 則の圧力差 `Δp/(σ/R) - 1`(`p₀ = 0`)と、
並進では1周したあとの形の L2 も出す。

````julia
function droplet(; p0, ρ = (1000, 1), N = 64, R = 16, W = 4, U = 0.0, nsteps = 6000, T = Float64, kwargs...)
    tp = TwoPhase(D2Q9(), (N, N); density = ρ, viscosity = (0.1, 0.1), surface_tension = 1e-3, width = W,
                  mobility = 0.02, T, pressure = p0, velocity = (U, U),
                  phase = (i, j) -> interface_profile(R - hypot(i - N / 2 - 0.5, j - N / 2 - 0.5), W), kwargs...)
    φ0 = scalar(tp)
    step!(tp, nsteps)
    return tp, φ0
end

println("液滴(N = 64、R = 16、密度比 1000、p₀ = 0 と 0.01 の差)")
println("  扱い          場合          max|Δu|    max|Δφ|    Δp/(σ/R) - 1   形の L2")
for (name, kw) in (("PR #75", PR75), ("invariant", (;))),
    (label, kc) in (("静止 6000", (;)), ("並進 1周", (; U = 0.05, nsteps = 1280)))

    (a, φ0), (b, _) = droplet(; p0 = 0.0, kw..., kc...), droplet(; p0 = 1e-2, kw..., kc...)
    p = pressure(a)
    err = (p[32, 32] - p[1, 1]) / (1e-3 / 16) - 1
    shape = sqrt(sum(abs2, scalar(a) .- φ0) / sum(abs2, φ0))
    @printf("  %-11s   %-12s  %.2e   %.2e   %+.4f        %.2e\n", name, label,
            maxdiff(velocity(a), velocity(b)), maxdiff(scalar(a), scalar(b)), err, shape)
end
````

````
液滴(N = 64、R = 16、密度比 1000、p₀ = 0 と 0.01 の差)
  扱い          場合          max|Δu|    max|Δφ|    Δp/(σ/R) - 1   形の L2
  PR #75        静止 6000     1.32e-04   1.44e-03   -0.0212        4.17e-03
  PR #75        並進 1周      4.21e-04   1.35e-02   -0.0241        4.23e-03
  invariant     静止 6000     4.48e-15   6.18e-09   -0.0152        4.17e-03
  invariant     並進 1周      1.53e-12   3.77e-07   -0.0105        4.23e-03

````

新しい形では速度の差が丸め誤差。`φ` の差(1e-8 程度)は、`φ` がほぼゼロの遠方の節点で出ている:
phase field の鋭くする項は `∇φ/|∇φ|` を含み、`|∇φ|` が丸め誤差の大きさの所では丸め誤差を拡大する
(圧力とは関係のない、phase field 側の性質)。

## 4. 上昇気泡(Hysing らのケース2、密度比 1000)

scripts/18_two_phase_flow.jl の5節と同じ設定(幅 1、高さ 2、上下は滑りなしの壁、左右は周期、
粘性比 10、`Re = 35`、`Eo = 125`、`√(gD) = 0.005`)。初期の圧力は液体の静水圧で、上端をゼロとした
値に定数(領域の幅 N ぶんの静水圧 `ρ₁ g N` が単位)を足す。-1.5 が「気泡の初期の高さでゼロ」、
0 が「上端でゼロ」。重心の高さ `y_c`、上昇速度 `V`、円形度を文献の単位で出す。

````julia
function rising_bubble(; N = 80, Ug = 0.005, ρratio = 1000, νratio = 10, Re = 35, Eo = 125, W = 4, M = 0.02,
                       tmax = 3.0, dt = 0.02, T = Float64, backend = CPU(), p_offset = -1.5, kwargs...)
    D = N / 2
    g = Ug^2 / D
    ρ1, ρ0 = Float64(ρratio), 1.0
    ν1 = Ug * D / Re
    σ = ρ1 * Ug^2 * D / Eo
    ny = 2N + 2
    c = (N / 2 + 0.5, N / 2 + 1.5)
    tp = TwoPhase(D2Q9(), (N, ny); density = (ρ1, ρ0), viscosity = (ν1, ν1 * νratio), surface_tension = σ,
                  width = W, mobility = M, gravity = (0, -g), T, backend,
                  pressure = (i, j) -> ρ1 * g * (ny - 0.5 - j + p_offset * N),
                  solid = (i, j) -> j == 1 || j == ny,
                  phase = (i, j) -> interface_profile(hypot(i - c[1], j - c[2]) - D / 2, W), kwargs...)
    tunit = (D / Ug) * (0.7 / 0.5)
    y = [j - 1.5 for i in 1:N, j in 1:ny]
    fluid = .!issolid(tp)
    rows = NamedTuple[]
    for k in 0:round(Int, tmax / dt)
        k > 0 && step!(tp, round(Int, k * dt * tunit) - tp.nsteps)
        φ, u = Float64.(scalar(tp)), Float64.(velocity(tp))
        all(isfinite, u) || break
        gas = (1 .- φ) .* fluid
        area = sum(gas)
        perimeter = sum(hypot((φ[mod1(i + 1, N), j] - φ[mod1(i - 1, N), j]) / 2, (φ[i, j+1] - φ[i, j-1]) / 2)
                        for i in 1:N, j in 3:ny-2)
        push!(rows, (; t = k * dt, yc = sum(gas .* y) / area / N, vc = sum(gas .* u[:, :, 2]) / area / Ug * 0.7,
                     circularity = 2 * sqrt(π * area) / perimeter))
    end
    return (; rows, finished = length(rows) == round(Int, tmax / dt) + 1)
end

function bubble_summary(label, r)
    r.finished || return @printf("  %-28s 発散(t = %.2f の後)\n", label, r.rows[end].t)
    vm = argmax(x -> x.vc, filter(x -> x.t >= 0.2, r.rows))
    cm = argmin(x -> x.circularity, r.rows)
    @printf("  %-28s y_c(3) = %.5f   V_max = %.4f (t = %.2f)   円形度の最小 %.4f (t = %.2f)\n", label,
            r.rows[end].yc, vm.vc, vm.t, cm.circularity, cm.t)
    return r.rows[end].yc
end

function bubble_gauge(label, offsets; kwargs...)
    println(label)
    ys = [bubble_summary(@sprintf("定数 %+.11g", o), rising_bubble(; p_offset = o, kwargs...)) for o in offsets]
    ok = filter(y -> y isa Float64, ys)
    length(ok) == length(ys) &&
        @printf("  y_c(3) の幅(最大 - 最小)/ 平均 = %.2e\n", (maximum(ok) - minimum(ok)) / (sum(ok) / length(ok)))
end

const OFFSETS = (-1.5, -1.0, 0.0, 2.0)
bubble_gauge("ケース2、N = 80: PR #75", OFFSETS; PR75...)
bubble_gauge("ケース2、N = 80: :force と bulk_relaxation = 1", OFFSETS; pressure_coupling = :force, bulk_relaxation = 1)
bubble_gauge("ケース2、N = 80: :invariant と bulk_relaxation = nothing", (-1.5, -1.5 + 1e-10, 0.0);
             bulk_relaxation = nothing)
bubble_gauge("ケース2、N = 80: :invariant と bulk_relaxation = 1(この PR の既定。密度比 1000 なので 1)",
             (OFFSETS..., -1.5 + 1e-10))
````

````
ケース2、N = 80: PR #75
  定数 -1.5                    y_c(3) = 1.10328   V_max = 0.2472 (t = 0.78)   円形度の最小 0.5695 (t = 3.00)
  定数 -1                      y_c(3) = 1.07248   V_max = 0.2410 (t = 0.76)   円形度の最小 0.6042 (t = 3.00)
  定数 +0                      y_c(3) = 1.01660   V_max = 0.2430 (t = 0.82)   円形度の最小 0.6575 (t = 3.00)
  定数 +2                      y_c(3) = 0.93201   V_max = 0.2474 (t = 0.76)   円形度の最小 0.6882 (t = 2.98)
  y_c(3) の幅(最大 - 最小)/ 平均 = 1.66e-01
ケース2、N = 80: :force と bulk_relaxation = 1
  定数 -1.5                    y_c(3) = 1.10296   V_max = 0.2462 (t = 0.78)   円形度の最小 0.5690 (t = 3.00)
  定数 -1                      y_c(3) = 1.07318   V_max = 0.2402 (t = 0.76)   円形度の最小 0.6042 (t = 3.00)
  定数 +0                      y_c(3) = 1.01842   V_max = 0.2358 (t = 0.76)   円形度の最小 0.6594 (t = 3.00)
  定数 +2                      y_c(3) = 0.93520   V_max = 0.2385 (t = 0.76)   円形度の最小 0.7004 (t = 2.98)
  y_c(3) の幅(最大 - 最小)/ 平均 = 1.62e-01
ケース2、N = 80: :invariant と bulk_relaxation = nothing
  定数 -1.5                    y_c(3) = 1.13139   V_max = 1.6299 (t = 1.40)   円形度の最小 0.4842 (t = 3.00)
  定数 -1.4999999999           y_c(3) = 1.13503   V_max = 1.6275 (t = 1.40)   円形度の最小 0.4818 (t = 3.00)
  定数 +0                      y_c(3) = 1.12715   V_max = 1.6243 (t = 1.40)   円形度の最小 0.4785 (t = 3.00)
  y_c(3) の幅(最大 - 最小)/ 平均 = 6.97e-03
ケース2、N = 80: :invariant と bulk_relaxation = 1(この PR の既定。密度比 1000 なので 1)
  定数 -1.5                    y_c(3) = 1.09680   V_max = 0.2454 (t = 0.78)   円形度の最小 0.5662 (t = 3.00)
  定数 -1                      y_c(3) = 1.09680   V_max = 0.2454 (t = 0.78)   円形度の最小 0.5662 (t = 3.00)
  定数 +0                      y_c(3) = 1.09680   V_max = 0.2454 (t = 0.78)   円形度の最小 0.5662 (t = 3.00)
  定数 +2                      y_c(3) = 1.09680   V_max = 0.2454 (t = 0.78)   円形度の最小 0.5662 (t = 3.00)
  定数 -1.4999999999           y_c(3) = 1.09680   V_max = 0.2454 (t = 0.78)   円形度の最小 0.5662 (t = 3.00)
  y_c(3) の幅(最大 - 最小)/ 平均 = 1.97e-06

````

- PR #75 の形は、基準で `y_c(3)` が 17% 動く
- トレースの緩和だけ(`:force`、`bulk_relaxation = 1`)では基準への依存は残る
- 基準によらない形だけ(`:invariant`、`bulk_relaxation = nothing`)では、上昇速度の最大が 1.6 と
  物理的でない値になる(2節の増幅するモードが育つ)。基準を 1e-10 動かしただけで `y_c(3)` が 1e-3〜1e-2 程度
  動き、基準を変えたときの差はこの丸め誤差の増幅と区別できない
- 2つを組み合わせると、基準を変えても `y_c(3)` は 1e-5 以下しか変わらず、1e-10 動かしたときの
  変化と同じ大きさ(丸め誤差)

細かい格子(N = 160)では、Metal(Float32)があれば Float32 で確かめる。

````julia
using Metal
const GPU_KW = Metal.functional() ? (; T = Float32, backend = MetalBackend()) : nothing

if GPU_KW !== nothing
    bubble_gauge("ケース2、N = 160、Metal Float32: PR #75", OFFSETS; N = 160, PR75..., GPU_KW...)
    bubble_gauge("ケース2、N = 160、Metal Float32: この PR の既定", OFFSETS; N = 160, GPU_KW...)
else
    println("  Metal は使えない環境なのでスキップ")
end
````

````
ケース2、N = 160、Metal Float32: PR #75
  定数 -1.5                    y_c(3) = 1.11216   V_max = 0.2507 (t = 0.66)   円形度の最小 0.5177 (t = 3.00)
  定数 -1                      y_c(3) = 1.09514   V_max = 0.2499 (t = 0.76)   円形度の最小 0.5323 (t = 3.00)
  定数 +0                      y_c(3) = 1.06682   V_max = 0.2571 (t = 0.82)   円形度の最小 0.5623 (t = 3.00)
  定数 +2                      y_c(3) = 1.00755   V_max = 0.2685 (t = 0.82)   円形度の最小 0.6257 (t = 3.00)
  y_c(3) の幅(最大 - 最小)/ 平均 = 9.77e-02
ケース2、N = 160、Metal Float32: この PR の既定
  定数 -1.5                    y_c(3) = 1.10553   V_max = 0.2499 (t = 0.78)   円形度の最小 0.5088 (t = 3.00)
  定数 -1                      y_c(3) = 1.10553   V_max = 0.2499 (t = 0.78)   円形度の最小 0.5088 (t = 3.00)
  定数 +0                      y_c(3) = 1.10553   V_max = 0.2499 (t = 0.78)   円形度の最小 0.5088 (t = 3.00)
  定数 +2                      y_c(3) = 1.10553   V_max = 0.2499 (t = 0.78)   円形度の最小 0.5088 (t = 3.00)
  y_c(3) の幅(最大 - 最小)/ 平均 = 5.96e-07

````

## 5. 既存の検証への影響

scripts/18_two_phase_flow.jl の主な項目を、PR #75 の形(`PR75`)と新しい既定で並べる。

### Laplace 則と spurious current(N = 96、20000 ステップ、σ = 1e-3、ν = 0.1)

````julia
function static_droplet(; N = 96, R = 24, σ = 1e-3, ρ = (1, 1), nsteps = 20000, kwargs...)
    tp = TwoPhase(D2Q9(), (N, N); density = ρ, viscosity = (0.1, 0.1), surface_tension = σ, width = 4,
                  mobility = 0.02, T = Float64,
                  phase = (i, j) -> interface_profile(R - hypot(i - N / 2 - 0.5, j - N / 2 - 0.5), 4), kwargs...)
    step!(tp, nsteps)
    p = pressure(tp)
    return (; err = (p[N÷2, N÷2] - p[1, 1]) / (σ / R) - 1, umax = maximum(speed(velocity(tp))))
end

println("  密度比   R    Δp/(σ/R) - 1(PR #75 / 新)   |u|max(PR #75 / 新)")
for ρ in ((1, 1), (10, 1), (1000, 1)), R in (12, 18, 24)
    a, b = static_droplet(; ρ, R, PR75...), static_droplet(; ρ, R)
    @printf("  %-6d   %2d   %+.4f / %+.4f              %.1e / %.1e\n", ρ[1], R, a.err, b.err, a.umax, b.umax)
end
````

````
  密度比   R    Δp/(σ/R) - 1(PR #75 / 新)   |u|max(PR #75 / 新)
  1        12   -0.0608 / -0.0608              2.2e-06 / 2.2e-06
  1        18   -0.0668 / -0.0668              1.9e-06 / 1.9e-06
  1        24   -0.0689 / -0.0689              1.8e-06 / 1.8e-06
  10       12   -0.0347 / -0.0317              5.1e-07 / 5.3e-07
  10       18   -0.0305 / -0.0286              4.1e-07 / 4.2e-07
  10       24   -0.0222 / -0.0217              3.7e-07 / 3.8e-07
  1000     12   -0.0254 / -0.0175              8.4e-09 / 8.5e-09
  1000     18   -0.0180 / -0.0130              7.1e-09 / 6.6e-09
  1000     24   -0.0072 / -0.0048              5.9e-09 / 5.4e-09

````

### 層状の二相 Poiseuille 流れ(H = 64、相対 L2 誤差)

````julia
function layered(; ρ, ν, interpolation, H = 64, kwargs...)
    n, h = H + 2, H / 2
    y(j) = j - 1.5 - h
    μ1, μ0 = ρ[1] * ν[1], ρ[2] * ν[2]
    G = 1e-3 * (μ0 + μ1) / h^2
    tp = TwoPhase(D2Q9(), (4, n); density = ρ, viscosity = ν, surface_tension = 1e-3, width = 4, mobility = 0.02,
                  T = Float64, force = (G, 0), interpolation, solid = (i, j) -> j == 1 || j == n,
                  phase = (i, j) -> interface_profile(-y(j), 4), kwargs...)
    exact(yv) = (μ = yv < 0 ? μ1 : μ0;
                 G * h^2 / (2μ) * (-(yv / h)^2 - (yv / h) * (μ0 - μ1) / (μ0 + μ1) + 2μ / (μ0 + μ1)))
    e = [exact(y(j)) for j in 2:n-1]
    # 2000 ステップごとの変化が 1e-6 以下になるまで進める(scripts/18 と同じ)
    prev = zeros(H)
    while tp.nsteps < 2_000_000
        step!(tp, 2000)
        u = velocity(tp)[1, 2:n-1, 1]
        all(isfinite, u) || return NaN
        change = maximum(abs, u .- prev) / maximum(abs, u)
        prev = u
        change < 1e-6 && break
    end
    u = velocity(tp)[1, 2:n-1, 1]
    return sqrt(sum(abs2, u .- e) / sum(abs2, e))
end

println("  場合                          :harmonic(PR #75 / 新)   :dynamic(PR #75 / 新)")
for (label, ρ, ν) in (("μ 比 1000(ρ 同じ)", (1, 1), (1.0, 0.001)), ("密度比 1000、ν 同じ", (1000, 1), (0.1, 0.1)))
    h = (layered(; ρ, ν, interpolation = :harmonic, PR75...), layered(; ρ, ν, interpolation = :harmonic))
    d = (layered(; ρ, ν, interpolation = :dynamic, PR75...), layered(; ρ, ν, interpolation = :dynamic))
    @printf("  %-26s    %.2e / %.2e         %.2e / %.2e\n", label, h..., d...)
end
````

````
  場合                          :harmonic(PR #75 / 新)   :dynamic(PR #75 / 新)
  μ 比 1000(ρ 同じ)             2.73e-02 / 2.73e-02         5.02e-01 / 5.02e-01
  密度比 1000、ν 同じ           3.09e-02 / 3.09e-02         5.07e-01 / 5.07e-01

````

### 液滴の対角方向の並進(U = 0.02、1周、形の L2)

````julia
function translate(; N, ρ, kwargs...)
    R, U = N / 4, 0.02
    tp = TwoPhase(D2Q9(), (N, N); density = ρ, viscosity = (0.1, 0.1), surface_tension = 1e-3, width = 4,
                  mobility = 0.02, T = Float64, velocity = (U, U),
                  phase = (i, j) -> interface_profile(R - hypot(i - N / 2 - 0.5, j - N / 2 - 0.5), 4), kwargs...)
    φ0 = scalar(tp)
    step!(tp, round(Int, N / U))
    return sqrt(sum(abs2, scalar(tp) .- φ0) / sum(abs2, φ0))
end

println("  密度比   N     形の L2(PR #75 / 新)")
for ρ in ((1, 1), (1000, 1)), N in (64, 128)
    @printf("  %-6d   %-4d  %.2e / %.2e\n", ρ[1], N, translate(; N, ρ, PR75...), translate(; N, ρ))
end
````

````
  密度比   N     形の L2(PR #75 / 新)
  1        64    4.47e-03 / 4.47e-03
  1        128   4.17e-03 / 4.17e-03
  1000     64    4.18e-03 / 4.18e-03
  1000     128   2.85e-03 / 2.85e-03

````

### 上昇気泡 ケース1(密度比 10、N = 160)とケース2(N = 160、基準 -1.5)

````julia
for (label, kw) in (("ケース1 PR #75", (; ρratio = 10, νratio = 1, Eo = 10, PR75...)),
                    ("ケース1 新", (; ρratio = 10, νratio = 1, Eo = 10)),
                    ("ケース2 PR #75", PR75), ("ケース2 新", (;)))
    bubble_summary(label, rising_bubble(; N = 160, kw...))
end
````

````
  ケース1 PR #75               y_c(3) = 1.07951   V_max = 0.2421 (t = 0.94)   円形度の最小 0.8951 (t = 1.92)
  ケース1 新                   y_c(3) = 1.07615   V_max = 0.2402 (t = 0.94)   円形度の最小 0.8965 (t = 1.92)
  ケース2 PR #75               y_c(3) = 1.11215   V_max = 0.2507 (t = 0.66)   円形度の最小 0.5177 (t = 3.00)
  ケース2 新                   y_c(3) = 1.10552   V_max = 0.2499 (t = 0.78)   円形度の最小 0.5088 (t = 3.00)

````

### 上昇気泡の格子収束と参照値(N = 320、Metal Float32)

参照値は Hysing ら (2009) の表で、原典との照合は docs/references.md(PR #80)による:
ケース1 の y_c(3) = 1.0799〜1.0817、ケース2 は 1.1249〜1.1380。既定の形の y_c(3) は、
ケース1 が 1.07615(N = 160)→ 1.07829(N = 320)、ケース2 が 1.09680(N = 80)→ 1.10552(N = 160)→
1.11633(N = 320)で、細かくすると参照の範囲に近づく。ただし N = 160 では PR #75 の形
(ケース1 1.07951、ケース2 1.11215)のほうが参照に近い。PR #75 の形のケース2 は基準で 10% 動くので、
その近さは基準 -1.5 の選び方にもよる。PR #75 の形の N = 320 は notebooks/18 の記録(1.123)で、
ここでは測り直していない。

(notebook のこの節の出力は、同じコードを別に実行したもの。再生成のときは print が拾われなかった。
戻り値として表示されたケース2 の値 1.1163260 は、別の実行と同じだった)

````julia
if GPU_KW !== nothing
    for (label, kw) in (("ケース1 新 N = 320", (; ρratio = 10, νratio = 1, Eo = 10)), ("ケース2 新 N = 320", (;)))
        bubble_summary(label, rising_bubble(; N = 320, kw..., GPU_KW...))
    end
end
````

````
  ケース1 新 N = 320           y_c(3) = 1.07829   V_max = 0.2415 (t = 0.94)   円形度の最小 0.8961 (t = 1.92)
  ケース2 新 N = 320           y_c(3) = 1.11633   V_max = 0.2523 (t = 0.78)   円形度の最小 0.4902 (t = 3.00)

````

### 安定性(上昇気泡 ケース2、N = 64)

scripts/18_two_phase_flow.jl の6節と同じ条件。`t = 3` まで走れば「安定」。

````julia
println("  設定                               PR #75                  新")
for kw in ((;), (; collision = :trt), (; collision = :bgk), (; M = 0.002), (; M = 0.005), (; M = 0.05), (; M = 0.1),
           (; Ug = 0.0025), (; Ug = 0.01), (; Ug = 0.02), (; W = 3), (; W = 5), (; Re = 100), (; Re = 300),
           (; Re = 1000), (; interpolation = :kinematic), (; interpolation = :harmonic),
           (; density_gradient = :linear), (; ρratio = 10000), (; p_offset = 0.0), (; p_offset = 0.0, collision = :trt),
           (; p_offset = 0.0, M = 0.005), (; p_offset = 0.0, Ug = 0.01))
    res = map((merge(PR75, kw), kw)) do k
        r = rising_bubble(; N = 64, dt = 0.5, k...)
        r.finished ? @sprintf("安定 y_c(3) = %.3f", r.rows[end].yc) : @sprintf("発散(t = %.1f の後)", r.rows[end].t)
    end
    @printf("  %-34s %-22s  %s\n", isempty(kw) ? "(既定)" : string(kw)[2:end-1], res...)
end
````

````
  設定                               PR #75                  新
  (既定)                             安定 y_c(3) = 1.096     安定 y_c(3) = 1.088
  collision = :trt,                  安定 y_c(3) = 1.097     安定 y_c(3) = 1.093
  collision = :bgk,                  発散(t = 0.0 の後)      安定 y_c(3) = 1.087
  M = 0.002,                         発散(t = 0.0 の後)      安定 y_c(3) = 1.076
  M = 0.005,                         安定 y_c(3) = 1.086     安定 y_c(3) = 1.079
  M = 0.05,                          安定 y_c(3) = 1.105     安定 y_c(3) = 1.097
  M = 0.1,                           安定 y_c(3) = 1.118     安定 y_c(3) = 1.108
  Ug = 0.0025,                       安定 y_c(3) = 1.103     安定 y_c(3) = 1.096
  Ug = 0.01,                         安定 y_c(3) = 1.090     安定 y_c(3) = 1.083
  Ug = 0.02,                         安定 y_c(3) = 1.086     安定 y_c(3) = 1.080
  W = 3,                             発散(t = 0.0 の後)      安定 y_c(3) = 1.100
  W = 5,                             安定 y_c(3) = 1.080     安定 y_c(3) = 1.075
  Re = 100,                          安定 y_c(3) = 1.023     安定 y_c(3) = 1.015
  Re = 300,                          発散(t = 2.5 の後)      安定 y_c(3) = 0.930
  Re = 1000,                         発散(t = 1.5 の後)      安定 y_c(3) = 0.880
  interpolation = :kinematic,        安定 y_c(3) = 1.039     安定 y_c(3) = 1.016
  interpolation = :harmonic,         安定 y_c(3) = 1.055     安定 y_c(3) = 1.055
  density_gradient = :linear,        安定 y_c(3) = 1.095     安定 y_c(3) = 1.086
  ρratio = 10000,                    安定 y_c(3) = 1.097     安定 y_c(3) = 1.090
  p_offset = 0.0,                    安定 y_c(3) = 0.997     安定 y_c(3) = 1.088
  p_offset = 0.0, collision = :trt   安定 y_c(3) = 1.008     安定 y_c(3) = 1.093
  p_offset = 0.0, M = 0.005          安定 y_c(3) = 0.996     安定 y_c(3) = 1.079
  p_offset = 0.0, Ug = 0.01          安定 y_c(3) = 0.978     安定 y_c(3) = 1.083

````

### 体積粘性と速い流れ

体積粘性(`bulk_relaxation = 1`)には副作用がある。粘性が小さく流れが速いと発散しやすくなる。
一様な粘性の平行平板間の流れ(流路幅 64、上下は壁)を、解析解の放物線の速度(中央で U)から始めて
20000 ステップ走らせ、走り切った最大の U(0.02 / 0.05 / 0.08 / 0.1 / 0.15 / 0.2 のうち)を並べる。
一相だけの領域だが、密度比 1000 の設定(`density = (1000, 1)`、全域が重い相)なので、既定では
`bulk_relaxation = 1` になる。

````julia
function fast_channel(; ν, U, H = 64, nsteps = 20000, kwargs...)
    n = H + 2
    G = 8 * ν * U / H^2
    y(j) = j - 1.5
    tp = TwoPhase(D2Q9(), (4, n); density = (1000, 1), viscosity = (ν, ν), surface_tension = 1e-3, width = 4,
                  mobility = 0.02, T = Float64, force = (1000G, 0), solid = (i, j) -> j == 1 || j == n,
                  velocity = (i, j) -> (4U * y(j) * (H - y(j)) / H^2, 0.0), phase = 1.0, kwargs...)
    for _ in 1:10
        step!(tp, nsteps ÷ 10)
        all(isfinite, velocity(tp)) || return false
    end
    return true
end

function speed_limit(; kwargs...)
    last = 0.0
    for U in (0.02, 0.05, 0.08, 0.1, 0.15, 0.2)
        fast_channel(; U, kwargs...) || return last
        last = U
    end
    return last
end

const LIMIT_ν = (0.0003, 0.001, 0.002, 0.005, 0.01, 0.03)
println("  走り切った最大の U(bulk_relaxation = nothing / 1)")
println("  衝突          ", join((@sprintf("ν = %-8g ", ν) for ν in LIMIT_ν), ""))
for coll in (:regularized, :trt, :bgk)
    r = [@sprintf("%-4g / %-4g  ", speed_limit(; ν, collision = coll, bulk_relaxation = nothing),
                  speed_limit(; ν, collision = coll, bulk_relaxation = 1)) for ν in LIMIT_ν]
    @printf("  %-12s  %s\n", coll, join(r, ""))
end
````

````
  走り切った最大の U(bulk_relaxation = nothing / 1)
  衝突          ν = 0.0003   ν = 0.001    ν = 0.002    ν = 0.005    ν = 0.01     ν = 0.03     
  regularized   0.2  / 0.05  0.2  / 0.1   0.2  / 0.15  0.2  / 0.2   0.2  / 0.2   0.2  / 0.2   
  trt           0.2  / 0     0.2  / 0     0.2  / 0     0.2  / 0.02  0.2  / 0.05  0.2  / 0.2   
  bgk           0.2  / 0.15  0.2  / 0.2   0.2  / 0.2   0.2  / 0.2   0.2  / 0.2   0.2  / 0.2   

````

## 6. CPU と GPU の圧力の差

GPU のテスト(test/gpu/runtests.jl)は当初、密度比 1000 の動く滴を CPU と GPU の単精度で 300 ステップ進め、
圧力の差を最大の圧力の 0.1% で比べていた。κ を GPU の速い割り算(`div_fast`)で求めていた途中の実装では、
この差が 0.5% になった。原因を切り分ける。比べるのは CPU 倍精度、CPU 単精度、Metal 単精度。

(今の GPU のテストは、この節の結果に基づき、CPU 倍精度を基準にした CPU 単精度と GPU 単精度の誤差を比べる。
GPU の誤差が CPU 単精度の誤差の 3 倍以内で、固定の上限つき。Metal ではビット単位の一致も確かめる)

````julia
function gpu_drop(T, backend; n, kwargs...)
    tp = TwoPhase(D2Q9(), (28, 34); density = (1000, 1), viscosity = (0.05, 0.1), surface_tension = 2e-3,
                  width = 4, mobility = 0.02, T, backend, collision = :trt,
                  gravity = (0, -2e-6), force = (0, 2e-6), velocity = (0.02, 0),
                  phase = (I...) -> interface_profile(7 - sqrt(sum(abs2, I .- 14.5)), 4), kwargs...)
    step!(tp, n)
    return tp
end

# 圧力の差を最大の圧力で割る。平均を引いた差(基準のずれを除く)、x 方向の圧力の差分の差も出す
function pressure_gap(a, b)
    pa, pb = Float64.(pressure(a)), Float64.(pressure(b))
    d = pa .- pb
    m = sum(d) / length(d)
    s = maximum(abs, pa)
    gx(p) = circshift(p, (-1, 0)) .- circshift(p, (1, 0))
    k = argmax(abs.(d))
    return (; rel = maximum(abs, d) / s, relc = maximum(abs, d .- m) / s, φ = Float64(scalar(a)[k]),
            grad = maximum(abs, gx(pa) .- gx(pb)) / maximum(abs, gx(pa)),
            du = maximum(abs, Float64.(velocity(a)) .- Float64.(velocity(b))))
end

if GPU_KW !== nothing
    println("  扱い        ステップ  比べるもの            最大の差   平均を引く  (差の最大の φ)  ∂x p の差   Δu")
    for (name, kw) in (("invariant", (;)), ("PR #75", PR75)), n in (1, 10, 300)
        c64, c32 = gpu_drop(Float64, CPU(); n, kw...), gpu_drop(Float32, CPU(); n, kw...)
        g32 = gpu_drop(Float32, MetalBackend(); n, kw...)
        for (label, a, b) in (("CPU32 と Metal32", c32, g32), ("CPU64 と CPU32", c64, c32))
            r = pressure_gap(a, b)
            @printf("  %-10s  %-6d    %-18s  %.2e   %.2e    (%.2f)          %.2e   %.1e\n",
                    name, n, label, r.rel, r.relc, r.φ, r.grad, r.du)
        end
    end
end
````

````
  扱い        ステップ  比べるもの            最大の差   平均を引く  (差の最大の φ)  ∂x p の差   Δu
  invariant   1         CPU32 と Metal32    0.00e+00   0.00e+00    (0.00)          0.00e+00   0.0e+00
  invariant   1         CPU64 と CPU32      2.66e-02   2.38e-02    (0.91)          1.65e-02   3.3e-09
  invariant   10        CPU32 と Metal32    0.00e+00   0.00e+00    (0.00)          0.00e+00   0.0e+00
  invariant   10        CPU64 と CPU32      1.88e-03   1.84e-03    (0.88)          5.16e-03   5.1e-09
  invariant   300       CPU32 と Metal32    0.00e+00   0.00e+00    (0.00)          0.00e+00   0.0e+00
  invariant   300       CPU64 と CPU32      3.84e-03   3.76e-03    (0.97)          7.21e-03   3.0e-08
  PR #75      1         CPU32 と Metal32    0.00e+00   0.00e+00    (0.00)          0.00e+00   0.0e+00
  PR #75      1         CPU64 と CPU32      2.23e-02   2.05e-02    (0.91)          1.86e-02   3.2e-09
  PR #75      10        CPU32 と Metal32    0.00e+00   0.00e+00    (0.00)          0.00e+00   0.0e+00
  PR #75      10        CPU64 と CPU32      2.30e-03   2.28e-03    (0.97)          6.81e-03   6.7e-09
  PR #75      300       CPU32 と Metal32    0.00e+00   0.00e+00    (0.00)          0.00e+00   0.0e+00
  PR #75      300       CPU64 と CPU32      8.25e-03   7.90e-03    (0.99)          1.01e-02   3.3e-08

````

読み取れること:

- CPU 単精度と Metal 単精度は、どちらの扱いでもビット単位で一致する(差 0)。
- CPU 倍精度と CPU 単精度の差は、どちらの扱いでも最大の圧力の 0.2〜2.7%(1ステップ目が最大)。
  - 差は界面の重い側(φ ≈ 0.9〜1)に局在し、平均を引いても、圧力の差分で比べても減らない。
  - 重い相の圧力は `ρ c_s² p*` で、`p*` の単精度の最後の桁が密度比 1000 倍になるため。
  - 速度の差は 1e-8 で、力学には効いていない。
- 単精度の圧力は、それだけ丸め誤差に敏感である。そのため CPU と GPU の演算が1か所でも最後の桁で違うと、
  圧力の差は 0.1% を超えて育つ。
  - `div_fast` を使っていたときは(別に測った値)、9ステップ目に分布の最後の桁が違い始め、
    300 ステップで 0.48% になった(平均を引いても 0.48%。差は局所的で、基準のずれではない)。
  - 正確な割り算にすると、300 ステップまでビット単位で一致した。
- 正確な割り算は Metal では遅い(別に測った値)。D3Q19 で、PR #75 の形に対して約 0.47 倍になった。
  速い割り算では約 0.7 倍。
- そこで κ は `newton_inv` で求める。
  - 整数演算による初期値と、`fma` による Newton 反復(単精度3回、倍精度4回、誤差 1 ulp 以下)だけを使う。
  - そのため CPU と GPU で同じ値になる。
  - 速さは速い割り算と同じで、7節の表がこの形の値。
- 隣の密度を読むことによる GPU での競合や、読む時刻のずれは無い。
  - あれば、差は1ステップ目から出るはず。
  - 上の表は、1ステップ目から 300 ステップまでビット単位で一致している。

## 7. 速さ [MLUPS]

````julia
function mlups(make, nsteps)
    obj = make()
    step!(obj, 5)
    t = @elapsed step!(obj, nsteps)
    return prod(size(obj)) * nsteps / t / 1e6
end

two_phase(lattice, dims; T, backend, kwargs...) = () -> TwoPhase(
    lattice, dims; density = (1000, 1), viscosity = (0.1, 0.1), surface_tension = 1e-3, width = 4,
    mobility = 0.02, T, backend, kwargs...,
    phase = (I...) -> interface_profile(dims[1] / 4 - sqrt(sum(abs2, I .- dims[1] / 2)), 4))

println("  バックエンド  精度     格子    寸法          PR #75   新")
for (lattice, dims, n) in ((D2Q9(), (512, 512), 40), (D3Q19(), (96, 96, 96), 10)), T in (Float32, Float64)
    kw = (; T, backend = CPU())
    @printf("  CPU           %-7s  %-5s   %-12s  %6.1f   %6.1f\n", T, nameof(typeof(lattice)), join(dims, "×"),
            mlups(two_phase(lattice, dims; kw..., PR75...), n), mlups(two_phase(lattice, dims; kw...), n))
end
if GPU_KW !== nothing
    for (lattice, dims, n) in ((D2Q9(), (2000, 2000), 50), (D3Q19(), (200, 200, 200), 20))
        @printf("  Metal         Float32  %-5s   %-12s  %6.0f   %6.0f\n", nameof(typeof(lattice)), join(dims, "×"),
                mlups(two_phase(lattice, dims; GPU_KW..., PR75...), n), mlups(two_phase(lattice, dims; GPU_KW...), n))
    end
end
````

````
  バックエンド  精度     格子    寸法          PR #75   新
  CPU           Float32  D2Q9    512×512         33.9     35.9
  CPU           Float64  D2Q9    512×512         18.0     15.3
  CPU           Float32  D3Q19   96×96×96        12.7     13.1
  CPU           Float64  D3Q19   96×96×96         7.5      6.7
  Metal         Float32  D2Q9    2000×2000        138      133
  Metal         Float32  D3Q19   200×200×200       47       28

````

この表は、同じマシンで他の計算が走っているときに測ったので、絶対値が低い(CPU も)。
他の計算が少ないときに、PR #75 の形と交互に4回ずつ測った値(Metal Float32)は次のとおり(別に測った値)。
- D2Q9: PR #75 が 365〜379、新しい形が 324〜333(約 0.89 倍)。
- D3Q19: PR #75 が 125〜128、新しい形が 82〜83(約 0.65 倍)。

## まとめ

- **原因**: 連続の式では基準によらないが、離散化で壊れていた。(1) streaming が隣の
  `p*_J = p_J/(ρ_J c_s²)` を混ぜるので、一様な `p₀` でも圧力の式に `p₀/ρ` の差分が残る(力では直せない
  0次のモーメントの誤差)、(2) `∇p*` の差分と `F_p = -p* c_s² ∇ρ` の和が差分では `-∇p/ρ` にならない。
  どちらも `1/ρ` が1節点で数倍変わる界面の軽い側で O(1) になり、格子を細かくしても減らない
- **対策**: 届いた分布の圧力の部分を `w_q [p_I/(ρ_I c_s²) + 2 (p_J - p_I)/((ρ_I + ρ_J) c_s²)]` に置き換える
  (`pressure_coupling = :invariant`)。一様な `p₀` は平衡分布の圧力の部分しか変えないので、基準に厳密に
  よらない。これだけでは界面の音波が増幅するので、密度が違うときは応力のトレースを `ω_b = 1` で緩和する
  (`bulk_relaxation = :auto`)
- **結果**: 平らな界面・液滴で、基準を変えたときの速度の差は丸め誤差。密度比 1000 の上昇気泡で、基準を
  -1.5〜+2 と変えたときの `y_c(3)` の幅は、PR #75 の 17%(N = 80)/ 10%(N = 160)から 1e-5 以下に
  なった(基準を 1e-10 動かしたときと同じ大きさ)
- **既存の検証**: Laplace 則、並進、層状の流れ、ケース1 は同じ程度(5節の表)。上昇気泡の安定性は
  よくなった(PR #75 で発散した `:bgk`、`M = 0.002`、`W = 3`、`Re = 300 / 1000` が走る)
- **制約**: (1) 体積粘性は、粘性が小さく流れが速いと発散しやすくする。特に `:trt` は大きく悪くなる
  (5節「体積粘性と速い流れ」)。密度が両相で同じなら既定では入らない。(2) 速さは Metal の D3Q19 で
  約 35% 遅い(隣の `P` を読むぶん。7節)。(3) 上昇気泡の重心の高さは、Hysing らの参照の範囲より
  わずかに下(N = 320 でケース1 0.15%、ケース2 0.8%)
- **CPU と GPU**: κ を CPU と GPU で同じ値になる形で求めるので、Metal の単精度は CPU の単精度とビット単位で
  一致する(6節)。単精度の重い相の圧力は、倍精度と比べて最大の圧力の 1% 程度の丸め誤差を持つ

