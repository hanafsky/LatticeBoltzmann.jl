# # 電気二重層: Nernst–Planck–Poisson の平衡(issue #105)
#
# `NernstPlanckPoisson` でイオン(`ScalarField`)と電位(`PoissonSolver`)を連成し、帯電した平板の
# まわりにできる平衡な電気二重層を、Poisson–Boltzmann の解と比べる。流れは無し(2 番目の形)。
#
# 格子単位で、`V_T = k_BT/e = 1`(電位は k_BT/e が単位)、`e = 1`。1:1 電解質(z = ±1)。
#
# ## 問題と解析解(自分で導出したもの)
#
# 壁 `x = 0`(固体節点 j = 1 と流体節点 j = 2 の中間)で電位 `ζ`、イオンは通さない。反対側の
# `x = L`(j = n の固体節点との中間)を溜め(reservoir)とし、`ψ = 0`、両イオンの濃度 `c₀`
# (ScalarField の `wall_value`)で固定する。
#
# 平衡では各イオンの流束 `-D(∇c + z c ∇ψ)` が 0 なので、溜めの値を基準に
# `c_± = c₀ exp(∓ψ)`(Boltzmann 分布、有限の領域でも厳密)。これを Poisson に入れると
#
#     ψ'' = -(e/ε)(c₊ - c₋) = (2 e c₀/ε) sinh ψ = sinh(ψ)/λ²,   λ² = ε V_T / (2 e c₀)
#
# (Poisson–Boltzmann)。半無限の領域(`ψ → 0`)では、両辺に ψ' を掛けて積分すると
# `ψ'²/2 = (cosh ψ - 1)/λ²`、つまり `ψ' = -(2/λ) sinh(ψ/2)`。`d/dx[ln tanh(ψ/4)] = ψ'/(2 sinh(ψ/2))
# = -1/λ` なので
#
#     tanh(ψ/4) = tanh(ζ/4) exp(-x/λ)                 (Gouy–Chapman)
#
# `ζ` が小さければ `sinh ψ ≈ ψ` から `ψ = ζ exp(-x/λ)`(Debye–Hückel)。有限の `L` では
# Debye–Hückel は `ψ = ζ sinh((L - x)/λ) / sinh(L/λ)`。
#
# 有限の `L` の非線形の解は、細かい格子の差分(Newton 法)と Richardson 外挿で数値的に作り、
# 収束の検証はこの参照解に対して行う(`L` を十分大きく取る必要がなくなる)。

using LatticeBoltzmann
using Printf

# ### 参照解: 有限区間の Poisson–Boltzmann
#
# `ψ'' = sinh(ψ)/λ²`、`ψ(0) = a`、`ψ(L) = b` を間隔 `h = 1/m` の 2 次の差分と Newton 法で解く。
# 三重対角の系は Thomas 法で解く。`m` と `2m` の結果を Richardson 外挿して誤差を `O(h⁴)` にする。

function thomas!(x, a, b, c, d)   ## a: 下、b: 対角、c: 上
    n = length(b)
    cp, dp = similar(b), similar(b)
    cp[1], dp[1] = c[1] / b[1], d[1] / b[1]
    for i in 2:n
        m = b[i] - a[i] * cp[i-1]
        cp[i] = c[i] / m
        dp[i] = (d[i] - a[i] * dp[i-1]) / m
    end
    x[n] = dp[n]
    for i in n-1:-1:1
        x[i] = dp[i] - cp[i] * x[i+1]
    end
    return x
end

function pb_fd(L, λ, a, b, m)
    N = round(Int, L * m)            ## 区間の数
    h = L / N
    x = range(0, L; length = N + 1)
    ψ = collect(@. a + (b - a) * x / L)
    inner = 2:N
    δ = zeros(N - 1)
    for _ in 1:100
        R = [(ψ[i-1] - 2ψ[i] + ψ[i+1]) / h^2 - sinh(ψ[i]) / λ^2 for i in inner]
        lo = fill(1 / h^2, N - 1)
        di = [-2 / h^2 - cosh(ψ[i]) / λ^2 for i in inner]
        thomas!(δ, lo, di, lo, -R)
        ψ[inner] .+= δ
        maximum(abs, δ) < 1e-14 * max(1, maximum(abs, ψ)) && break
    end
    return x, ψ
end

# 格子の節点 `x_j = j - 3/2` での参照解(`m` は偶数にして節点を格子点に載せる)
function pb_reference(L, λ, a, b; m = 64)
    _, ψ1 = pb_fd(L, λ, a, b, m)
    _, ψ2 = pb_fd(L, λ, a, b, 2m)
    ψ = (4 .* ψ2[1:2:end] .- ψ1) ./ 3
    xs = 0.5:1:L-0.5
    return [ψ[round(Int, x * m)+1] for x in xs]
end

gouy_chapman(x, ζ, λ) = 4atanh(tanh(ζ / 4) * exp(-x / λ))
debye_huckel(x, ζ, λ, L) = ζ * sinh((L - x) / λ) / sinh(L / λ)

# 参照解の確かめ: L ≫ λ では Gouy–Chapman に一致するはず
let λ = 4.0, L = 30λ, ζ = 2.0
    ref = pb_reference(L, λ, ζ, 0.0)
    gc = gouy_chapman.(0.5:1:L-0.5, ζ, λ)
    @printf("参照解と Gouy–Chapman の差(L = 30λ): %.2e\n", maximum(abs, ref .- gc))
end

# ### シミュレーション
#
# 初期値は参照解の Boltzmann 分布 `c_± = c₀ exp(∓ψ_ref)`(定常状態は一意なので、近くから始めて
# 収束を早める)。`ψ` の変化が十分小さくなるまで進める。

function edl(λ; ζ = 2.0, Lλ = 6, κ = 0.05, Λ = nothing, T = Float64, c₀ = 1e-3, chunk = round(Int, 125λ^2),
             maxsteps = 2_000_000, from_reference = true, quiet = true)
    L = round(Int, Lλ * λ)
    n = L + 2
    ε = 2λ^2 * c₀
    wall(i, j) = j == 1 || j == n
    ref = pb_reference(L, λ, ζ, 0.0)
    init(s) = (i, j) -> wall(i, j) ? c₀ : (from_reference ? c₀ * exp(-s * ref[j-1]) : c₀)
    ion(s) = ScalarField(D2Q5(), (1, n); κ, Λ, T, solid = wall, reference = c₀, initial = init(s),
                         wall_value = (i, j) -> j == n ? c₀ : nothing)
    cation, anion = ion(1), ion(-1)
    poisson = PoissonSolver(cation; ε, wall_value = (i, j) -> j == 1 ? ζ : 0.0)
    sys = NernstPlanckPoisson((cation => 1, anion => -1), poisson)
    ψold = potential(sys)[1, 2:n-1]
    steps = 0
    while steps < maxsteps
        step!(sys, chunk)
        steps += chunk
        ψ = potential(sys)[1, 2:n-1]
        change = maximum(abs, ψ .- ψold) / abs(ζ)
        ψold = ψ
        quiet || @printf("  %8d steps  change %.2e\n", steps, change)
        isfinite(change) || error("diverged after $steps steps")
        change < 1e-11 && break
    end
    cp = scalar(cation)[1, 2:n-1]
    cm = scalar(anion)[1, 2:n-1]
    return (; L, n, ψ = ψold, ref, cp, cm, c₀, steps, sys)
end

# ## 1. 一つの例(λ = 4、ζ = 2 ≈ 51 mV、L = 6λ)

r = edl(4.0)
x = 0.5:1:r.L-0.5
@printf("steps = %d\n", r.steps)
@printf("ψ の誤差(参照解、ζ で割った最大値): %.2e\n", maximum(abs, r.ψ .- r.ref) / 2)
@printf("c₊ の誤差(Boltzmann 分布 c₀ exp(-ψ_ref)、c₀ exp(ζ) で割る): %.2e\n",
        maximum(abs, r.cp .- r.c₀ .* exp.(-r.ref)) / (r.c₀ * exp(2.0)))
@printf("Gouy–Chapman との差: %.2e、Debye–Hückel との差: %.2e\n",
        maximum(abs, r.ψ .- gouy_chapman.(x, 2.0, 4.0)) / 2,
        maximum(abs, r.ψ .- debye_huckel.(x, 2.0, 4.0, r.L)) / 2)
println("壁の近くの ψ(sim, 参照解, Gouy–Chapman):")
for j in 1:6
    @printf("  x = %4.1f  %.6f  %.6f  %.6f\n", x[j], r.ψ[j], r.ref[j], gouy_chapman(x[j], 2.0, 4.0))
end

# ## 2. 収束(λ = 2, 4, 8, 16 格子、ζ = 2 ≈ 51 mV、L = 6λ)
#
# 誤差は参照解(有限の L の Poisson–Boltzmann)に対する ψ の最大誤差を ζ で割ったもの。
# 合わせて、ポアソンだけの離散化誤差(参照解の電荷を節点で与えたとき)も示す。

function poisson_only(λ, L, ζ, ref; c₀ = 1e-3)
    n = L + 2
    ps = PoissonSolver((1, n); T = Float64, ε = 2λ^2 * c₀, solid = (i, j) -> j == 1 || j == n,
                       wall_value = (i, j) -> j == 1 ? ζ : 0.0)
    ρ = zeros(1, n)
    ρ[1, 2:n-1] .= -2c₀ .* sinh.(ref)
    ψ = zeros(1, n)
    solve_poisson!(ps, ψ, ρ; tol = 1e-13)
    return maximum(abs, ψ[1, 2:n-1] .- ref) / ζ
end

function convergence(; ζ = 2.0, λs = (2.0, 4.0, 8.0, 16.0), κ = 0.05, Λ = nothing)
    println("ζ = $ζ, κ = $κ, Λ = $Λ")
    prev = NaN
    for λ in λs
        t = @elapsed r = edl(λ; ζ, κ, Λ)
        e = maximum(abs, r.ψ .- r.ref) / ζ
        ep = poisson_only(λ, r.L, ζ, r.ref)
        umax = r.sys.max_speed
        @printf("  λ = %4.1f  ψ の誤差 %.3e  (次数 %.2f)  ポアソンだけ %.3e  max|u_m| = %.3f  steps %d  %.0f s\n",
                λ, e, log2(prev / e), ep, umax, r.steps, t)
        prev = e
    end
end

convergence()

# 誤差のほとんどはポアソンの離散化誤差で、固定値の壁の隣で `ρ_e/(8ε)` 程度ずれる分
# (docs の Poisson のページ)。λ = 4 では `2 sinh(ψ(0.5))/(8·2λ²)/ζ ≈ 1.1%` で、表と合う。
#
# もう一つの内訳: Nernst–Planck の平衡(Boltzmann 分布)が離散的にどこまで成り立つか。
# `ln(c₋/c₊)/2` と `ψ_sim` の差は、壁の隣で |∇ψ| が 1 格子あたり 0.6 程度あり、中心差分の
# `sinh(h/ℓ)` の誤差が効く。ただし電荷を通してポアソンの誤差と打ち消し合う向きに出る。

let r = edl(4.0)
    ψB = log.(r.cm ./ r.cp) ./ 2
    @printf("λ = 4: |ln(c₋/c₊)/2 - ψ_sim| の最大 = %.2e(ζ で割る: %.2e)\n",
            maximum(abs, ψB .- r.ψ), maximum(abs, ψB .- r.ψ) / 2)
end

# ## 3. 一様な濃度から始めても同じ定常状態になる
#
# λ = 4 で、`c_± = c₀`(電荷 0)から始める。壁の電位に引かれて電気二重層ができ、余分な塩は溜めに
# 抜ける。

let t = @elapsed(r = edl(4.0; from_reference = false)), r0 = edl(4.0)
    @printf("一様な初期値: %d steps(%.1f s)、参照解から始めた解との差 %.2e、max|u_m| = %.3f\n",
            r.steps, t, maximum(abs, r.ψ .- r0.ψ) / 2, r.sys.max_speed)
end

# ## 4. 衝突(BGK と TRT)と拡散係数
#
# イオンの `ScalarField` の衝突を BGK(既定)と TRT(Λ = 1/4、1/6)で比べる。拡散係数 κ も変える
# (κ が大きいほど u_m = D ∇ψ が大きい)。
#
# 結果: 定常状態の ψ は κ にも Λ にもよらなかった(下で差を直接測る。止める判定と同じ 1e-9 程度)。
# 1 次元の流束 0 の定常状態では、緩和時間が離散的な釣り合いの式から消えるためと考えられる
# (確かめたのは数値だけ)。κ が変えるのは定常に達するまでのステップ数と u_m の大きさ。

for (κ, Λ) in ((0.05, nothing), (0.05, 1 / 4), (0.05, 1 / 6), (0.2, nothing), (0.2, 1 / 4))
    res = edl(4.0; κ, Λ)
    @printf("κ = %.2f  Λ = %-8s  ψ の誤差 %.3e  max|u_m| = %.3f  steps %d\n", κ, string(Λ),
            maximum(abs, res.ψ .- res.ref) / 2, res.sys.max_speed, res.steps)
end

let a = edl(4.0), b = edl(4.0; κ = 0.2, Λ = 1 / 4)
    @printf("κ = 0.05 BGK と κ = 0.2 TRT(Λ = 1/4)の ψ の差: %.1e\n", maximum(abs, a.ψ .- b.ψ))
end

# ## 5. 小さい ζ(Debye–Hückel)と大きい ζ
#
# ζ = 0.1 では Debye–Hückel(有限の L の形)が参照解とほぼ一致する。ζ = 4(≈ 100 mV)では
# 壁の隣の u_m が大きくなる。壁の上での値は `2 D sinh(ζ/2)/λ`(下の「壁での値」、最初の節点は壁から
# 半格子離れているのでそれより小さい)。κ = 0.1、λ = 2 では最初の節点で 0.1 を超え、警告が出る。

let r = edl(4.0; ζ = 0.1), x = 0.5:1:r.L-0.5
    @printf("ζ = 0.1: 参照解との差 %.2e、Debye–Hückel と参照解の差 %.2e(ζ で割る)\n",
            maximum(abs, r.ψ .- r.ref) / 0.1, maximum(abs, debye_huckel.(x, 0.1, 4.0, r.L) .- r.ref) / 0.1)
end
for (λ, κ) in ((4.0, 0.05), (8.0, 0.05), (2.0, 0.1))
    res = edl(λ; ζ = 4.0, κ)
    @printf("ζ = 4, λ = %.0f, κ = %.2f: ψ の誤差 %.2e  max|u_m| = %.3f(壁での値 %.3f)\n", λ, κ,
            maximum(abs, res.ψ .- res.ref) / 4, res.sys.max_speed, 2κ * sinh(2) / λ)
end
