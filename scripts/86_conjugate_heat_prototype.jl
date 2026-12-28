# # 共役熱伝達の試作: 節点ごとの熱容量を持つ温度の格子ボルツマン法(issue #192)
#
# `∂(C T)/∂t + ∇·(C u T) = ∇·(k ∇T)`、`C = ρ c_p` と `k` は節点ごと。`C₀` を全域で一定の参照熱容量として
#
#     T = Σ_q g_q / C,   g_q^eq = w_q (C₀ T + C T c_q·u / c_s²) (q ≠ 静止),   g_0^eq = C T − (1 − w_0) C₀ T,
#     k = C₀ c_s² (τ − 1/2)
#
# (Korba & Li 2019 の Group 3、arXiv:2410.23802 式 19、22)。`C = C₀` なら今の `ScalarField` と同じ式。界面の
# リンクに特別な処理は要らない。`src/` は使わず、1 つのファイルで 4 つのことを確かめる。
#
# 1. 一様な媒質での線形安定性: `C₀/C` の上限と、流れがあるとき
# 2. 温度の違う 2 つの物体の接触(非定常、厳密解あり): `C` の扱いの誤りを見分ける
# 3. 定常の 2 層、`k` の比 10⁴
# 4. 流れのある 2 層の流路、壁の温度が `cos(kx + ωt)`(非定常 + 流れ)

using LinearAlgebra, Printf

const D2Q5 = (c = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)], w = [1 / 3; fill(1 / 6, 4)], cs2 = 1 / 3)
const D3Q7 = (c = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)],
              w = [1 / 4; fill(1 / 8, 6)], cs2 = 1 / 4)
opp(q) = q == 1 ? 1 : iseven(q) ? q + 1 : q - 1

# 緩和率(対称、反対称)。`x = k / (C₀ c_s²)`、`Λ = nothing` は BGK
rates(x, Λ) = (ωa = 1 / (x + 0.5); (Λ === nothing ? ωa : 1 / (Λ / x + 0.5), ωa))

# ## 1. 線形安定性
# 増幅行列の固有値の絶対値の最大(波数の全方向)。`r = C₀/C`、`α = k/C`
function growth(L, r, α, u, Λ; n = 13)
    Q = length(L.w); D = length(L.c[1])
    ωs, ωa = rates(α / (r * L.cs2), Λ)
    e = [q == 1 ? 1 - r * (1 - L.w[1]) : L.w[q] * (r + sum(L.c[q] .* u) / L.cs2) for q in 1:Q]
    P = [Float64(p == opp(q)) for q in 1:Q, p in 1:Q]
    E = e * ones(Q)'
    M = I - ωs * (I + P) / 2 * (I - E) - ωa * (I - P) / 2 * (I - E)
    K = range(-π, π, n)
    return maximum(Iterators.product(ntuple(_ -> K, D)...)) do t
        maximum(abs, eigvals(Diagonal([cis(-sum(L.c[q] .* t)) for q in 1:Q]) * M))
    end
end
stable(a...; kw...) = growth(a...; kw...) < 1 + 1e-9

function stability()
    println("1. 線形安定性: 安定な最大の C₀/C(0.05 刻み、2 まで)")
    for (name, L) in (("D2Q5", D2Q5), ("D3Q7", D3Q7)), Λ in (nothing, 0.25), U in (0.0, 0.05, 0.1)
        D = length(L.c[1])
        u = ntuple(d -> U / sqrt(D), D)
        @printf("  %s %-8s |u| = %.2f:", name, Λ === nothing ? "BGK" : "TRT 1/4", U)
        for α in (0.001, 0.01, 0.1, 10.0)
            rs = 0.05:0.05:2.0
            ok = [stable(L, r, α, u, Λ; n = D == 2 ? 13 : 7) for r in rs]
            ## 安定な範囲が途切れていないかも見る
            lo, hi = findfirst(ok), findlast(ok)
            print("  α=", α, ": ", lo === nothing ? "なし" : "$(rs[lo])–$(rs[hi])$(all(ok[lo:hi]) ? "" : "(途切れあり)")")
        end
        println()
    end
end

# ## 2 次元の計算(D2Q5)。x は周期、y の両端は温度を与えた壁(中点)
mutable struct Heat
    g::Array{Float64,3}
    h::Array{Float64,3}
    C::Vector{Float64}      # y ごと
    ω::Vector{NTuple{2,Float64}}
    u::Vector{Float64}      # x 方向の速度、y ごと
    C₀::Float64
end
function Heat(nx, C, k, u, Λ, T; C₀ = minimum(C))
    s = Heat(zeros(nx, length(C), 5), zeros(nx, length(C), 5), C, [rates(3κ / C₀, Λ) for κ in k], u, C₀)
    for j in eachindex(C), i in 1:nx, q in 1:5
        s.g[i, j, q] = geq(s, q, j, T(i, j))
    end
    return s
end
geq(s, q, j, T) = q == 1 ? s.C[j] * T - 2 / 3 * s.C₀ * T :
                  (s.C₀ * T + 3 * s.C[j] * T * D2Q5.c[q][1] * s.u[j]) / 6
temperature(s, i, j) = sum(@view s.g[i, j, :]) / s.C[j]

# 1 ステップ: 衝突、移流、壁(`bottom(i)`、`top(i)` は壁の温度)
function step!(s, bottom, top)
    nx, ny, _ = size(s.g)
    @inbounds for j in 1:ny, i in 1:nx
        g1, g2, g3, g4, g5 = s.g[i, j, 1], s.g[i, j, 2], s.g[i, j, 3], s.g[i, j, 4], s.g[i, j, 5]
        T = (g1 + g2 + g3 + g4 + g5) / s.C[j]
        ωs, ωa = s.ω[j]
        e = s.C₀ * T / 6
        a = s.C[j] * T * s.u[j] / 2
        dx = ωs * ((g2 + g3) / 2 - e)
        ax = ωa * ((g2 - g3) / 2 - a)
        dy = ωs * ((g4 + g5) / 2 - e)
        ay = ωa * (g4 - g5) / 2
        p2, p3, p4, p5 = g2 - dx - ax, g3 - dx + ax, g4 - dy - ay, g5 - dy + ay
        s.h[i, j, 1] = g1 - ωs * (g1 - (s.C[j] * T - 4e))
        s.h[mod1(i + 1, nx), j, 2] = p2
        s.h[mod1(i - 1, nx), j, 3] = p3
        j < ny ? (s.h[i, j+1, 4] = p4) : (s.h[i, j, 5] = s.C₀ * top(i) / 3 - p4)
        j > 1 ? (s.h[i, j-1, 5] = p5) : (s.h[i, j, 4] = s.C₀ * bottom(i) / 3 - p5)
    end
    s.g, s.h = s.h, s.g
    return s
end

# ## 2. 接触
# 相補誤差関数(Simpson 則。標準ライブラリに無いので)
function erfc_(x)
    x < 0 && return 2 - erfc_(-x)
    x > 6 && return 0.0
    n = 400; h = x / n
    return 1 - 2 / sqrt(π) * h / 3 * sum((i in (0, n) ? 1 : isodd(i) ? 4 : 2) * exp(-(i * h)^2) for i in 0:n)
end
# 左 (T = 1) と右 (T = 0) の半無限の物体。`Rk`、`RC` は左 ÷ 右。`N` は片側の節点の数
function contact(N, Rk, RC; α = 0.02, Fo = 0.01, Λ = 0.25, C₀ = min(RC, 1.0))
    C = [fill(float(RC), N); ones(N)]
    k = α * [fill(float(Rk), N); ones(N)]
    s = Heat(1, C, k, zeros(2N), Λ, (i, j) -> j <= N ? 1.0 : 0.0; C₀)
    αl = α * Rk / RC
    nt = round(Int, Fo * N^2 / max(α, αl))
    for _ in 1:nt
        step!(s, i -> 1.0, i -> 0.0)
    end
    E = sqrt(Rk * RC); Ti = E / (1 + E)
    exact(y) = y < 0 ? 1 - erfc_(-y / (2 * sqrt(αl * nt))) / (1 + E) : Ti * erfc_(y / (2 * sqrt(α * nt)))
    T = [temperature(s, 1, j) for j in 1:2N]
    err = maximum(abs(T[j] - exact(j - N - 0.5)) for j in 1:2N)
    ## 界面の温度: 両側の節点から、流束の連続で求める
    return (; err, Ti = (k[N] * T[N] + k[N+1] * T[N+1]) / (k[N] + k[N+1]), exact = Ti, nt)
end

function contacts()
    println("2. 接触")
    for N in (50, 100, 200)
        r = contact(N, 4, 4)
        @printf("  k 比 4、C 比 4、N = %3d: 界面 %.5f(厳密 %.5f)、最大誤差 %.2e(%d ステップ)\n", N, r.Ti, r.exact, r.err, r.nt)
    end
    ## `N` と `Fo` は、遅い側の拡散長が数節点以上になり、速い側が端に届かないように選ぶ
    for (label, Rk, RC, N, Fo) in (("金属(左)と空気(右)", 1e4, 3000.0, 100, 0.01), ("アルミ(左)と水(右) ", 390.0, 0.58, 1600, 0.026)),
        Λ in (nothing, 0.25), α in (0.02, 0.002)
        r = contact(N, Rk, RC; α, Λ, Fo)
        @printf("  %s %s α = %.3f: 界面 %.5f(厳密 %.5f)、最大誤差 %.1e(%d ステップ)\n", label,
                Λ === nothing ? "BGK    " : "TRT 1/4", α, r.Ti, r.exact, r.err, r.nt)
    end
end

# ## 3. 定常の 2 層
function layers()
    println("3. 定常の 2 層(k 比 10⁴、C 比 10)")
    N = 8
    k = 0.05 * [fill(1e4, N); ones(N)]
    C = [fill(10.0, N); ones(N)]
    ## 厳密解(区分線形)から始めて、動かないことを見る
    R = N / k[1] + N / k[end]; J = 1 / R
    T(y) = y < N ? 1 - J * y / k[1] : J * (2N - y) / k[end]
    s = Heat(1, C, k, zeros(2N), 0.25, (i, j) -> T(j - 0.5))
    for _ in 1:200_000
        step!(s, i -> 1.0, i -> 0.0)
    end
    @printf("  最大誤差 %.1e\n", maximum(abs(temperature(s, 1, j) - T(j - 0.5)) for j in 1:2N))
end

# ## 4. 流れのある 2 層の流路
# `T = Re[e^{i(κx + ωt)} f(y)]`、各層で `f'' = λ² f`、`λ² = κ² + i(ω + u κ)/α`。両端で f = 1、界面で f と k f' が連続
function channel(H, α2, k2; α1 = 0.05, Pe = 20, W = 20, periods = 1.5, Λ = 0.25, solid = false, C₀ = min(1.0, k2 / α2))
    h = H ÷ 2
    C = [ones(h); fill(k2 / α2, h)]
    k = α1 * [ones(h); fill(float(k2), h)]
    U = Pe * α1 / H
    u = [fill(U, h); fill(solid ? 0.0 : U, h)]
    κ, ω = 2π / H, W * α1 / H^2
    λ1, λ2 = sqrt(κ^2 + im * (ω + u[1] * κ) / α1), sqrt(κ^2 + im * (ω + u[end] * κ) / (α1 * α2))
    A = ComplexF64[1 1 0 0; 0 0 exp(λ2*h) exp(-λ2*h); exp(λ1*h) exp(-λ1*h) -1 -1; λ1*exp(λ1*h) -λ1*exp(-λ1*h) -k2*λ2 k2*λ2]
    a = A \ ComplexF64[1, 1, 0, 0]
    f(y) = y < h ? a[1] * exp(λ1 * y) + a[2] * exp(-λ1 * y) : a[3] * exp(λ2 * (y - h)) + a[4] * exp(-λ2 * (y - h))
    T(x, y, t) = real(cis(κ * x + ω * t) * f(y))
    s = Heat(H, C, k, u, Λ, (i, j) -> T(i, j - 0.5, 0); C₀)
    nt = round(Int, periods * 2π / ω)
    for n in 1:nt
        ## 壁のリンクの中央を通るのは半ステップ目
        w = i -> cos(κ * i + ω * (n - 0.5))
        step!(s, w, w)
    end
    d = [temperature(s, i, j) - T(i, j - 0.5, nt) for i in 1:H, j in 1:H]
    e = [T(i, j - 0.5, nt) for i in 1:H, j in 1:H]
    return sqrt(sum(abs2, d) / sum(abs2, e))
end

function channels()
    println("4. 流れのある 2 層の流路(相対 L2 誤差)")
    for (α2, k2, solid) in ((10, 100, false), (2, 3, false), (10, 100, true), (1, 0.4, true))
        e = [channel(H, α2, k2; solid) for H in (16, 32, 64)]
        @printf("  α 比 %g、k 比 %g、C 比 %.2g、%s: H = 16、32、64 で %.2e、%.2e、%.2e(次数 %.2f、%.2f)\n", α2, k2, k2 / α2,
                solid ? "片側は静止した固体" : "両層とも流れる  ", e..., log2(e[1] / e[2]), log2(e[2] / e[3]))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    parts = Dict("1" => stability, "2" => contacts, "3" => layers, "4" => channels)
    for p in (isempty(ARGS) ? ("1", "2", "3", "4") : ARGS)
        parts[p]()
    end
end

# ## 結果(2026-12-28)
#
# 1. **安定性**(一様な媒質): 安定な範囲の上端は D2Q5 で `C₀ = 1.5 C`(`= C/(1 − w_0)`)、D3Q7 で `1.3 C`(0.05 刻み。
#    `C/(1 − w_0)` は 1.33)で、`α = k/C` = 0.001–10、|u| ≤ 0.1 によらない。下端は TRT(Λ = 1/4)では調べた最小の 0.05 まで
#    安定、BGK では流れが速く `α` が小さいとき(|u| = 0.1、α = 0.001)に `C₀/C` ≥ 0.2–0.25 が要る。
#    → `C₀ = min(C)` と TRT を使えば、上限はどの節点でも守られる。界面での安定性は 2–4 の計算で見ただけ。
# 2. **接触**: k 比 4、C 比 4 で界面の温度は 0.80000(厳密 0.8。`C` の比を無視すると 0.5 か 0.667)。最大誤差は
#    N = 50、100、200 で 5.3e-4、1.3e-4、3.3e-5(2 次)。金属と空気(k 比 10⁴、C 比 3000)では TRT 4.7e-4、
#    BGK 1.5e-3(α = 0.02)。アルミと水(k 比 390、C 比 0.58)は 1.4e-4–3.2e-4 で、BGK と TRT の優劣は決まらない。
# 3. **定常の 2 層**(k 比 10⁴): 厳密解からのずれは 20 万ステップ後に 1.4e-14。
# 4. **流れのある 2 層**: 相対誤差は H = 64 で 2.2e-3–2.6e-3、次数は 1.97。片側を静止した固体にしても同じ。
