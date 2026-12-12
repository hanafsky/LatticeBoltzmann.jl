# 検証問題: 2次元Taylor-Green減衰渦、Re = 100 のlid-driven cavity、3次元のABC流れ。
# test/runtests.jl の末尾から読み込まれる。単独で `include` しても動く。

using LatticeBoltzmann
using Test

# ---------------------------------------------------------------------------------------
# Taylor-Green減衰渦
#
# 周期 N の正方領域、波数 k = 2π/N、x = i - 1, y = j - 1 で
#
#   u =  -u0 cos(kx) sin(ky) exp(-2νk²t)
#   v =   u0 sin(kx) cos(ky) exp(-2νk²t)
#   p = -(u0²/4) (cos(2kx) + cos(2ky)) exp(-4νk²t),   ρ = 1 + 3p
#
# は非圧縮Navier-Stokes方程式の厳密解。
# ---------------------------------------------------------------------------------------

function taylor_green(N, u0, ν, i, j, t)
    k = 2π / N
    x, y = i - 1, j - 1
    d = exp(-2ν * k^2 * t)
    u = -u0 * cos(k * x) * sin(k * y) * d
    v = u0 * sin(k * x) * cos(k * y) * d
    ρ = 1 - 3 * u0^2 / 4 * (cos(2k * x) + cos(2k * y)) * d^2
    ## ひずみ速度は対角成分だけが残る: ∂u/∂x = -∂v/∂y = a
    a = u0 * k * sin(k * x) * sin(k * y) * d
    return (; ρ, u, v, a)
end

# 時刻 t = nsteps での速度の相対L2誤差。`nonequilibrium = false` なら平衡分布だけで
# 初期化して走らせる。
function taylor_green_error(N; ν, u0, nsteps, collision = BGK(; ν), nonequilibrium = true,
                            T = Float64)
    init = (i, j) -> taylor_green(N, u0, ν, i, j, 0)
    sim = Simulation(D2Q9(), (N, N); collision, T,
                     density = (i, j) -> init(i, j).ρ,
                     velocity = (i, j) -> (init(i, j).u, init(i, j).v), nonequilibrium)
    step!(sim, nsteps)
    u = velocity(sim)
    num = den = 0.0
    for j in 1:N, i in 1:N
        s = taylor_green(N, u0, ν, i, j, nsteps)
        num += (u[i, j, 1] - s.u)^2 + (u[i, j, 2] - s.v)^2
        den += s.u^2 + s.v^2
    end
    return sqrt(num / den)
end

# ---------------------------------------------------------------------------------------
# Lid-driven cavity
#
# 参照値: Ghia, Ghia & Shin (1982), J. Comput. Phys. 48, 387-411 の Table I(u、鉛直中心線)と
# Table II(v、水平中心線)の Re = 100、400 の列。速度はlidの速度で無次元化してあり、両端の壁上の点は
# 除いた。原論文の表は見ていないが、転載どうしで値が一致することを確かめた(Table I は ivan-pi の gist と
# OpenCMISS の例題の ghia.txt の2つ、Table II は gist、musubi の参照データ、roomate/Lattice-Boltzmann-Method の
# 3つ。2026-12-13。docs/references.md)。
# Re = 400 の Table II の x = 0.9063 の値(-0.23827)は、転載元に「おそらく誤り」と注記があり、前後の
# 点とも合わないので NaN にして比較から外す。
# ---------------------------------------------------------------------------------------

const GHIA_Y = [0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5000,
                0.4531, 0.2813, 0.1719, 0.1016, 0.0703, 0.0625, 0.0547]
const GHIA_X = [0.9688, 0.9609, 0.9531, 0.9453, 0.9063, 0.8594, 0.8047, 0.5000,
                0.2344, 0.2266, 0.1563, 0.0938, 0.0781, 0.0703, 0.0625]
const GHIA_U = Dict(
    100 => [0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332, -0.13641, -0.20581,
            -0.21090, -0.15662, -0.10150, -0.06434, -0.04775, -0.04192, -0.03717],
    400 => [0.75837, 0.68439, 0.61756, 0.55892, 0.29093, 0.16256, 0.02135, -0.11477,
            -0.17119, -0.32726, -0.24299, -0.14612, -0.10338, -0.09266, -0.08186])
const GHIA_V = Dict(
    100 => [-0.05906, -0.07391, -0.08864, -0.10313, -0.16914, -0.22445, -0.24533, 0.05454,
            0.17527, 0.17507, 0.16077, 0.12317, 0.10890, 0.10091, 0.09233],
    400 => [-0.12146, -0.15663, -0.19254, -0.22847, NaN, -0.44993, -0.38598, 0.05186,
            0.30174, 0.30203, 0.28124, 0.22965, 0.20920, 0.19713, 0.18360])

# 参照値が NaN の点(比較から外した点)を飛ばした最大の差。計算値は全点で有限であることを求める
function ghia_maxdiff(a, b)
    length(a) == length(b) || throw(DimensionMismatch("参照値と計算値の点の数が違う"))
    all(isfinite, a) || return Inf
    return maximum(abs(x - y) for (x, y) in zip(a, b) if !isnan(y))
end

# 一辺が流体節点 N 個の正方cavity。四辺を固体節点で囲み、上辺だけが速度 (U, 0) で動く。
# 壁は固体節点と流体節点の中間にあるので、流体節点 i の座標は x = (i - 3/2) / N。
# `lidspeed(i, n)` で lid に沿った速度の分布を変えられる(既定は隅の固体節点を含めて一様)。
function cavity(N; Re = 100, U = 0.1, T = Float64, collision = TRT(ν = U * N / Re),
                streaming = TwoGrid(), lidspeed = (i, n) -> U)
    n = N + 2
    wall = (i, j) -> i == 1 || i == n || j == 1 || j == n
    lid = (i, j) -> j == n ? (lidspeed(i, n), 0) : (0, 0)
    return Simulation(D2Q9(), (n, n); collision, T, streaming, solid = wall, wall_velocity = lid)
end

# 壁上の値 `lo`, `hi` を両端に足した分布を、座標 `s` (0から1) に線形補間する。
function interpolate_profile(values, lo, hi, s)
    N = length(values)
    xs = [0.0; ((1:N) .- 0.5) ./ N; 1.0]
    vs = [lo; values; hi]
    k = clamp(searchsortedlast(xs, s), 1, N + 1)
    θ = (s - xs[k]) / (xs[k+1] - xs[k])
    return (1 - θ) * vs[k] + θ * vs[k+1]
end

# 中心線上の速度分布を lid の速度で無次元化して返す。N が偶数だと中心線は節点の間に来るので、
# 両隣の列(行)を平均する。
function cavity_centerlines(sim, U)
    vel = velocity(sim)
    N = size(sim)[1] - 2
    fluid = 2:N+1
    mid = isodd(N) ? [(N + 3) ÷ 2] : [N ÷ 2 + 1, N ÷ 2 + 2]
    u = [sum(vel[i, j, 1] for i in mid) / length(mid) for j in fluid] ./ U
    v = [sum(vel[i, j, 2] for j in mid) / length(mid) for i in fluid] ./ U
    return (; u = y -> interpolate_profile(u, 0.0, 1.0, y), v = x -> interpolate_profile(v, 0.0, 0.0, x))
end

# ---------------------------------------------------------------------------------------
# Arnold-Beltrami-Childress (ABC) 流れ
#
# 周期 N の立方領域、波数 k = 2π/N で
#
#   u = u0 exp(-νk²t) (sin kz + cos ky, sin kx + cos kz, sin ky + cos kx),   p = -|u|²/2
#
# は渦度が速度に比例するBeltrami流れで、非圧縮Navier-Stokes方程式の厳密解。3次元の
# Taylor-Green渦と違って閉じた形の解があるので、3次元の収束次数を参照データなしで確かめられる。
# ---------------------------------------------------------------------------------------

function abc(N, u0, ν, I, t)
    k = 2π / N
    x, y, z = (I .- 1) .* k
    d = u0 * exp(-ν * k^2 * t)
    return (d * (sin(z) + cos(y)), d * (sin(x) + cos(z)), d * (sin(y) + cos(x)))
end

function abc_error(lattice, N; ν, u0, nsteps, kwargs...)
    sim = Simulation(lattice, (N, N, N); T = Float64,
                     density = (I...) -> 1 - 3 * sum(abs2, abc(N, u0, ν, I, 0)) / 2,
                     velocity = (I...) -> abc(N, u0, ν, I, 0), kwargs...)
    step!(sim, nsteps)
    u = velocity(sim)
    num = den = 0.0
    for I in CartesianIndices((N, N, N))
        e = abc(N, u0, ν, Tuple(I), nsteps)
        num += sum(abs2, ntuple(d -> u[I, d] - e[d], 3))
        den += sum(abs2, e)
    end
    return sqrt(num / den)
end

@testset "検証問題" begin
    @testset "Taylor-Green減衰渦 2次収束 $(nameof(typeof(op)))" for op in (BGK(ν = 0.05), TRT(ν = 0.05))
        ## 拡散スケーリング: ν を固定して u0 ∝ 1/N、ステップ数 ∝ N²。Mach数も格子幅に比例して
        ## 下がるので、圧縮性の誤差 O(Ma²) も格子幅の2乗で減る。
        ## N²/4 ステップは減衰の時定数 1/(2νk²) の約 0.99 倍で、速度は約 1/e に減衰している。
        ν = viscosity(op)
        tg(N; kwargs...) = taylor_green_error(N; ν, u0 = 0.16 / N, nsteps = N^2 ÷ 4, collision = op, kwargs...)

        ## 平衡分布だけで初期化。初期の非平衡部分の欠落が誤差に乗るが、格子幅の2乗で減る
        plain = map(N -> tg(N; nonequilibrium = false), (16, 32, 64))
        @test plain[1] < 5e-2
        @test 3.9 < plain[1] / plain[2] < 4.1
        @test 3.9 < plain[2] / plain[3] < 4.1

        ## 既定の初期化(速度の勾配から非平衡部分も与える)では、次数は同じまま誤差が小さくなる
        ## (BGKで約1/18、TRTで約1/2)。残る誤差には音波の成分が混ざって係数が揺れるので、
        ## 比の許容幅は広めに取る
        errs = map(tg, (32, 64, 128))
        @test errs[1] < plain[2] / 2
        @test errs[2] < plain[3] / 2
        @test 3.8 < errs[1] / errs[2] < 4.6
        @test 3.8 < errs[2] / errs[3] < 4.3
    end

    @testset "Lid-driven cavity Re = $Re" for (Re, nsteps, tol) in ((100, 20_000, 0.0075), (400, 40_000, 0.03))
        ## N = 64 で参照値との最大の差を5千〜1万ステップごとに見ると、Re = 100 は1万5千ステップ以降、
        ## Re = 400 は4万ステップ以降、表示の桁(1e-5)で変わらない(2026-12-13 の実測。動く壁の補正を
        ## 基準の密度で行う修正(issue #83)の後)。その値は Re = 100 で u 0.0054、v 0.0037、Re = 400 で
        ## u 0.0208、v 0.0233(lid の速度が単位。修正の前は Re = 100 で u 0.0050、v 0.0034。Re = 400 は
        ## N = 64 では解像が足りず、N = 128 で 0.008 程度。scripts/02_taylor_green_cavity.jl)。
        ## 6万ステップまで同じ値のまま(修正の前は数万ステップ後に増える不安定があった)。
        N, U = 64, 0.1
        sim = cavity(N; Re, U)
        step!(sim, nsteps)
        line = cavity_centerlines(sim, U)
        @test ghia_maxdiff(line.u.(GHIA_Y), GHIA_U[Re]) < tol
        @test ghia_maxdiff(line.v.(GHIA_X), GHIA_V[Re]) < tol
        ## 壁は質量を通さない
        fluid = .!issolid(sim)
        @test sum(density(sim)[fluid]) ≈ count(fluid) rtol = 1e-10
    end

    @testset "Lid-driven cavity の長時間の安定 $(nameof(typeof(streaming)))" for
        streaming in (TwoGrid(), EsotericPull())

        ## issue #83。動く壁の補正に節点の密度を使っていたときは、1ステップごとに符号の変わる
        ## 縞状のモードが成長し、この条件では約6万2千ステップで発散した
        ## (scripts/25_cavity_instability.jl)。補正は基準の密度 1 で行う。
        N, U = 16, 0.1
        sim = cavity(N; U, streaming)
        step!(sim, 90_000)
        u1 = velocity(sim)
        step!(sim, 10_000)
        u2 = velocity(sim)
        fluid = .!issolid(sim)
        @test all(isfinite, u2)
        @test maximum(abs, u2[fluid, :]) < U
        ## 定常に収束している(1万ステップでの変化が丸め誤差の程度)。成長していたモードは1ステップごとに
        ## 符号が変わるので、偶数ステップの差では見えない。1ステップの差も見る
        @test maximum(abs, u2 .- u1) < 1e-12
        step!(sim, 1)
        @test maximum(abs, velocity(sim) .- u2) < 1e-12
        @test sum(density(sim)[fluid]) ≈ count(fluid) rtol = 1e-12
    end

    @testset "lid の速度が一様でない cavity の質量" begin
        ## 隣りあう lid の節点の斜めのリンクの補正は、全体で足すと打ち消し合う。節点ごとに違う密度を
        ## 掛けていたときは打ち消し合わず、lid の速度が場所によって違うと(隅を止める、滑らかな分布)
        ## 質量が増えていった(issue #83)
        N, U = 16, 0.1
        for lidspeed in ((i, n) -> i <= 2 || i >= n - 1 ? 0.0 : U,
                         (i, n) -> U * max(0.0, 1 - (2 * (i - 1.5) / N - 1)^8))
            sim = cavity(N; U, lidspeed)
            step!(sim, 5000)
            fluid = .!issolid(sim)
            @test all(isfinite, velocity(sim))
            @test sum(density(sim)[fluid]) ≈ count(fluid) rtol = 1e-12
        end
    end
    @testset "ABC流れ 2次収束 $(nameof(typeof(lat))) $(nameof(typeof(op)))" for
        lat in (D3Q19(), D3Q27()), op in (BGK(ν = 0.05), TRT(ν = 0.05))

        ## 拡散スケーリング。N = 64 まで取ると比は 4.06(BGK)、3.91(TRT)になるが
        ## (scripts/05_abc_flow.jl)、時間がかかるのでここでは N = 16, 32 だけを見る
        ν = viscosity(op)
        err(N; kwargs...) = abc_error(lat, N; ν, u0 = 0.08 / N, nsteps = N^2 ÷ 4, collision = op, kwargs...)
        e16, e32 = err(16), err(32)
        @test e32 < 2e-3
        @test 3.4 < e16 / e32 < 4.4
        ## その場で書き換えるstreamingでも同じ誤差になる
        @test err(16; streaming = EsotericPull()) ≈ e16 rtol = 1e-8
    end
end
