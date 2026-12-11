# 検証問題: 2次元Taylor-Green減衰渦と、Re = 100 のlid-driven cavity。
# test/runtests.jl の末尾から読み込まれる。単独で `include` しても動く。

using LatticeBoltzmann
using LatticeBoltzmann: equilibrium, SVector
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

# `Simulation` のコンストラクタは平衡分布でしか初期化できないので、非平衡部分を足した分布で
# `sim.f` を上書きする。Chapman-Enskog展開の1次の非平衡部分は
#
#   f_q^neq = -3 τ w_q ρ (c_q c_q : ∇u) = -3 τ w_q ρ a (c_qx² - c_qy²)
#
# `sim.f` が持つのは衝突後の分布で、`velocity(sim)` や次のステップはそれを1回流してから
# モーメントを取る。そこで時刻 t = -1 の衝突後の分布 f^eq + (1 - ω) f^neq を入れておくと、
# n ステップ後の `velocity(sim)` が時刻 t = n の場になる。
function set_taylor_green!(sim, u0, ν)
    lat = sim.lattice
    N = size(sim)[1]
    T = eltype(sim)
    c, w = velocities(lat), weights(lat, T)
    τ = 3ν + 1 / 2
    f = Array(sim.f)
    for j in 1:N, i in 1:N
        s = taylor_green(N, u0, ν, i, j, -1)
        feq = equilibrium(T(s.ρ - 1), SVector{2,T}(s.u, s.v), lat) # 重みを引いた形
        for q in 1:nq(lat)
            fneq = -3τ * w[q] * s.ρ * s.a * (c[q][1]^2 - c[q][2]^2)
            f[i, j, q] = feq[q] + (1 - 1 / τ) * fneq
        end
    end
    copyto!(sim.f, f)
    return sim
end

# 時刻 t = nsteps での速度の相対L2誤差。`nonequilibrium = false` ならコンストラクタの
# 平衡分布による初期化のまま走らせる。
function taylor_green_error(N; ν, u0, nsteps, collision = BGK(; ν), nonequilibrium = true,
                            T = Float64)
    init = (i, j) -> taylor_green(N, u0, ν, i, j, 0)
    sim = Simulation(D2Q9(), (N, N); collision, T,
                     density = (i, j) -> init(i, j).ρ,
                     velocity = (i, j) -> (init(i, j).u, init(i, j).v))
    nonequilibrium && set_taylor_green!(sim, u0, ν)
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
# 参照値: Ghia, Ghia & Shin (1982), J. Comput. Phys. 48, 387-411 の Table I, II の Re = 100 の列。
# 数値は次の転載から取得した(2026-12-11 取得、両端の壁上の点は除いた):
#   Table I  (u, 鉛直中心線): https://gist.github.com/ivan-pi/3e9326d18a366ffe6a8e5bfda6353219
#   Table II (v, 水平中心線): https://gist.github.com/ivan-pi/caa6c6737d36a9140fbcf2ea59c78b3c
# 速度はlidの速度で無次元化してある。
# ---------------------------------------------------------------------------------------

const GHIA_RE100_Y = [0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5000,
                      0.4531, 0.2813, 0.1719, 0.1016, 0.0703, 0.0625, 0.0547]
const GHIA_RE100_U = [0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332, -0.13641, -0.20581,
                      -0.21090, -0.15662, -0.10150, -0.06434, -0.04775, -0.04192, -0.03717]
const GHIA_RE100_X = [0.9688, 0.9609, 0.9531, 0.9453, 0.9063, 0.8594, 0.8047, 0.5000,
                      0.2344, 0.2266, 0.1563, 0.0938, 0.0781, 0.0703, 0.0625]
const GHIA_RE100_V = [-0.05906, -0.07391, -0.08864, -0.10313, -0.16914, -0.22445, -0.24533, 0.05454,
                      0.17527, 0.17507, 0.16077, 0.12317, 0.10890, 0.10091, 0.09233]

# 一辺が流体節点 N 個の正方cavity。四辺を固体節点で囲み、上辺だけが速度 (U, 0) で動く。
# 壁は固体節点と流体節点の中間にあるので、流体節点 i の座標は x = (i - 3/2) / N。
function cavity(N; Re = 100, U = 0.1, T = Float64, collision = TRT(ν = U * N / Re))
    n = N + 2
    wall = (i, j) -> i == 1 || i == n || j == 1 || j == n
    lid = (i, j) -> j == n ? (U, 0) : (0, 0)
    return Simulation(D2Q9(), (n, n); collision, T, solid = wall, wall_velocity = lid)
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

@testset "検証問題" begin
    @testset "Taylor-Green減衰渦 2次収束 $(nameof(typeof(op)))" for op in (BGK(ν = 0.05), TRT(ν = 0.05))
        ## 拡散スケーリング: ν を固定して u0 ∝ 1/N、ステップ数 ∝ N²。Mach数も格子幅に比例して
        ## 下がるので、圧縮性の誤差 O(Ma²) も格子幅の2乗で減る。
        ## N²/4 ステップは減衰の時定数 1/(2νk²) の約 0.99 倍で、速度は約 1/e に減衰している。
        ν = viscosity(op)
        tg(N; kwargs...) = taylor_green_error(N; ν, u0 = 0.16 / N, nsteps = N^2 ÷ 4, collision = op, kwargs...)

        ## コンストラクタの平衡分布による初期化のまま。初期の非平衡部分の欠落と、最初の
        ## streamingによる1ステップ分の時刻のずれが誤差に乗るが、どちらも格子幅の2乗で減る
        plain = map(N -> tg(N; nonequilibrium = false), (16, 32, 64))
        @test plain[1] < 5e-2
        @test 3.9 < plain[1] / plain[2] < 4.1
        @test 3.9 < plain[2] / plain[3] < 4.1

        ## 非平衡部分を含めて初期化すると、次数は同じまま誤差が数分の1以下になる。
        ## 残る誤差には音波の成分が混ざって係数が揺れるので、比の許容幅は広めに取る
        errs = map(tg, (32, 64, 128))
        @test errs[1] < plain[2] / 3
        @test errs[2] < plain[3] / 3
        @test 3.8 < errs[1] / errs[2] < 4.3
        @test 3.8 < errs[2] / errs[3] < 4.3
    end

    @testset "Lid-driven cavity Re = 100" begin
        N, U = 64, 0.1
        sim = cavity(N; U)
        step!(sim, 20_000)
        line = cavity_centerlines(sim, U)
        ## 15000ステップで定常に達している。参照値との差は lid の速度の 0.5% 程度
        @test maximum(abs, line.u.(GHIA_RE100_Y) .- GHIA_RE100_U) < 0.01
        @test maximum(abs, line.v.(GHIA_RE100_X) .- GHIA_RE100_V) < 0.01
        ## 壁は質量を通さない
        fluid = .!issolid(sim)
        @test sum(density(sim)[fluid]) ≈ count(fluid) rtol = 1e-10
    end
end
