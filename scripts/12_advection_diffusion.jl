# # スカラーの移流拡散: 第二の分布 (D2Q5, D3Q7)
#
# 気液二相流(phase field)や熱の計算では、流体の分布とは別に、スカラー場 `φ` を運ぶ
# 第二の分布が要る。その土台として、与えられた速度場 `u` で
#
#     ∂φ/∂t + ∇·(φ u) = κ ∇²φ
#
# を解く `ScalarField` を作った。ここではその精度を解析解と比べて確かめる。
#
# - 格子は軸方向だけの D2Q5 / D3Q7。平衡分布は速度について線形 `g_q^eq = w_q φ (1 + c_q·u / c_s²)`
# - 拡散係数は `κ = c_s² (τ - 1/2)`。`c_s²` は D2Q5 で 1/3、D3Q7 で 1/4
# - 衝突は BGK(`Λ = nothing`)か TRT(magic parameter `Λ`)。TRT では反対称成分の緩和が `κ` を決める
# - 固体節点との間は halfway bounce-back(流束ゼロ)

using LatticeBoltzmann
using Printf

# ## 1. 純拡散: 正弦波の減衰
#
# `φ = 1 + a sin(kx)` は `exp(-κ k² t)` で減衰する。格子を細かくするとき `κ` を固定して
# 時間を `N²` に比例させる(拡散スケーリング)。減衰率は、ステップ数 `t` の前後の
# Fourier 係数の比から求める。

fourier(φ, k) = sum(φ[I] * cis(-k * (I[1] - 1)) for I in CartesianIndices(φ)) / length(φ)

function sine_decay(lattice, N; κ, Λ, u = 0.0, periods = 0.05, T = Float64)
    D = spacedim(lattice)
    dims = (N, ntuple(_ -> 4, D - 1)...)
    k = 2π / N
    field = ScalarField(lattice, dims; κ, Λ, T, velocity = (u, ntuple(_ -> 0.0, D - 1)...),
                        initial = (I...) -> 1 + 0.1 * sin(k * (I[1] - 1)))
    a0 = fourier(scalar(field), k)
    nsteps = round(Int, periods * N^2 / κ)
    step!(field, nsteps)
    a1 = fourier(scalar(field), k)
    return -log(abs(a1) / abs(a0)) / (k^2 * nsteps)   # 実効的な拡散係数
end

println("純拡散: 実効的な拡散係数の相対誤差 (κ = 0.1)")
println("  格子   Λ        N=16        N=32        N=64      次数")
for lattice in (D2Q5(), D3Q7()), Λ in (nothing, 1 / 4, 1 / 6, 1 / 12)
    errs = [abs(sine_decay(lattice, N; κ = 0.1, Λ) / 0.1 - 1) for N in (16, 32, 64)]
    order = log2(errs[2] / errs[3])
    @printf("  %s  %-7s %10.3e  %10.3e  %10.3e  %5.2f\n", nameof(typeof(lattice)),
            Λ === nothing ? "BGK" : @sprintf("%.4f", Λ), errs..., order)
end

# 読み方: どの衝突でも2次収束する。誤差の大きさは `Λ` で変わり、D2Q5 では `Λ = 1/6` の誤差が
# 1桁以上小さい(D3Q7 ではそこまでの差は出ない)。

# ## 2. 速度による拡散係数の誤差
#
# 平衡分布が速度について線形なので、流れの方向の実効的な拡散係数に `O(u²)` の誤差が出る。
# 一様流に乗せた正弦波の減衰率で測る。

println("\n一様流中の実効的な拡散係数 (D2Q5, N = 64, κ = 0.1)")
println("  Λ        u       κ_eff/κ - 1    (κ_eff - κ)/u²")
for Λ in (nothing, 1 / 4, 1 / 6), u in (0.0, 0.05, 0.1, 0.2)
    κeff = sine_decay(D2Q5(), 64; κ = 0.1, Λ, u)
    @printf("  %-7s  %.2f   %+11.3e    %s\n", Λ === nothing ? "BGK" : @sprintf("%.4f", Λ), u,
            κeff / 0.1 - 1, u == 0 ? "" : @sprintf("%+.4f", (κeff - 0.1) / u^2))
end

# 読み方: `(κ_eff - κ)/u²` はほぼ一定で `-(τ - 1/2)`(κ = 0.1 の D2Q5 で -0.3)に近い。つまり
# 流れの方向の拡散係数は `κ (1 - u²/c_s²)` になり、`u = 0.1` で約3%小さい。`Λ` にはよらない。
# 速度を小さく保つか、あとで平衡分布の対称成分に `u²` の項を足すことで抑えられる(未実装)。

# ## 3. 一様流中の Gauss 分布
#
# 幅 `σ₀` の Gauss 分布は、速度 `u` で動きながら `σ² = σ₀² + 2κt` で広がる。周期領域なので
# 解析解は周期的な像の和で作る。
#
# 初期の分布には、平衡分布に加えて拡散の流束にあたる非平衡部分 `-(τ - 1) w_q c_q·∇φ` を
# 入れている(`nonequilibrium = true`、既定)。平衡分布だけで始めると、流束が立ち上がるまでの
# 数ステップの分だけ、分散が `2τ(1 - τ) c_s²` ずれる(test/scalar.jl で確かめている)。

function gaussian(x, x0, σ2, L)
    s = 0.0
    for m in -3:3
        s += exp(-(x - x0 + m * L)^2 / (2σ2))
    end
    return s
end

function gaussian_solution(dims, x0, σ0, u, κ, t)
    σ2 = σ0^2 + 2κ * t
    return [prod(sqrt(σ0^2 / σ2) * gaussian(I[d], x0[d] + u[d] * t, σ2, dims[d]) for d in eachindex(dims))
            for I in CartesianIndices(dims)]
end

# 重心と分散。周期領域なので、解析解の中心のまわりで折り返して測る。
function moments_about(φ, center)
    dims = size(φ)
    wrap(x, c, L) = mod(x - c + L / 2, L) - L / 2
    m = sum(φ)
    mean = ntuple(d -> sum(φ[I] * wrap(I[d], center[d], dims[d]) for I in CartesianIndices(φ)) / m,
                  length(dims))
    var = ntuple(d -> sum(φ[I] * (wrap(I[d], center[d], dims[d]) - mean[d])^2
                          for I in CartesianIndices(φ)) / m, length(dims))
    return mean, var
end

function gaussian_run(lattice, N; κ, Λ, u, σ0, nsteps, T = Float64, backend = CPU())
    D = spacedim(lattice)
    dims = ntuple(_ -> N, D)
    x0 = ntuple(_ -> N / 2, D)
    field = ScalarField(lattice, dims; κ, Λ, T, backend, velocity = u,
                        initial = (I...) -> prod(gaussian(I[d], x0[d], σ0^2, dims[d]) for d in 1:D))
    step!(field, nsteps)
    φ = scalar(field)
    exact = gaussian_solution(dims, x0, σ0, u, κ, nsteps)
    center = ntuple(d -> x0[d] + u[d] * nsteps, D)
    mean, var = moments_about(φ, center)
    return (; l2 = sqrt(sum(abs2, φ .- exact) / sum(abs2, exact)), mean, var,
            var_exact = σ0^2 + 2κ * nsteps, mass = sum(φ) / sum(exact))
end

println("\n一様流中の Gauss 分布(拡散スケーリング: σ₀ ∝ N、u ∝ 1/N、t ∝ N²、κ = 0.05)")
println("  格子   Λ        N    L2誤差      重心のずれ(x)   分散の相対誤差(x)")
for (lattice, Ns, σ, t) in ((D2Q5(), (64, 128, 256), 4, 200), (D3Q7(), (24, 48, 96), 2, 60)),
    Λ in (nothing, 1 / 4, 1 / 6)

    D = spacedim(lattice)
    for N in Ns
        s = N / Ns[1]
        u = ntuple(d -> (0.08, 0.04, -0.06)[d] / s, D)
        r = gaussian_run(lattice, N; κ = 0.05, Λ, u, σ0 = σ * s, nsteps = round(Int, t * s^2))
        @printf("  %s  %-7s %4d  %10.3e  %+10.3e     %+10.3e\n", nameof(typeof(lattice)),
                Λ === nothing ? "BGK" : @sprintf("%.4f", Λ), N, r.l2, r.mean[1], r.var[1] / r.var_exact - 1)
    end
end

# 読み方: L2誤差は格子を2倍にするごとに約1/4になる(2次収束)。重心は解析解の位置
# (速度 × 時間)から格子幅の1/100以下しかずれない。分散の誤差は、上で見た `u²` に比例する拡散係数の誤差が主で、
# `u ∝ 1/N` で小さくしているので、2次元では同じく1/4ずつ減る。3次元では減り方がそれより遅い。
# 原因は調べていない(領域が分布の幅の4倍弱しかなく、折り返して測る分散に裾が効いている可能性がある)。

# ## 3b. BGK か TRT か
#
# 同じ Gauss 分布(N = 64、u = (0.08, 0.04)、σ₀ = 4、t = 10/κ)の L2 誤差と、純拡散の正弦波
# (N = 32)の拡散係数の誤差を、`κ` と `Λ` を変えて並べる。

println("\nΛ による違い (D2Q5)")
println("  κ      Λ        Gauss分布のL2誤差   純拡散の κ_eff/κ - 1")
for κ in (0.01, 0.05, 0.3), Λ in (nothing, 1 / 4, 3 / 16, 1 / 6, 1 / 12)
    r = gaussian_run(D2Q5(), 64; κ, Λ, u = (0.08, 0.04), σ0 = 4, nsteps = round(Int, 10 / κ))
    @printf("  %.2f   %-7s  %10.3e         %+10.3e\n", κ, Λ === nothing ? "BGK" : @sprintf("%.4f", Λ),
            r.l2, sine_decay(D2Q5(), 32; κ, Λ) / κ - 1)
end

# 読み方: 純拡散だけなら TRT(`Λ = 1/6` から `3/16`)の誤差が小さい。移流のある Gauss 分布では、
# 調べた範囲で BGK の誤差が最も小さく、`κ` が小さい(τ が 1/2 に近い)ほど差が大きい。
# 下の Taylor 分散(壁とせん断のある流れ)では逆に TRT(`Λ = 1/4`)の誤差が BGK の約1/4になる。
# どの場合にも一番良いという `Λ` は無かったので、既定は BGK にして、`Λ` は選べるようにしている。

# ## 4. 壁(bounce-back)での流束ゼロ
#
# 最後の軸の両端を固体にする。壁は固体節点と流体節点の中間にあり、流路幅は `H = n - 2`、
# 壁からの距離は `y = j - 3/2`。流束ゼロの壁の間では `cos(π y / H)` が `exp(-κ (π/H)² t)` で減衰する。

function wall_mode(lattice, H; κ, Λ, periods = 0.05, T = Float64)
    D = spacedim(lattice)
    n = H + 2
    dims = (ntuple(_ -> 4, D - 1)..., n)
    k = π / H
    wall = (I...) -> I[end] == 1 || I[end] == n
    field = ScalarField(lattice, dims; κ, Λ, T, solid = wall,
                        initial = (I...) -> 1 + 0.1 * cos(k * (I[end] - 1.5)))
    amplitude(φ) = sum((φ[I] - 1) * cos(k * (I[D] - 1.5)) for I in CartesianIndices(φ) if !wall(Tuple(I)...))
    a0 = amplitude(scalar(field))
    total0 = sum(scalar(field)[.!issolid(field)])
    nsteps = round(Int, periods * (2H)^2 / κ)
    step!(field, nsteps)
    φ = scalar(field)
    return -log(amplitude(φ) / a0) / (k^2 * nsteps), sum(φ[.!issolid(field)]) / total0 - 1
end

println("\n流束ゼロの壁の間の拡散: 実効的な拡散係数の相対誤差 (κ = 0.1)")
println("  格子   Λ        H=8         H=16        H=32      次数   総量の変化(H=32)")
for lattice in (D2Q5(), D3Q7()), Λ in (nothing, 1 / 4, 1 / 6, 3 / 16)
    res = [wall_mode(lattice, H; κ = 0.1, Λ) for H in (8, 16, 32)]
    errs = [abs(r[1] / 0.1 - 1) for r in res]
    @printf("  %s  %-7s %10.3e  %10.3e  %10.3e  %5.2f   %+.1e\n", nameof(typeof(lattice)),
            Λ === nothing ? "BGK" : @sprintf("%.4f", Λ), errs..., log2(errs[2] / errs[3]), res[3][2])
end

# ## 5. 流体との一方向連成: Poiseuille 流れの中の Taylor 分散
#
# 平行平板間(幅 `H`)の Poiseuille 流れの中では、断面で平均した濃度は平均流速 `U` で流れ、
# 流れ方向に実効的な拡散係数
#
#     K = κ (1 + Pe² / 210),   Pe = U H / κ
#
# で広がる(Taylor-Aris 分散)。成り立つのは、断面方向の拡散の時間 `H² / κ` より長い時間で、
# 流れ方向の変化が緩やかなとき。流れ方向の正弦波 `sin(kx)` で始め、断面平均の Fourier 係数の
# 減衰率と位相速度を、初期の過渡を捨ててから測る。
#
# 流体は `Simulation`(D2Q9、TRT)を外力で駆動し、解析解の放物線から始める。毎ステップ
# 「流体を1ステップ → その速度場でスカラーを1ステップ」と進める。

function taylor_dispersion(H, L; κ, U, Λ = nothing, ν = 1 / 6, T = Float64, backend = CPU(),
                           transient = 4, measure = 4, lattice = D2Q5())
    n = H + 2
    wall = (i, j) -> j == 1 || j == n
    gforce = 12ν * U / H^2
    sim = Simulation(D2Q9(), (L, n); collision = TRT(ν = ν), T, backend, force = (gforce, 0),
                     solid = wall,
                     velocity = (i, j) -> (gforce / (2ν) * (j - 1.5) * (H - (j - 1.5)), 0.0))
    k = 2π / L
    field = ScalarField(sim; κ, Λ, lattice, initial = (i, j) -> 1 + 0.1 * sin(k * (i - 1)))
    fluid = .!issolid(field)
    total0 = sum(scalar(field)[fluid])
    coefficient() = (φ = scalar(field); sum(φ[i, j] * cis(-k * (i - 1)) for i in 1:L, j in 2:n-1))
    advance!(nsteps) = for _ in 1:nsteps
        step!(sim)
        step!(field, sim)
    end
    ## 断面方向の最も遅いモードの緩和時間 H² / (4π² κ) を単位にする
    tc = H^2 / (4π^2 * κ)
    advance!(round(Int, transient * tc))
    ## 位相が1回に π 以上進まないように区切って測る
    chunk = max(1, floor(Int, 0.25 * L / U))
    nchunks = max(1, round(Int, measure * tc / chunk))
    a0 = coefficient()
    phase, aprev = 0.0, a0
    for _ in 1:nchunks
        advance!(chunk)
        a = coefficient()
        phase += angle(a / aprev)
        aprev = a
    end
    t = nchunks * chunk
    u = velocity(sim)
    Umean = sum(u[1, j, 1] for j in 2:n-1) / H
    K = -log(abs(aprev) / abs(a0)) / (k^2 * t)
    Pe = Umean * H / κ
    return (; K, K_theory = κ * (1 + Pe^2 / 210), speed = -phase / (k * t), Umean, Pe,
            mass = sum(scalar(field)[fluid]) / total0 - 1, t)
end

println("\nTaylor 分散 (κ = 0.05、Pe = 16 と L/H = 32 を固定して格子を細かくする)")
println("  Λ          H     L    U       K/κ(計算)  K/κ(理論)  相対誤差    位相速度/U - 1   総量の変化")
for Λ in (nothing, 1 / 4), H in (8, 16, 32)
    r = taylor_dispersion(H, 32H; κ = 0.05, U = 0.8 / H, Λ)
    @printf("  %-7s  %3d  %4d  %.3f  %9.4f  %9.4f  %+9.2e    %+9.2e     %+.1e\n",
            Λ === nothing ? "BGK" : @sprintf("%.4f", Λ), H, 32H, 0.8 / H, r.K / 0.05, r.K_theory / 0.05,
            r.K / r.K_theory - 1, r.speed / r.Umean - 1, r.mass)
end

# 読み方: `Pe` を固定して格子を細かくすると、誤差は約1/4ずつ減る(2次収束)。`H = 16` で
# BGK は約2.6%、TRT(`Λ = 1/4`)は約0.6%。位相速度は平均流速と 2×10⁻⁴ 以内で合う。

# ## 6. 総量の保存
#
# 周期境界と bounce-back だけなので、流体節点での `φ` の総和は丸め誤差の範囲で保存する。
# 障害物のある領域で、発散のある速度場を与えて確かめる。

function conservation(lattice, T; nsteps = 500)
    D = spacedim(lattice)
    dims = ntuple(_ -> 24, D)
    solid = (I...) -> sum(abs2, I .- 12.5) < 4.2^2 || I[end] == 1
    field = ScalarField(lattice, dims; κ = 0.08, T, solid,
                        velocity = (I...) -> ntuple(d -> 0.05 * sin(2π * I[mod1(d + 1, D)] / 24) +
                                                         0.03 * sin(2π * I[d] / 24), D),
                        initial = (I...) -> 1 + 0.5 * sin(2π * I[1] / 24), reference = 1)
    fluid = .!issolid(field)
    total() = sum(Float64, scalar(field)[fluid])
    t0 = total()
    step!(field, nsteps)
    return total() / t0 - 1
end

println("\n総量の相対変化(障害物と壁のある領域、500ステップ)")
for lattice in (D2Q5(), D3Q7()), T in (Float32, Float64)
    @printf("  %s %s  %+.2e\n", nameof(typeof(lattice)), T, conservation(lattice, T))
end
