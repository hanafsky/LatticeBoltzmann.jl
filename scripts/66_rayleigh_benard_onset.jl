# # Rayleigh–Bénard 対流の始まり: 臨界 Rayleigh 数(issue #191)
#
# 下の壁を高温 `T = 1`、上の壁を低温 `T = 0` に保った 2 枚の平板(どちらも滑りなし)の間の流体は、
# Rayleigh 数 `Ra = g β ΔT H³ / (ν κ)` がある値を超えると対流を始める。線形安定性の臨界値は
# 約 1708(Wikipedia "Rayleigh–Bénard convection" の "Rayleigh–Bénard instability" の節。Koschmieder
# (1993) を引いている)。臨界の波数(約 3.12)は照合できていないので、ここでは周期 `Lx = 2H`
# (波数 `k = π`、臨界の波数に近い)で測る。`k = π` の中立の Ra は臨界値よりわずかに大きいはず。
#
# `ThermalFlow` で熱伝導の解に小さな乱れを加えて始め、運動エネルギーの増え方(成長率 σ)を測る。
# 臨界より下では σ < 0(乱れは減衰)、上では σ > 0(成長)。σ を Ra の 1 次式で当てはめて、σ = 0 の
# Ra を求める。

using LatticeBoltzmann
using Printf

# 下の壁は j = 1、上の壁は j = N の固体節点(壁は j = 1.5 と j = H + 1.5)。x は周期的。
# `ν` は格子単位で固定(H を変えても同じ: 拡散スケーリング)。時間は拡散の時間 `H²/κ` で測る。
function rb_growth(Ra, H; Pr = 0.71, ν = 0.05, ε = 1e-5, times = 3.0, samples = 60)
    N, Lx = H + 2, 2H
    κ = ν / Pr
    gβ = Ra * ν * κ / H^3
    wall = (i, j) -> j == 1 || j == N
    ## 熱伝導の解と、k = π の乱れ(壁で 0)
    T0(i, j) = 1 - (j - 1.5) / H + ε * sin(π * (j - 1.5) / H) * cos(2π * (i - 0.5) / Lx)
    F = zeros(Lx, N, 2)
    F[:, :, 2] .= [wall(i, j) ? 0.0 : gβ * (T0(i, j) - 0.5) for i in 1:Lx, j in 1:N]
    sim = Simulation(D2Q9(), (Lx, N); T = Float64, collision = TRT(ν = ν), solid = wall, force = F)
    tf = ThermalFlow(sim; κ, Λ = 3 / 16, initial = T0, T_ref = 0.5, gravity = (0, -gβ),
                     boundaries = (((i, j) -> j == 1) => WallTemperature(1.0),
                                   ((i, j) -> j == N) => WallTemperature(0.0)))
    tdiff = H^2 / κ
    every = round(Int, times * tdiff / samples)
    t, E = Float64[], Float64[]
    for _ in 1:samples
        step!(tf, every)
        push!(t, tf.nsteps / tdiff)
        push!(E, sum(abs2, velocity(sim)))
    end
    ## 後半の半分で log E を直線で当てはめる。σ は振幅の成長率(E は振幅の 2 乗)
    k = samples ÷ 2 + 1:samples
    tt, yy = t[k], log.(E[k])
    slope = sum((tt .- sum(tt) / length(tt)) .* (yy .- sum(yy) / length(yy))) / sum(abs2, tt .- sum(tt) / length(tt))
    return (; σ = slope / 2, Emax = maximum(E), Nu = nusselt(tf, (i, j) -> j == 1; L = H, ΔT = 1))
end

# ## 成長率
#
# σ を Ra の 1 次式で最小二乗に当てはめ、σ = 0 の Ra を求める。

function neutral_rayleigh(Ras, Hs)
    println("   H     Ra     σ (κ/H² 単位)   Nu(下の壁)")
    for H in Hs
        σs = Float64[]
        for Ra in Ras
            r = rb_growth(Ra, H)
            push!(σs, r.σ)
            @printf("  %3d   %5d   %+9.4f      %.6f\n", H, Ra, r.σ, r.Nu)
        end
        x = collect(Float64, Ras)
        b = sum((x .- sum(x) / length(x)) .* (σs .- sum(σs) / length(x))) / sum(abs2, x .- sum(x) / length(x))
        a = sum(σs) / length(x) - b * sum(x) / length(x)
        @printf("  H = %d: σ = 0 になる Ra ≈ %.1f\n", H, -a / b)
    end
end

# まず広い範囲(1500–1900)で、減衰と成長の境目を挟む。

neutral_rayleigh((1500, 1650, 1750, 1900), (16, 32))

# σ(Ra) はわずかに曲がっているので、広い範囲の 1 次式は境目を少し外す。臨界値の近くの狭い範囲
# (1700 と 1720)でもう一度求める。

neutral_rayleigh((1700, 1720), (16, 32, 64))

# ## 結果(Apple M2、CPU 4 スレッド、合わせて約 100 秒)
#
# | H  | Ra = 1500 | 1650    | 1700    | 1720    | 1750    | 1900    | 中立の Ra(1500–1900 の当てはめ) | 中立の Ra(1700 と 1720) |
# |----|-----------|---------|---------|---------|---------|---------|------|------|
# | 16 | −1.4401   | −0.3971 | −0.0597 | +0.0739 | +0.2730 | +1.2442 | 1711.9 | 1708.9 |
# | 32 | −1.4404   | −0.3933 | −0.0545 | +0.0796 | +0.2795 | +1.2548 | 1711.1 | 1708.1 |
# | 64 |           |         | −0.0536 | +0.0807 |         |         |        | 1708.0 |
#
# (σ は κ/H² 単位の振幅の成長率。)Ra = 1700 以下では乱れが減衰し、1720 以上では成長する。臨界値の近くで
# 求めた中立の Ra は H = 64 で 1708.0 で、臨界値 1708 と合う(`k = π` は臨界の波数に近く、その差による
# 中立の Ra のずれはこの精度では見えない)。格子を細かくすると 1708.9 → 1708.1 → 1708.0 と収束する。
# (温度の原点の修正(scripts/69)の前の結果。移流する量が `T` から `T - 0.5` に変わったが、線形安定性の
# 判定には効かない程度(scripts/64 の Nu で相対 1.4e-6)。)
# 広い範囲の 1 次式の当てはめは σ(Ra) の曲がりのぶん 3 ほど上にずれる。乱れが小さい間は下の壁の
# Nu は 1(熱伝導)のまま。
